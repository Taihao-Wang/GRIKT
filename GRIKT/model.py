"""Source implementation of the GRIKT model described in the paper.

Input convention
----------------
All input tensors use shape ``[batch_size, sequence_length]``.

* ID 0 is padding for exercises, units, stages, types, responses, and behavior bins.
* Valid exercise, unit, stage, and type IDs start at 1.
* Response IDs are 1 (incorrect) and 2 (correct).
* Stage IDs are 1 (pre-class) and 2 (in-class).
* The five behavior inputs are discretized bins for learning duration, pages viewed,
  preparation interval, attendance, and in-class interaction.
* Graph neighbor maps have shape ``[num_exercises + 1, max_neighbors]``. Their
  entries are unit, stage, or type IDs; zero entries are padding neighbors.

The interaction at step t is used to predict the response to the exercise at t+1.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class GRIKTConfig:
    """Configuration for the GRIKT model."""

    num_exercises: int
    num_units: int
    num_stages: int = 2
    num_types: int = 2
    num_duration_bins: int = 10
    num_pages_bins: int = 10
    num_interval_bins: int = 10
    num_attendance_bins: int = 3
    num_interaction_bins: int = 3
    embedding_dim: int = 64
    hidden_dim: int = 256
    lstm_layers: int = 2
    graph_hops: int = 3
    graph_dropout: float = 0.30
    recurrent_dropout: float = 0.50
    use_graph: bool = True
    use_behavior: bool = True
    use_irt: bool = True


class RelationAggregator(nn.Module):
    """Mean-aggregate one relation and concatenate it with the self state."""

    def __init__(self, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.projection = nn.Linear(embedding_dim * 2, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, self_state: Tensor, neighbor_state: Tensor, neighbor_mask: Tensor) -> Tensor:
        weights = neighbor_mask.unsqueeze(-1).to(neighbor_state.dtype)
        neighbor_mean = (neighbor_state * weights).sum(dim=-2) / weights.sum(dim=-2).clamp_min(1.0)
        updated = torch.cat([self_state, neighbor_mean], dim=-1)
        return self.dropout(torch.tanh(self.projection(updated)))


class HeterogeneousExerciseEncoder(nn.Module):
    """Exercise-Unit, Exercise-Stage, and Exercise-Type graph encoder."""

    def __init__(
        self,
        config: GRIKTConfig,
        exercise_unit_neighbors: Tensor,
        exercise_stage_neighbors: Tensor,
        exercise_type_neighbors: Tensor,
    ) -> None:
        super().__init__()
        self.config = config
        self.exercise_embedding = nn.Embedding(config.num_exercises + 1, config.embedding_dim, padding_idx=0)
        self.unit_embedding = nn.Embedding(config.num_units + 1, config.embedding_dim, padding_idx=0)
        self.stage_embedding = nn.Embedding(config.num_stages + 1, config.embedding_dim, padding_idx=0)
        self.type_embedding = nn.Embedding(config.num_types + 1, config.embedding_dim, padding_idx=0)
        self.register_buffer("exercise_unit_neighbors", exercise_unit_neighbors.long())
        self.register_buffer("exercise_stage_neighbors", exercise_stage_neighbors.long())
        self.register_buffer("exercise_type_neighbors", exercise_type_neighbors.long())
        self.unit_aggregators = nn.ModuleList(
            RelationAggregator(config.embedding_dim, config.graph_dropout) for _ in range(config.graph_hops)
        )
        self.stage_aggregators = nn.ModuleList(
            RelationAggregator(config.embedding_dim, config.graph_dropout) for _ in range(config.graph_hops)
        )
        self.type_aggregators = nn.ModuleList(
            RelationAggregator(config.embedding_dim, config.graph_dropout) for _ in range(config.graph_hops)
        )
        self._initialize_padding()

    def _initialize_padding(self) -> None:
        for embedding in (
            self.exercise_embedding,
            self.unit_embedding,
            self.stage_embedding,
            self.type_embedding,
        ):
            nn.init.xavier_uniform_(embedding.weight)
            with torch.no_grad():
                embedding.weight[0].zero_()

    @staticmethod
    def _neighbors(exercise_ids: Tensor, mapping: Tensor, embedding: nn.Embedding) -> tuple[Tensor, Tensor]:
        safe_ids = exercise_ids.clamp(0, mapping.shape[0] - 1)
        neighbor_ids = mapping[safe_ids]
        return embedding(neighbor_ids), neighbor_ids.ne(0)

    def forward(self, exercise_ids: Tensor) -> Tensor:
        original = self.exercise_embedding(exercise_ids)
        if not self.config.use_graph or self.config.graph_hops == 0:
            return torch.cat([original, original, original, original], dim=-1)

        relation_specs = (
            (self.exercise_unit_neighbors, self.unit_embedding, self.unit_aggregators),
            (self.exercise_stage_neighbors, self.stage_embedding, self.stage_aggregators),
            (self.exercise_type_neighbors, self.type_embedding, self.type_aggregators),
        )
        relation_outputs = []
        for mapping, embedding, aggregators in relation_specs:
            relation_state = original
            neighbor_state, neighbor_mask = self._neighbors(exercise_ids, mapping, embedding)
            for aggregator in aggregators:
                relation_state = aggregator(relation_state, neighbor_state, neighbor_mask)
            relation_outputs.append(relation_state)
        return torch.cat([relation_outputs[0], relation_outputs[1], relation_outputs[2], original], dim=-1)


class BehaviorEncoder(nn.Module):
    """Two-layer behavior encoder used for pre-class and in-class states."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, behavior: Tensor) -> Tensor:
        return self.network(behavior)


class StageAwareFusion(nn.Module):
    """Fuse pre-class and in-class cognitive states for in-class exercises."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, pre_class_state: Tensor, in_class_state: Tensor) -> Tensor:
        return self.network(torch.cat([pre_class_state, in_class_state], dim=-1))


class ReadinessModulation(nn.Module):
    """Modulate the selected/fused stage-aware state using the preparation interval."""

    def __init__(self, embedding_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Linear(embedding_dim, hidden_dim)

    def forward(self, stage_state: Tensor, interval_embedding: Tensor) -> tuple[Tensor, Tensor]:
        readiness = torch.sigmoid(self.network(interval_embedding))
        return readiness * stage_state, readiness


class GatedBehaviorInjection(nn.Module):
    """Gated residual injection of behavior into the sequential state."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Dropout(dropout), nn.Sigmoid())

    def forward(self, sequential_state: Tensor, behavior_state: Tensor) -> tuple[Tensor, Tensor]:
        gate = self.gate(torch.cat([sequential_state, behavior_state], dim=-1))
        return sequential_state + gate * behavior_state, gate


class GRIKT(nn.Module):
    """Graph-Enhanced Interpretable Knowledge Tracing model."""

    def __init__(
        self,
        config: GRIKTConfig,
        exercise_unit_neighbors: Tensor,
        exercise_stage_neighbors: Tensor,
        exercise_type_neighbors: Tensor,
    ) -> None:
        super().__init__()
        self.config = config
        self.graph_encoder = HeterogeneousExerciseEncoder(
            config,
            exercise_unit_neighbors,
            exercise_stage_neighbors,
            exercise_type_neighbors,
        )
        self.response_embedding = nn.Embedding(3, config.embedding_dim, padding_idx=0)
        self.exercise_projection = nn.Sequential(
            nn.Linear(config.embedding_dim * 4, config.hidden_dim), nn.GELU()
        )
        self.interaction_projection = nn.Linear(config.hidden_dim + config.embedding_dim, config.hidden_dim)
        self.lstm = nn.LSTM(
            config.hidden_dim,
            config.hidden_dim,
            num_layers=config.lstm_layers,
            batch_first=True,
            dropout=config.recurrent_dropout if config.lstm_layers > 1 else 0.0,
        )

        self.duration_embedding = nn.Embedding(config.num_duration_bins + 1, config.embedding_dim, padding_idx=0)
        self.pages_embedding = nn.Embedding(config.num_pages_bins + 1, config.embedding_dim, padding_idx=0)
        self.interval_embedding = nn.Embedding(config.num_interval_bins + 1, config.embedding_dim, padding_idx=0)
        self.attendance_embedding = nn.Embedding(config.num_attendance_bins + 1, config.embedding_dim, padding_idx=0)
        self.interaction_embedding = nn.Embedding(config.num_interaction_bins + 1, config.embedding_dim, padding_idx=0)
        self.pre_class_encoder = BehaviorEncoder(config.embedding_dim * 2, config.hidden_dim, config.recurrent_dropout)
        self.in_class_encoder = BehaviorEncoder(config.embedding_dim * 2, config.hidden_dim, config.recurrent_dropout)
        self.stage_fusion = StageAwareFusion(config.hidden_dim, config.recurrent_dropout)
        self.readiness_modulation = ReadinessModulation(config.embedding_dim, config.hidden_dim)
        self.behavior_injection = GatedBehaviorInjection(config.hidden_dim, config.recurrent_dropout)

        self.deep_prediction = nn.Linear(config.hidden_dim, 1)
        self.ability_projection = nn.Linear(config.hidden_dim, 1)
        self.discrimination_projection = nn.Linear(config.embedding_dim * 4, 1)
        self.difficulty_projection = nn.Linear(config.embedding_dim * 4, 1)
        self.branch_attention = nn.Linear(2, 2)
        self._initialize_embeddings()

    def _initialize_embeddings(self) -> None:
        for embedding in (
            self.response_embedding,
            self.duration_embedding,
            self.pages_embedding,
            self.interval_embedding,
            self.attendance_embedding,
            self.interaction_embedding,
        ):
            nn.init.xavier_uniform_(embedding.weight)
            with torch.no_grad():
                embedding.weight[0].zero_()

    def _validate_shapes(self, inputs: Dict[str, Tensor]) -> None:
        shapes = {name: tuple(value.shape) for name, value in inputs.items()}
        if len(set(shapes.values())) != 1:
            raise ValueError(f"All sequence inputs must have the same shape, received: {shapes}")
        if next(iter(inputs.values())).ndim != 2:
            raise ValueError("All sequence inputs must have shape [batch_size, sequence_length].")

    def _aggregate_by_unit(self, feature: Tensor, unit_ids: Tensor, mask: Tensor) -> Tensor:
        """Average exercise-aligned features at the student-unit granularity."""
        batch_size, _, feature_dim = feature.shape
        safe_units = unit_ids.long().clamp(0, self.config.num_units)
        weights = mask.unsqueeze(-1).to(feature.dtype)
        sums = feature.new_zeros(batch_size, self.config.num_units + 1, feature_dim)
        counts = feature.new_zeros(batch_size, self.config.num_units + 1, 1)
        feature_index = safe_units.unsqueeze(-1).expand(-1, -1, feature_dim)
        sums.scatter_add_(1, feature_index, feature * weights)
        counts.scatter_add_(1, safe_units.unsqueeze(-1), weights)
        return sums / counts.clamp_min(1.0)

    def forward(
        self,
        exercise_ids: Tensor,
        response_ids: Tensor,
        unit_ids: Tensor,
        stage_ids: Tensor,
        type_ids: Tensor,
        duration_bins: Tensor,
        pages_bins: Tensor,
        interval_bins: Tensor,
        attendance_bins: Tensor,
        interaction_bins: Tensor,
    ) -> Dict[str, Tensor]:
        inputs = {
            "exercise_ids": exercise_ids,
            "response_ids": response_ids,
            "unit_ids": unit_ids,
            "stage_ids": stage_ids,
            "type_ids": type_ids,
            "duration_bins": duration_bins,
            "pages_bins": pages_bins,
            "interval_bins": interval_bins,
            "attendance_bins": attendance_bins,
            "interaction_bins": interaction_bins,
        }
        self._validate_shapes(inputs)
        if exercise_ids.shape[1] < 2:
            raise ValueError("At least two interactions are required for next-response prediction.")

        current_exercises = exercise_ids[:, :-1].long()
        next_exercises = exercise_ids[:, 1:].long()
        current_responses = response_ids[:, :-1].long()
        current_stages = stage_ids[:, :-1].long()
        current_units = unit_ids[:, :-1].long()
        valid_mask = current_exercises.ne(0) & current_responses.ne(0) & next_exercises.ne(0)
        current_valid = current_exercises.ne(0) & current_responses.ne(0) & current_units.ne(0)

        current_graph = self.graph_encoder(current_exercises)
        next_graph = self.graph_encoder(next_exercises)
        current_exercise_state = self.exercise_projection(current_graph)
        interaction_input = self.interaction_projection(
            torch.cat([current_exercise_state, self.response_embedding(current_responses)], dim=-1)
        )
        sequential_state, _ = self.lstm(interaction_input)

        if self.config.use_behavior:
            pre_behavior_step = torch.cat(
                [self.duration_embedding(duration_bins[:, :-1]), self.pages_embedding(pages_bins[:, :-1])], dim=-1
            )
            class_behavior_step = torch.cat(
                [
                    self.attendance_embedding(attendance_bins[:, :-1]),
                    self.interaction_embedding(interaction_bins[:, :-1]),
                ],
                dim=-1,
            )
            pre_mask = current_valid & current_stages.eq(1)
            class_mask = current_valid & current_stages.eq(2)
            pre_behavior_unit = self._aggregate_by_unit(pre_behavior_step, current_units, pre_mask)
            class_behavior_unit = self._aggregate_by_unit(class_behavior_step, current_units, class_mask)
            interval_unit = self._aggregate_by_unit(
                self.interval_embedding(interval_bins[:, :-1]), current_units, pre_mask
            )
            pre_class_state_unit = self.pre_class_encoder(pre_behavior_unit)
            in_class_state_unit = self.in_class_encoder(class_behavior_unit)
            fused_state_unit = self.stage_fusion(pre_class_state_unit, in_class_state_unit)
            gather_hidden = current_units.clamp(0, self.config.num_units).unsqueeze(-1).expand(
                -1, -1, self.config.hidden_dim
            )
            gather_embedding = current_units.clamp(0, self.config.num_units).unsqueeze(-1).expand(
                -1, -1, self.config.embedding_dim
            )
            pre_class_state = torch.gather(pre_class_state_unit, 1, gather_hidden)
            fused_state = torch.gather(fused_state_unit, 1, gather_hidden)
            interval_state = torch.gather(interval_unit, 1, gather_embedding)
            stage_state = torch.where(current_stages.eq(2).unsqueeze(-1), fused_state, pre_class_state)
            behavior_state, readiness = self.readiness_modulation(stage_state, interval_state)
            enhanced_state, behavior_gate = self.behavior_injection(sequential_state, behavior_state)
        else:
            enhanced_state = sequential_state
            readiness = sequential_state.new_ones(sequential_state.shape)
            behavior_gate = sequential_state.new_zeros(sequential_state.shape)

        deep_logit = self.deep_prediction(enhanced_state).squeeze(-1)
        ability = self.ability_projection(enhanced_state).squeeze(-1)
        discrimination = F.softplus(self.discrimination_projection(next_graph).squeeze(-1)) + 1e-6
        difficulty = self.difficulty_projection(next_graph).squeeze(-1)

        if self.config.use_irt:
            irt_logit = discrimination * (ability - difficulty)
            branch_pair = torch.stack([deep_logit, irt_logit], dim=-1)
            branch_weights = F.softmax(self.branch_attention(branch_pair), dim=-1)
            final_logits = (branch_pair * branch_weights).sum(dim=-1)
        else:
            irt_logit = torch.zeros_like(deep_logit)
            branch_weights = torch.stack([torch.ones_like(deep_logit), torch.zeros_like(deep_logit)], dim=-1)
            final_logits = deep_logit

        probabilities = torch.sigmoid(final_logits)
        return {
            "final_logits": final_logits,
            "probabilities": probabilities,
            "valid_mask": valid_mask,
            "ability": ability,
            "difficulty": difficulty,
            "discrimination": discrimination,
            "branch_weights": branch_weights,
            "behavioral_gate": behavior_gate,
            "readiness": readiness,
            "deep_logits": deep_logit,
            "irt_logits": irt_logit,
        }
