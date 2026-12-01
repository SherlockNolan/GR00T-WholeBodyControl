# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Identical Spatial six-point/output adapters with native transformer widths."""

from collections import OrderedDict

import torch
from torch import nn

from .embodiment import CategorySpecificMLP

V2_ACTION_GROUPS = OrderedDict(
    (
        ("future_heading_xy_world_z_key_pos", 18),
        ("future_heading_key_rot", 24),
        ("extra_control_target", 20),
    )
)

V2_DEFAULT_ACTION_HORIZON = 60

V2_ACTION_DIM = 62


def _attention_heads(hidden_dim: int) -> int:
    for heads in range(min(8, int(hidden_dim)), 0, -1):
        if int(hidden_dim) % heads == 0:
            return heads
    return 1


def _reset_tree(module: nn.Module) -> None:
    for child in module.modules():
        if child is module:
            continue
        if isinstance(child, nn.MultiheadAttention):
            child._reset_parameters()
        elif not tuple(child.children()):
            reset = getattr(child, "reset_parameters", None)
            if callable(reset):
                reset()


class Prefix27LayerNorm(nn.LayerNorm):
    """Preserve pretrained state27 normalization while appending measured pose.

    Pose extensions already use per-channel dataset normalization (rotations use
    identity). Joint LayerNorm over69 would perturb the original27 even when new
    input weights are zero and would not be a faithful50k continuation.
    """

    def __init__(self):
        super().__init__(27)

    def forward(self, x):
        return torch.cat((super().forward(x[..., :27]), x[..., 27:]), dim=-1)


class DeduplicatedCore27LayerNorm(nn.LayerNorm):
    """Preserve the50k state27 normalization using pelvis from six-point0.

    The model still receives85 unique input channels. This normalizes their
    existing27-channel subset and leaves newly introduced channels untouched.
    """

    def __init__(self):
        super().__init__(27)
        self.register_buffer(
            "core_indices", torch.tensor([*range(23), *range(38, 42)]), persistent=False
        )

    def forward(self, x):
        result = x.clone()
        result[..., self.core_indices] = super().forward(x[..., self.core_indices])
        return result


class G1SpatialRecedingV2Conditioner(nn.Module):
    """Project the explicitly configured1or5 state frames into matching tokens."""

    def __init__(
        self,
        condition_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        max_history_length: int = 5,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        if int(condition_dim) not in (23, 27, 30, 69, 76, 79, 85):
            raise ValueError(
                f"Spatial v2 condition_dim={condition_dim}; expected explicit23,27,30,76or79"
            )
        if int(max_history_length) not in (1, 3, 5, 13):
            raise ValueError(
                f"Spatial v2 state history={max_history_length}; expected explicit1,3,13or legacy5frames"
            )
        self.condition_dim = int(condition_dim)
        self.max_history_length = int(max_history_length)
        self.zero_init = bool(zero_init)
        self.frame_projector = nn.Sequential(
            DeduplicatedCore27LayerNorm()
            if self.condition_dim == 85
            else Prefix27LayerNorm()
            if self.condition_dim == 69
            else nn.LayerNorm(self.condition_dim),
            nn.Linear(self.condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
        self.time_embedding = nn.Parameter(torch.zeros(1, self.max_history_length, output_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _reset_tree(self.frame_projector)
        nn.init.normal_(self.time_embedding, mean=0.0, std=0.02)
        if self.zero_init:
            nn.init.zeros_(self.frame_projector[-1].weight)
            nn.init.zeros_(self.frame_projector[-1].bias)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        if condition.ndim != 3 or condition.shape[1:] != (
            self.max_history_length,
            self.condition_dim,
        ):
            raise ValueError(
                f"Spatial v2 state must be [B,{self.max_history_length},{self.condition_dim}], got {tuple(condition.shape)}"
            )
        projected = self.frame_projector(condition)
        return projected + self.time_embedding.to(projected)


class G1SpatialRecedingV2ActionDecoder(nn.Module):
    """Decode six key-body trajectories plus global wrist/gripper controls.

    This class has no 15-row or legacy-group fallback.  The time dimension is
    checked on every forward and temporal self-attention always operates on 60
    dense 20 ms rows.
    """

    def __init__(
        self,
        *,
        num_categories: int,
        input_dim: int,
        hidden_dim: int,
        action_groups: OrderedDict[str, int],
        action_horizon: int = V2_DEFAULT_ACTION_HORIZON,
    ) -> None:
        super().__init__()
        if OrderedDict(action_groups) != V2_ACTION_GROUPS:
            raise ValueError("Spatial v2 decoder received a non-v2 action layout")
        self.action_groups = V2_ACTION_GROUPS.copy()
        self.action_horizon = int(action_horizon)
        if self.action_horizon not in (45, 60, 70, 80):
            raise ValueError(
                "Spatial v2 action horizon must match camera45/15 or supported 60/10, "
                f"70/20 or 80/30 ABI; got {self.action_horizon}"
            )
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.keypoint_count = 6
        self.keypoint_embedding = nn.Parameter(
            0.02 * torch.randn(1, 1, self.keypoint_count, self.hidden_dim)
        )
        self.input_projection = nn.Linear(self.input_dim, self.hidden_dim)
        self.global_norm = nn.LayerNorm(self.hidden_dim)
        heads = _attention_heads(self.hidden_dim)
        self.spatial_mixer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=heads,
            dim_feedforward=2 * self.hidden_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_mixer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=heads,
            dim_feedforward=2 * self.hidden_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fused_state_projection = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.pos_head = CategorySpecificMLP(
            num_categories=num_categories,
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=3,
        )
        # Rotations use an SO(3) tangent velocity, not four unconstrained
        # Euclidean quaternion coordinates.
        self.rot_head = CategorySpecificMLP(
            num_categories=num_categories,
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=3,
        )
        self.extra_head = CategorySpecificMLP(
            num_categories=num_categories,
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=20,
        )

    @property
    def action_dim(self) -> int:
        return V2_ACTION_DIM

    def reset_parameters(self) -> None:
        nn.init.normal_(self.keypoint_embedding, mean=0.0, std=0.02)
        _reset_tree(self)

    def reset_extra_head_parameters(self) -> None:
        _reset_tree(self.extra_head)

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3 or x.shape[1] < self.action_horizon:
            raise ValueError(
                "Spatial v2 decoder needs at least "
                f"{self.action_horizon} action tokens, got {tuple(x.shape)}"
            )
        # The model passes state+action tokens. Decode only the final dense
        # trajectory tokens, so no implicit time length can leak from v1.
        x = x[:, -self.action_horizon :]
        batch, horizon, _ = x.shape
        if horizon != self.action_horizon:
            raise AssertionError(horizon)
        global_tokens = self.global_norm(self.input_projection(x))
        keypoint_tokens = global_tokens.unsqueeze(2) + self.keypoint_embedding.to(global_tokens)
        spatial = self.spatial_mixer(
            keypoint_tokens.reshape(batch * horizon, self.keypoint_count, self.hidden_dim)
        )
        keypoint_tokens = spatial.reshape(batch, horizon, self.keypoint_count, self.hidden_dim)
        temporal = keypoint_tokens.permute(0, 2, 1, 3).reshape(
            batch * self.keypoint_count, horizon, self.hidden_dim
        )
        temporal = self.temporal_mixer(temporal)
        keypoint_tokens = temporal.reshape(
            batch, self.keypoint_count, horizon, self.hidden_dim
        ).permute(0, 2, 1, 3)
        pooled = keypoint_tokens.mean(dim=2)
        global_context = global_tokens + self.fused_state_projection(pooled)
        flat = keypoint_tokens.reshape(batch, horizon * self.keypoint_count, self.hidden_dim)
        position = self.pos_head(flat, cat_ids).reshape(batch, horizon, 18)
        rotation_velocity = self.rot_head(flat, cat_ids).reshape(batch, horizon, 6, 3)
        extra = self.extra_head(global_context, cat_ids)
        if extra.shape != (batch, horizon, 20):
            raise ValueError(f"Spatial v2 extra output has shape {tuple(extra.shape)}")
        return {
            "future_heading_xy_world_z_key_pos": position,
            "future_heading_key_rot": rotation_velocity,
            "extra_control_target": extra,
        }
