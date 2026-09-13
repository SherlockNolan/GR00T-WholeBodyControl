# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent dense-trajectory head for G1 Spatial receding-horizon v2."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from gr00t.model.modules.embodiment_conditioned_mlp import CategorySpecificMLP


V2_ACTION_GROUPS = OrderedDict(
    (
        ("future_heading_xy_world_z_key_pos", 18),
        ("future_heading_key_rot", 24),
        ("extra_control_target", 20),
    )
)
V2_DEFAULT_ACTION_HORIZON = 60
V2_ACTION_DIM = 62
V2_REFERENCE_DT_S = 0.02


def parse_receding_v2_action_groups(
    groups: dict[str, Any] | None,
    action_dim: int,
    *,
    order: list[str] | tuple[str, ...] | None = None,
) -> OrderedDict[str, int]:
    parsed = OrderedDict((str(key), int(value)) for key, value in (groups or {}).items())
    if order is not None:
        parsed = OrderedDict((str(key), parsed[str(key)]) for key in order)
    if parsed != V2_ACTION_GROUPS:
        raise ValueError(f"Spatial v2 action groups are {parsed}; expected {V2_ACTION_GROUPS}")
    if int(action_dim) != V2_ACTION_DIM:
        raise ValueError(f"Spatial v2 action_dim={action_dim}; expected {V2_ACTION_DIM}")
    return parsed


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


class G1SpatialRecedingV2Conditioner(nn.Module):
    """Project five 79-D query-state frames into five DiT state tokens."""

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
        if int(condition_dim) != 79:
            raise ValueError(f"Spatial v2 condition_dim={condition_dim}; expected 79")
        if int(max_history_length) != 5:
            raise ValueError(
                f"Spatial v2 state history={max_history_length}; expected exactly five frames"
            )
        self.condition_dim = 79
        self.max_history_length = 5
        self.zero_init = bool(zero_init)
        self.frame_projector = nn.Sequential(
            nn.LayerNorm(79),
            nn.Linear(79, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
        self.time_embedding = nn.Parameter(torch.zeros(1, 5, output_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _reset_tree(self.frame_projector)
        nn.init.normal_(self.time_embedding, mean=0.0, std=0.02)
        if self.zero_init:
            nn.init.zeros_(self.frame_projector[-1].weight)
            nn.init.zeros_(self.frame_projector[-1].bias)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        if condition.ndim != 3 or condition.shape[1:] != (5, 79):
            raise ValueError(
                f"Spatial v2 state must be [B,5,79], got {tuple(condition.shape)}"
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
        if self.action_horizon not in (60, 70, 80):
            raise ValueError(
                "Spatial v2 action horizon must match a supported 60/10, "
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
        x = x[:, -self.action_horizon:]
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


def _group_slices(groups: OrderedDict[str, int]) -> dict[str, slice]:
    cursor = 0
    result: dict[str, slice] = {}
    for key, width in groups.items():
        result[key] = slice(cursor, cursor + width)
        cursor += width
    return result


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (value * mask).sum() / (mask.sum() + 1e-6)


def g1_spatial_receding_v2_physics_losses(
    physical_action: torch.Tensor,
    groups: OrderedDict[str, int],
    action_mask: torch.Tensor,
    *,
    reference_dt_s: float = V2_REFERENCE_DT_S,
) -> dict[str, torch.Tensor]:
    """Physical-time regularizers with explicit tail-mask propagation."""

    if OrderedDict(groups) != V2_ACTION_GROUPS:
        raise ValueError("v2 physics loss requires the exact 18+24+20 layout")
    if physical_action.ndim != 3 or physical_action.shape[-1] != V2_ACTION_DIM:
        raise ValueError(f"v2 physical action has shape {tuple(physical_action.shape)}")
    if action_mask.shape != physical_action.shape:
        raise ValueError("v2 action mask must match the dense [B,H,62] action")
    horizon = int(physical_action.shape[1])
    if horizon not in (60, 70, 80):
        raise ValueError(f"unsupported Spatial v2 physical horizon {horizon}")
    dt = float(reference_dt_s)
    if abs(dt - V2_REFERENCE_DT_S) > 1e-9:
        raise ValueError(f"v2 reference dt is {dt}; expected 0.02")
    slices = _group_slices(groups)
    losses: dict[str, torch.Tensor] = {}

    rotation_slice = slices["future_heading_key_rot"]
    quaternion = physical_action[..., rotation_slice].reshape(
        physical_action.shape[0], horizon, 6, 4
    )
    quaternion_mask = action_mask[..., rotation_slice].reshape(
        action_mask.shape[0], horizon, 6, 4
    ).amin(dim=-1)
    norm = quaternion.norm(dim=-1)
    losses["quat_unit"] = _masked_mean((norm - 1.0).square(), quaternion_mask)
    quaternion = quaternion / norm.unsqueeze(-1).clamp_min(1e-6)
    dot = torch.sum(quaternion[:, 1:] * quaternion[:, :-1], dim=-1).abs().clamp(0.0, 1.0)
    # The derivative of acos(dot) is singular at dot == 1.  Consecutive
    # reference rows are very often identical (especially before/after a
    # grasp), so the otherwise finite forward loss produced NaN gradients at
    # exactly the most common target.  For unit quaternions,
    #
    #   theta**2 = (2 acos(|dot|))**2 ~= 8 (1 - |dot|)
    #
    # near the identity.  This chordal SO(3) surrogate is sign invariant,
    # monotonic over [0, pi], has the correct small-angle scale, and remains
    # differentiable at zero angular velocity.  Divide the squared angle
    # directly by dt**2 instead of constructing angular_speed through acos.
    angular_speed_squared = 8.0 * (1.0 - dot) / (dt * dt)
    velocity_mask = quaternion_mask[:, 1:] * quaternion_mask[:, :-1]
    losses["quat_geodesic_smooth"] = _masked_mean(
        angular_speed_squared, velocity_mask
    )

    acceleration_numerator = torch.zeros((), device=physical_action.device, dtype=torch.float32)
    acceleration_denominator = torch.zeros_like(acceleration_numerator)
    for name in ("future_heading_xy_world_z_key_pos", "extra_control_target"):
        group_slice = slices[name]
        value = physical_action[..., group_slice].float()
        mask = action_mask[..., group_slice].float()
        # Do not add acceleration smoothing to contact-sensitive hand joints;
        # only position and six wrist targets use this regularizer.
        if name == "extra_control_target":
            value = value[..., :6]
            mask = mask[..., :6]
        acceleration = (value[:, 2:] - 2.0 * value[:, 1:-1] + value[:, :-2]) / (dt * dt)
        valid = mask[:, 2:] * mask[:, 1:-1] * mask[:, :-2]
        acceleration_numerator = acceleration_numerator + (acceleration.square() * valid).sum()
        acceleration_denominator = acceleration_denominator + valid.sum()
    losses["temporal_accel"] = acceleration_numerator / (acceleration_denominator + 1e-6)
    return losses
