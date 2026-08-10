# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
from torch import nn

from gr00t.model.modules.embodiment_conditioned_mlp import CategorySpecificMLP


def parse_action_groups(groups: dict[str, Any] | None, action_dim: int) -> OrderedDict[str, int]:
    parsed: OrderedDict[str, int] = OrderedDict()
    for name, width in (groups or {}).items():
        width_int = int(width)
        if width_int <= 0:
            continue
        parsed[str(name)] = width_int
    if not parsed:
        parsed["spatial_ref"] = int(action_dim)
    total = sum(parsed.values())
    if total != int(action_dim):
        raise ValueError(f"G1 spatial action groups sum to {total}, but action_dim is {action_dim}")
    return parsed


def build_group_loss_weight(
    groups: OrderedDict[str, int],
    group_weights: dict[str, Any] | None,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    parts = []
    for name, width in groups.items():
        weight = float((group_weights or {}).get(name, 1.0))
        parts.append(torch.full((width,), weight, dtype=dtype, device=device))
    return torch.cat(parts, dim=0)


def _choose_attention_heads(hidden_dim: int, max_heads: int = 8) -> int:
    for heads in range(min(int(max_heads), int(hidden_dim)), 0, -1):
        if int(hidden_dim) % heads == 0:
            return heads
    return 1


def _reset_module_tree(module: nn.Module) -> None:
    for child in module.modules():
        if child is module:
            continue
        if isinstance(child, nn.MultiheadAttention):
            child._reset_parameters()
        elif not tuple(child.children()):
            reset = getattr(child, "reset_parameters", None)
            if callable(reset):
                reset()


def action_group_slices(groups: OrderedDict[str, int]) -> OrderedDict[str, slice]:
    slices: OrderedDict[str, slice] = OrderedDict()
    start = 0
    for name, width in groups.items():
        end = start + int(width)
        slices[name] = slice(start, end)
        start = end
    return slices


def normalize_quat_xyzw(quat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Project raw quaternion logits to the unit 3-sphere in xyzw order."""

    if quat.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dim 4, got {quat.shape[-1]}")
    norm = quat.norm(dim=-1, keepdim=True)
    normalized = quat / norm.clamp_min(eps)
    identity = torch.zeros_like(quat)
    identity[..., 3] = 1.0
    return torch.where(norm > eps, normalized, identity)


def canonicalize_quat_sequence_xyzw(quat: torch.Tensor) -> torch.Tensor:
    """Normalize and choose signs so adjacent timesteps stay in the same hemisphere."""

    quat = normalize_quat_xyzw(quat)
    if quat.shape[-3] <= 1:
        return quat

    chunks = [quat[..., 0:1, :, :]]
    prev = chunks[0]
    for idx in range(1, quat.shape[-3]):
        cur = quat[..., idx : idx + 1, :, :]
        dot = (prev * cur).sum(dim=-1, keepdim=True)
        cur = torch.where(dot < 0, -cur, cur)
        chunks.append(cur)
        prev = cur
    return torch.cat(chunks, dim=-3)


def project_quat_group_in_action(
    action: torch.Tensor,
    groups: OrderedDict[str, int],
    *,
    quat_group: str = "future_local_key_rot",
    quat_width: int = 4,
) -> torch.Tensor:
    """Project quaternion action slots to valid unit quaternions.

    The G1 rollout refs store local key rotations as xyzw quaternions. This
    projection is intentionally applied to the action tensor, not to the decoder
    velocity, because the decoder predicts flow velocity during training.
    """

    if quat_group not in groups:
        return action
    width = int(groups[quat_group])
    if width <= 0:
        return action
    if width % int(quat_width) != 0:
        raise ValueError(f"{quat_group} width {width} must be divisible by {quat_width}")

    slices = action_group_slices(groups)
    group_slice = slices[quat_group]
    quat = action[..., group_slice]
    leading = quat.shape[:-1]
    quat = quat.reshape(*leading, width // int(quat_width), int(quat_width))
    quat = canonicalize_quat_sequence_xyzw(quat)

    projected = action.clone()
    projected[..., group_slice] = quat.reshape(*leading, width)
    return projected


def g1_spatial_physics_losses(
    action_estimate: torch.Tensor,
    groups: OrderedDict[str, int],
    action_mask: torch.Tensor,
    *,
    quat_group: str = "future_local_key_rot",
    quat_width: int = 4,
) -> dict[str, torch.Tensor]:
    """Compute lightweight SO(3) and temporal regularizers on predicted actions."""

    losses: dict[str, torch.Tensor] = {}
    slices = action_group_slices(groups)
    valid = action_mask[..., : action_estimate.shape[-1]].to(dtype=action_estimate.dtype)

    if quat_group in groups:
        group_slice = slices[quat_group]
        width = int(groups[quat_group])
        if width % int(quat_width) != 0:
            raise ValueError(f"{quat_group} width {width} must be divisible by {quat_width}")
        quat = action_estimate[..., group_slice]
        quat_mask = valid[..., group_slice]
        leading = quat.shape[:-1]
        quat = quat.reshape(*leading, width // int(quat_width), int(quat_width))
        quat_mask = quat_mask.reshape(*leading, width // int(quat_width), int(quat_width))
        quat_valid = (quat_mask.mean(dim=-1, keepdim=True) > 0).to(dtype=quat.dtype)

        quat_norm = quat.norm(dim=-1, keepdim=True)
        losses["quat_unit"] = (((quat_norm - 1.0) ** 2) * quat_valid).sum() / (
            quat_valid.sum() + 1e-6
        )

        quat_proj = canonicalize_quat_sequence_xyzw(quat)
        if quat_proj.shape[-3] > 1:
            dots = (quat_proj[..., 1:, :, :] * quat_proj[..., :-1, :, :]).sum(
                dim=-1, keepdim=True
            )
            pair_valid = quat_valid[..., 1:, :, :] * quat_valid[..., :-1, :, :]
            losses["quat_geodesic_smooth"] = ((1.0 - dots.abs()).square() * pair_valid).sum() / (
                pair_valid.sum() + 1e-6
            )

    smooth_parts = []
    smooth_masks = []
    for name in ("future_dif_local_key_pos", "future_local_key_pos", "extra_control_target_q"):
        if name not in slices:
            continue
        values = action_estimate[..., slices[name]]
        masks = valid[..., slices[name]]
        if values.shape[-2] < 3:
            continue
        accel = values[..., 2:, :] - 2.0 * values[..., 1:-1, :] + values[..., :-2, :]
        accel_mask = masks[..., 2:, :] * masks[..., 1:-1, :] * masks[..., :-2, :]
        smooth_parts.append(accel.square() * accel_mask)
        smooth_masks.append(accel_mask)
    if smooth_parts:
        smooth_loss = torch.cat([part.reshape(-1) for part in smooth_parts]).sum()
        smooth_den = torch.cat([mask.reshape(-1) for mask in smooth_masks]).sum()
        losses["temporal_accel"] = smooth_loss / (smooth_den + 1e-6)

    return losses


class G1SpatialConditioner(nn.Module):
    """Projects each sampled G1 state frame into one DiT state token.

    The low-level G1 condition slice stays physically meaningful, but we avoid a
    separate pre-DiT attention block here. The main DiT receives the projected
    history frames directly as state tokens and performs the cross-token mixing
    together with the noised future-ref action tokens.
    """

    def __init__(
        self,
        condition_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        max_history_length: int = 1,
        zero_init: bool = False,
    ):
        super().__init__()
        if int(condition_dim) <= 0:
            raise ValueError("condition_dim must be positive for G1SpatialConditioner")
        self.condition_dim = int(condition_dim)
        self.max_history_length = max(1, int(max_history_length))
        self.frame_projector = nn.Sequential(
            nn.LayerNorm(self.condition_dim),
            nn.Linear(self.condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
        self.time_embedding = nn.Parameter(torch.zeros(1, self.max_history_length, output_dim))
        self.zero_init = bool(zero_init)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _reset_module_tree(self.frame_projector)
        nn.init.normal_(self.time_embedding, mean=0.0, std=0.02)
        if self.zero_init:
            nn.init.zeros_(self.frame_projector[-1].weight)
            nn.init.zeros_(self.frame_projector[-1].bias)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        if condition.ndim == 2:
            condition = condition.unsqueeze(1)
        elif condition.ndim != 3:
            raise ValueError(
                "Expected G1 spatial condition shape [B, D] or [B, H, D], "
                f"got {tuple(condition.shape)}"
            )
        if condition.shape[-1] != self.condition_dim:
            raise ValueError(
                f"Expected G1 spatial condition dim {self.condition_dim}, got {condition.shape[-1]}"
            )
        history_length = int(condition.shape[1])
        if history_length > self.max_history_length:
            raise ValueError(
                f"Expected at most {self.max_history_length} G1 history frames, got {history_length}"
            )
        x = self.frame_projector(condition)
        time_embedding = self.time_embedding[:, -history_length:, :].to(
            dtype=x.dtype,
            device=x.device,
        )
        return x + time_embedding


class G1SpatialActionDecoder(nn.Module):
    """Spatio-temporal, SO(3)-aware decoder for G1 spatial reference chunks.

    The vanilla GR00T decoder predicts each action dimension from each action
    token independently. For G1 spatial refs the output has robot-body structure:
    6 local key bodies, 15 future timesteps, and quaternion rotations. This
    decoder therefore builds keypoint tokens, mixes them spatially and
    temporally, then decodes named physical slots.
    """

    def __init__(
        self,
        *,
        num_categories: int,
        input_dim: int,
        hidden_dim: int,
        action_groups: OrderedDict[str, int],
    ):
        super().__init__()
        self.action_groups = OrderedDict((str(k), int(v)) for k, v in action_groups.items())
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.keypoint_count = self._infer_keypoint_count()
        self.keypoint_embedding = nn.Parameter(
            0.02 * torch.randn(1, 1, self.keypoint_count, self.hidden_dim)
        )
        self.input_projection = nn.Linear(self.input_dim, self.hidden_dim)
        self.global_norm = nn.LayerNorm(self.hidden_dim)
        heads = _choose_attention_heads(self.hidden_dim)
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
        self.dif_pos_head = CategorySpecificMLP(
            num_categories=num_categories,
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=3,
        )
        self.pos_head = CategorySpecificMLP(
            num_categories=num_categories,
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=3,
        )
        self.rot_head = CategorySpecificMLP(
            num_categories=num_categories,
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=4,
        )
        self.extra_head = CategorySpecificMLP(
            num_categories=num_categories,
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.action_groups.get("extra_control_target_q", 0),
        )
        self.fallback_decoders = nn.ModuleDict(
            {
                name: CategorySpecificMLP(
                    num_categories=num_categories,
                    input_dim=self.hidden_dim,
                    hidden_dim=self.hidden_dim,
                    output_dim=width,
                )
                for name, width in self.action_groups.items()
                if name
                not in {
                    "future_dif_local_key_pos",
                    "future_local_key_pos",
                    "future_local_key_rot",
                    "extra_control_target_q",
                }
            }
        )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.keypoint_embedding, mean=0.0, std=0.02)
        _reset_module_tree(self)

    def _infer_keypoint_count(self) -> int:
        counts = []
        if self.action_groups.get("future_dif_local_key_pos", 0) > 0:
            counts.append(self.action_groups["future_dif_local_key_pos"] // 3)
        if self.action_groups.get("future_local_key_pos", 0) > 0:
            counts.append(self.action_groups["future_local_key_pos"] // 3)
        if self.action_groups.get("future_local_key_rot", 0) > 0:
            counts.append(self.action_groups["future_local_key_rot"] // 4)
        counts = [int(count) for count in counts if count > 0]
        if not counts:
            return 1
        if len(set(counts)) != 1:
            raise ValueError(f"Inconsistent G1 keypoint counts inferred from action groups: {counts}")
        return counts[0]

    @property
    def action_dim(self) -> int:
        return sum(self.action_groups.values())

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        global_tokens = self.global_norm(self.input_projection(x))
        keypoint_tokens = global_tokens.unsqueeze(2) + self.keypoint_embedding.to(
            dtype=global_tokens.dtype,
            device=global_tokens.device,
        )

        spatial = keypoint_tokens.reshape(B * T, self.keypoint_count, self.hidden_dim)
        spatial = self.spatial_mixer(spatial)
        keypoint_tokens = spatial.reshape(B, T, self.keypoint_count, self.hidden_dim)

        temporal = keypoint_tokens.permute(0, 2, 1, 3).reshape(
            B * self.keypoint_count,
            T,
            self.hidden_dim,
        )
        temporal = self.temporal_mixer(temporal)
        keypoint_tokens = temporal.reshape(B, self.keypoint_count, T, self.hidden_dim).permute(
            0,
            2,
            1,
            3,
        )

        pooled_keypoints = keypoint_tokens.mean(dim=2)
        global_context = global_tokens + self.fused_state_projection(pooled_keypoints)
        flat_keypoints = keypoint_tokens.reshape(B, T * self.keypoint_count, self.hidden_dim)

        outputs: list[torch.Tensor] = []
        for name, width in self.action_groups.items():
            if name == "future_dif_local_key_pos":
                value = self.dif_pos_head(flat_keypoints, cat_ids).reshape(
                    B,
                    T,
                    self.keypoint_count * 3,
                )
            elif name == "future_local_key_pos":
                value = self.pos_head(flat_keypoints, cat_ids).reshape(
                    B,
                    T,
                    self.keypoint_count * 3,
                )
            elif name == "future_local_key_rot":
                value = self.rot_head(flat_keypoints, cat_ids).reshape(
                    B,
                    T,
                    self.keypoint_count * 4,
                )
            elif name == "extra_control_target_q":
                value = self.extra_head(global_context, cat_ids)
            else:
                value = self.fallback_decoders[name](global_context, cat_ids)
            if value.shape[-1] != width:
                raise ValueError(
                    f"Decoded group {name} has width {value.shape[-1]}, expected {width}"
                )
            outputs.append(value)

        return torch.cat(outputs, dim=-1)
