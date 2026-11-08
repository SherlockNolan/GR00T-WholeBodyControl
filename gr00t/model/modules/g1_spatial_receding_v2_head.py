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
from gr00t.model.modules.g1_spatial_ref_head import (
    canonicalize_quat_sequence_to_anchor_xyzw,
    normalize_quat_xyzw,
    so3_integrate_quat_xyzw,
    so3_right_compose_quat_xyzw,
    so3_right_relative_quat_xyzw,
)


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
V2_QUERY_INTERVAL_STEPS = 20


def receding_v2_previous_overlap_horizon(action_horizon: int) -> int:
    """Return the rows shared by adjacent 20-tick query-anchored chunks."""

    overlap = int(action_horizon) - V2_QUERY_INTERVAL_STEPS
    if overlap <= 0:
        raise ValueError(
            f"Spatial v2 action horizon {action_horizon} does not overlap a "
            f"{V2_QUERY_INTERVAL_STEPS}-step query interval"
        )
    return overlap


def build_receding_v2_residual_base(
    previous_overlap: torch.Tensor,
    previous_valid_mask: torch.Tensor,
    current_heading_rotations: torch.Tensor,
    *,
    action_horizon: int,
    groups: OrderedDict[str, int] = V2_ACTION_GROUPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a 60-row normalized action base from the aligned overlap.

    ``previous_overlap`` is an absolute action trajectory already represented
    in the current query heading frame.  Its valid rows must be a prefix.  The
    prefix is copied verbatim and the remaining output horizon holds the last
    valid row.  With no valid previous plan, Euclidean channels use normalized
    zero and rotations hold the current query rotation.  The returned
    canonicalized overlap is the exact tensor that should be sent through the
    ordinary Euclidean condition encoder; this makes its quaternion features
    invariant to a whole-trajectory q/-q flip.
    """

    if OrderedDict(groups) != V2_ACTION_GROUPS:
        raise ValueError("Residual Spatial v2 requires the exact 18+24+20 layout")
    if previous_overlap.ndim != 3 or previous_overlap.shape[-1] != V2_ACTION_DIM:
        raise ValueError(f"Previous overlap must be [B,L,62], got {tuple(previous_overlap.shape)}")
    expected_overlap = receding_v2_previous_overlap_horizon(action_horizon)
    if previous_overlap.shape[1] != expected_overlap:
        raise ValueError(
            f"Previous overlap has {previous_overlap.shape[1]} rows; "
            f"expected {expected_overlap} for horizon {action_horizon}"
        )
    if tuple(previous_valid_mask.shape) != tuple(previous_overlap.shape[:2]):
        raise ValueError(
            f"Previous valid mask must match [B,L], got {tuple(previous_valid_mask.shape)}"
        )
    if current_heading_rotations.shape != (previous_overlap.shape[0], 6, 4):
        raise ValueError(
            "Current heading rotations must be [B,6,4], got "
            f"{tuple(current_heading_rotations.shape)}"
        )

    valid = previous_valid_mask > 0.5
    valid_counts = valid.sum(dim=1)
    prefix = torch.arange(expected_overlap, device=valid.device).view(1, -1) < valid_counts.view(
        -1, 1
    )
    if not bool(torch.equal(valid, prefix)):
        raise ValueError("Previous overlap valid rows must form a contiguous prefix")

    slices = _group_slices(groups)
    rotation_slice = slices["future_heading_key_rot"]
    current_rotations = normalize_quat_xyzw(current_heading_rotations)
    canonical_previous = previous_overlap.clone()
    previous_rotations = previous_overlap[..., rotation_slice].reshape(
        previous_overlap.shape[0], expected_overlap, 6, 4
    )
    previous_rotations = canonicalize_quat_sequence_to_anchor_xyzw(
        previous_rotations, current_rotations
    )
    canonical_previous[..., rotation_slice] = previous_rotations.reshape(
        previous_overlap.shape[0], expected_overlap, 24
    )

    base = torch.zeros(
        previous_overlap.shape[0],
        int(action_horizon),
        V2_ACTION_DIM,
        device=previous_overlap.device,
        dtype=previous_overlap.dtype,
    )
    base_rotations = current_rotations[:, None].expand(-1, int(action_horizon), -1, -1)
    base[..., rotation_slice] = base_rotations.reshape(
        previous_overlap.shape[0], int(action_horizon), 24
    )

    valid_expanded = valid.unsqueeze(-1)
    base[:, :expected_overlap] = torch.where(
        valid_expanded, canonical_previous, base[:, :expected_overlap]
    )
    if bool((valid_counts > 0).any()):
        last_index = (valid_counts - 1).clamp_min(0)
        gather_index = last_index[:, None, None].expand(-1, 1, V2_ACTION_DIM)
        last_value = torch.gather(canonical_previous, 1, gather_index)
        tail_rows = torch.arange(int(action_horizon), device=base.device).view(
            1, -1
        ) >= valid_counts.view(-1, 1)
        has_previous = (valid_counts > 0).view(-1, 1, 1)
        base = torch.where(
            (tail_rows.unsqueeze(-1) & has_previous),
            last_value.expand(-1, int(action_horizon), -1),
            base,
        )
    return base, canonical_previous


def _smooth_unit_rms_noise(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    temporal_kernel: int,
    vector_width: int | None = None,
) -> torch.Tensor:
    """Generate temporally correlated noise with unit RMS physical magnitude."""

    if len(shape) < 3:
        raise ValueError(f"Smooth trajectory noise needs [B,T,...], got {shape}")
    work = torch.randn(*shape, device=device, dtype=torch.float32)
    batch, horizon = shape[:2]
    channels = int(work[0, 0].numel())
    work = work.reshape(batch, horizon, channels).transpose(1, 2)
    kernel = max(1, min(int(temporal_kernel), int(horizon)))
    if kernel % 2 == 0:
        kernel = max(1, kernel - 1)
    if kernel > 1:
        work = F.avg_pool1d(work, kernel_size=kernel, stride=1, padding=kernel // 2)
    work = work.transpose(1, 2).reshape(shape)
    if vector_width is not None:
        if shape[-1] != int(vector_width):
            raise ValueError(f"Noise vector width mismatch: {shape[-1]} vs {vector_width}")
        magnitude_squared = work.square().sum(dim=-1)
    else:
        magnitude_squared = work.square()
    reduction_dims = tuple(range(1, magnitude_squared.ndim))
    rms = magnitude_squared.mean(dim=reduction_dims, keepdim=True).sqrt()
    while rms.ndim < work.ndim:
        rms = rms.unsqueeze(-1)
    return (work / rms.clamp_min(1e-6)).to(dtype=dtype)


def add_calibrated_receding_v2_previous_noise(
    previous_overlap: torch.Tensor,
    previous_valid_mask: torch.Tensor,
    action_scale: torch.Tensor,
    noisy_sample_mask: torch.Tensor,
    *,
    position_std_m: float,
    position_clip_m: float,
    rotation_std_rad: float,
    rotation_clip_rad: float,
    wrist_std_rad: float,
    wrist_clip_rad: float,
    hand_joint_std_rad: float,
    hand_joint_clip_rad: float,
    temporal_kernel: int = 7,
    minimum_action_scale: float = 1e-5,
    relative_std: float = 0.0,
    data_std: torch.Tensor | None = None,
    groups: OrderedDict[str, int] = V2_ACTION_GROUPS,
) -> torch.Tensor:
    """Perturb a clean absolute previous plan using physical open-loop scales.

    Euclidean noise is generated in physical units and divided by the action
    normalization scale before it is added.  Rotation noise is a smooth
    body-frame tangent composed on the right, never quaternion-component
    Gaussian noise.  Only samples selected by ``noisy_sample_mask`` and valid
    overlap rows are changed. Near-constant Euclidean channels are not perturbed:
    a physical0.045rad noise divided by an exporter std floor1e-6 would otherwise
    inject45000 normalized units. Random draws retain the original shapes so
    ordinary channels and SO(3) corruption keep exactly the same RNG stream.
    """

    if previous_overlap.ndim != 3 or previous_overlap.shape[-1] != V2_ACTION_DIM:
        raise ValueError(f"Previous overlap must be [B,L,62], got {previous_overlap.shape}")
    if previous_valid_mask.shape != previous_overlap.shape[:2]:
        raise ValueError("Previous noise mask must match [B,L]")
    if action_scale.shape != (previous_overlap.shape[0], V2_ACTION_DIM):
        raise ValueError(f"Action scale must be [B,62], got {tuple(action_scale.shape)}")
    if noisy_sample_mask.numel() != previous_overlap.shape[0]:
        raise ValueError("Noisy-sample mask must contain one value per batch row")
    parameters = (
        position_std_m,
        position_clip_m,
        rotation_std_rad,
        rotation_clip_rad,
        wrist_std_rad,
        wrist_clip_rad,
        hand_joint_std_rad,
        hand_joint_clip_rad,
    )
    if any(float(value) < 0.0 for value in parameters):
        raise ValueError("Previous-plan noise scales and clips must be non-negative")
    if not 0.0 <= float(minimum_action_scale) < float("inf"):
        raise ValueError("Previous noise minimum action scale must be finite and non-negative")
    if not 0.0 <= float(relative_std) < float("inf"):
        raise ValueError(
            "Previous relative noise standard deviation must be finite and non-negative"
        )

    if data_std is not None:
        if (
            data_std.shape != action_scale.shape
            or not bool(torch.isfinite(data_std).all())
            or bool((data_std < 0).any())
        ):
            raise ValueError("Previous data std must be finite nonnegative [B,62]")
    slices = _group_slices(groups)
    result = previous_overlap.clone()
    batch, horizon = previous_overlap.shape[:2]
    apply_mask = (previous_valid_mask > 0.5) * noisy_sample_mask.reshape(batch, 1).to(
        device=previous_overlap.device
    ).bool()

    def clipped_vector_noise(
        shape: tuple[int, ...], std: float, clip: float, vector_width: int | None
    ) -> torch.Tensor:
        noise = _smooth_unit_rms_noise(
            shape,
            device=previous_overlap.device,
            dtype=previous_overlap.dtype,
            temporal_kernel=temporal_kernel,
            vector_width=vector_width,
        ) * float(std)
        if float(clip) > 0.0:
            if vector_width is None:
                noise = noise.clamp(min=-float(clip), max=float(clip))
            else:
                magnitude = noise.norm(dim=-1, keepdim=True)
                noise = noise * (float(clip) / magnitude.clamp_min(1e-8)).clamp(max=1.0)
        return noise

    def normalize_euclidean_noise(noise, group_slice, physical_component_std):
        raw_scale = action_scale[:, None, group_slice].to(device=result.device, dtype=result.dtype)
        if float(relative_std) > 0 and data_std is not None:
            # Physical dataset std is distinct from the normalization affine:
            # a constant channel can intentionally use identity normalization.
            sigma_data = data_std[:, None, group_slice].float()
            decode_scale = raw_scale.float().abs()
            active = (
                (sigma_data >= float(minimum_action_scale)) & (sigma_data > 0) & (decode_scale > 0)
            )
            sigma_physical = (float(relative_std) * sigma_data).clamp_max(
                float(physical_component_std)
            )
            sigma_normalized = sigma_physical / decode_scale.clamp_min(
                torch.finfo(torch.float32).tiny
            )
            perturbation = noise.float() / float(physical_component_std) * sigma_normalized
            return torch.where(active, perturbation, torch.zeros_like(perturbation)).to(
                result.dtype
            )
        if float(relative_std) > 0:
            # sigma_noise_i = min(physical_sigma, relative_std * data_sigma_i).
            # Work directly in normalized units: do not form a huge noise/sigma
            # intermediate on constant channels. Zero-scale channels get no noise.
            scale = raw_scale.float().abs()
            safe_scale = scale.clamp_min(torch.finfo(torch.float32).tiny)
            normalized_std = (float(physical_component_std) / safe_scale).clamp_max(
                float(relative_std)
            )
            normalized = noise.float() / float(physical_component_std) * normalized_std
            return torch.where(scale > 0, normalized, torch.zeros_like(normalized)).to(result.dtype)
        active = raw_scale.abs() >= float(minimum_action_scale)
        # Mask BEFORE dividing: FP16 could overflow toInf on inactive channels,
        # and multiplyingInf by0 afterwards would produceNaN.
        safe_scale = torch.where(active, raw_scale.clamp_min(1e-8), torch.ones_like(raw_scale))
        return torch.where(active, noise / safe_scale, torch.zeros_like(noise))

    position_slice = slices["future_heading_xy_world_z_key_pos"]
    if float(position_std_m) > 0.0:
        noise_m = clipped_vector_noise(
            (batch, horizon, 6, 3), position_std_m, position_clip_m, 3
        ).reshape(batch, horizon, 18)
        result[..., position_slice] = result[..., position_slice] + normalize_euclidean_noise(
            noise_m, position_slice, float(position_std_m) / (3.0**0.5)
        ) * apply_mask.unsqueeze(-1)

    rotation_slice = slices["future_heading_key_rot"]
    rotations = normalize_quat_xyzw(result[..., rotation_slice].reshape(batch, horizon, 6, 4))
    if float(rotation_std_rad) > 0.0:
        tangent = clipped_vector_noise(
            (batch, horizon, 6, 3), rotation_std_rad, rotation_clip_rad, 3
        )
        tangent = tangent * apply_mask[:, :, None, None]
        rotations = so3_integrate_quat_xyzw(rotations, tangent)
    result[..., rotation_slice] = rotations.reshape(batch, horizon, 24)

    control_slice = slices["extra_control_target"]
    wrist_slice = slice(control_slice.start, control_slice.start + 6)
    hand_slice = slice(control_slice.start + 6, control_slice.stop)
    for group_slice, width, std, clip in (
        (wrist_slice, 6, wrist_std_rad, wrist_clip_rad),
        (hand_slice, 14, hand_joint_std_rad, hand_joint_clip_rad),
    ):
        if float(std) <= 0.0:
            continue
        noise_rad = clipped_vector_noise((batch, horizon, width), std, clip, None)
        result[..., group_slice] = result[..., group_slice] + normalize_euclidean_noise(
            noise_rad, group_slice, float(std)
        ) * apply_mask.unsqueeze(-1)
    return result


def encode_receding_v2_action_residual(
    absolute_action: torch.Tensor,
    residual_base: torch.Tensor,
    groups: OrderedDict[str, int] = V2_ACTION_GROUPS,
) -> torch.Tensor:
    """Encode an absolute normalized action as an additive/right-SO(3) residual."""

    if absolute_action.shape != residual_base.shape:
        raise ValueError(
            f"Absolute action/base mismatch: {absolute_action.shape} vs {residual_base.shape}"
        )
    slices = _group_slices(groups)
    encoded = absolute_action - residual_base
    rotation_slice = slices["future_heading_key_rot"]
    base_rotation = residual_base[..., rotation_slice].reshape(*absolute_action.shape[:-1], 6, 4)
    target_rotation = absolute_action[..., rotation_slice].reshape(
        *absolute_action.shape[:-1], 6, 4
    )
    relative_rotation = so3_right_relative_quat_xyzw(base_rotation, target_rotation)
    encoded[..., rotation_slice] = relative_rotation.reshape(*absolute_action.shape[:-1], 24)
    return encoded


def reconstruct_receding_v2_absolute_action(
    residual_action: torch.Tensor,
    residual_base: torch.Tensor,
    groups: OrderedDict[str, int] = V2_ACTION_GROUPS,
) -> torch.Tensor:
    """Decode additive/right-SO(3) residuals to the public absolute action ABI."""

    if residual_action.shape != residual_base.shape:
        raise ValueError(
            f"Residual action/base mismatch: {residual_action.shape} vs {residual_base.shape}"
        )
    slices = _group_slices(groups)
    absolute = residual_base + residual_action
    rotation_slice = slices["future_heading_key_rot"]
    base_rotation = residual_base[..., rotation_slice].reshape(*residual_action.shape[:-1], 6, 4)
    relative_rotation = residual_action[..., rotation_slice].reshape(
        *residual_action.shape[:-1], 6, 4
    )
    absolute_rotation = so3_right_compose_quat_xyzw(base_rotation, relative_rotation)
    absolute[..., rotation_slice] = absolute_rotation.reshape(*residual_action.shape[:-1], 24)
    return absolute


def finalize_receding_v2_action_output(
    predicted_action: torch.Tensor,
    residual_base: torch.Tensor | None,
    *,
    residual_previous40: bool,
    groups: OrderedDict[str, int] = V2_ACTION_GROUPS,
) -> torch.Tensor:
    """Apply the previous-plan base only for the explicit residual ABI.

    Absolute-previous40 uses the previous plan as a learned condition, never
    as a hard identity skip. Centralizing this decision makes that invariant
    directly testable and prevents an overlap40 refactor from restoring unit
    closed-loop feedback by accident.
    """
    if not residual_previous40:
        return predicted_action
    if residual_base is None:
        raise ValueError("residual previous40 output requires a residual base")
    return reconstruct_receding_v2_absolute_action(predicted_action, residual_base, groups)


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
        if int(condition_dim) not in (23, 27, 30, 62, 69, 76, 79, 85):
            raise ValueError(
                f"Spatial v2 condition_dim={condition_dim}; expected explicit23,27,30,76or79"
            )
        if int(max_history_length) not in (1, 3, 5, 7, 10, 13):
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
    if horizon not in (45, 60, 70, 80):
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
    quaternion_mask = (
        action_mask[..., rotation_slice].reshape(action_mask.shape[0], horizon, 6, 4).amin(dim=-1)
    )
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
    losses["quat_geodesic_smooth"] = _masked_mean(angular_speed_squared, velocity_mask)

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
