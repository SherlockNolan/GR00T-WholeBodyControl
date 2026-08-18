# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
from torch import nn

from gr00t.model.modules.embodiment_conditioned_mlp import CategorySpecificMLP


DEFAULT_G1_SPATIAL_ACTION_GROUP_ORDER = (
    "future_local_key_pos",
    "future_local_key_rot",
    "extra_control_target",
)


def parse_action_groups(
    groups: dict[str, Any] | None,
    action_dim: int,
    *,
    order: list[str] | tuple[str, ...] | None = None,
) -> OrderedDict[str, int]:
    """Build the action layout without depending on serialized dict ordering.

    These group names define contiguous slices of the model action tensor, so
    their iteration order is part of the checkpoint ABI.  ``config.json`` is
    written with sorted keys by Transformers; iterating its raw mapping changed
    the trained G1 layout from ``diff,pos,rot,control`` to alphabetical order
    after reload.  The optional list is serialized independently and retains
    its order.  Older checkpoints did not contain it, so they use the original
    canonical G1 rollout layout for backwards compatibility.
    """
    raw_groups = groups or {}
    parsed: OrderedDict[str, int] = OrderedDict()
    requested_order = order or DEFAULT_G1_SPATIAL_ACTION_GROUP_ORDER
    seen: set[str] = set()

    for name in requested_order:
        name = str(name)
        if name in seen or name not in raw_groups:
            continue
        seen.add(name)
        width = raw_groups[name]
        width_int = int(width)
        if width_int <= 0:
            continue
        parsed[name] = width_int

    # Keep custom groups usable. New runs save their explicit order, while the
    # fallback preserves legacy behavior for an old custom config that lacks it.
    for raw_name, width in raw_groups.items():
        name = str(raw_name)
        if name in seen:
            continue
        seen.add(name)
        width_int = int(width)
        if width_int <= 0:
            continue
        parsed[name] = width_int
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
    for name in ("future_local_key_pos", "extra_control_target"):
        if name not in slices:
            continue
        values = action_estimate[..., slices[name]]
        masks = valid[..., slices[name]]
        # The final two values are binary open/close triggers. Do not smooth
        # an intentional discrete gripper command through intermediate values.
        if name == "extra_control_target":
            values = values[..., :6]
            masks = masks[..., :6]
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


def g1_spatial_global_keypoint_losses(
    normalized_action_estimate: torch.Tensor,
    physical_action_target: torch.Tensor,
    action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    groups: OrderedDict[str, int],
    action_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Measure physical errors for predicted local keypoint positions.

    ``future_local_key_pos`` is a position in the fixed request-root heading
    frame, i.e. the world trajectory used by the low-level tracker after its
    request-frame origin has been removed. The current-body-relative
    ``future_dif_local_key_pos`` value is derived from this trajectory and the
    live keypoint pose by the recorder/deployment chain, so it is intentionally
    not an independent model loss.
    """

    group_name = "future_local_key_pos"
    if group_name not in groups:
        return {}

    action_offset = action_offset.to(
        device=normalized_action_estimate.device, dtype=normalized_action_estimate.dtype
    ).view(-1, 1, normalized_action_estimate.shape[-1])
    action_scale = action_scale.to(
        device=normalized_action_estimate.device, dtype=normalized_action_estimate.dtype
    ).view(-1, 1, normalized_action_estimate.shape[-1])
    predicted_physical = normalized_action_estimate * action_scale + action_offset
    target_physical = physical_action_target.to(
        device=normalized_action_estimate.device, dtype=normalized_action_estimate.dtype
    )
    slices = action_group_slices(groups)
    losses: dict[str, torch.Tensor] = {}
    group_slice = slices[group_name]
    width = int(groups[group_name])
    if width <= 0 or width % 3 != 0:
        raise ValueError(f"{group_name} must contain xyz keypoint coordinates")

    predicted = predicted_physical[..., group_slice].reshape(
        *normalized_action_estimate.shape[:-1], width // 3, 3
    )
    target = target_physical[..., group_slice].reshape(
        *normalized_action_estimate.shape[:-1], width // 3, 3
    )
    coordinate_mask = action_mask[..., group_slice].reshape(
        *normalized_action_estimate.shape[:-1], width // 3, 3
    ).to(dtype=predicted.dtype)
    point_mask = (coordinate_mask.mean(dim=-1) > 0).to(dtype=predicted.dtype)
    losses["global_keypoint_mse"] = (
        (predicted - target).square().sum(dim=-1) * point_mask
    ).sum() / (
        point_mask.sum() + 1e-6
    )

    keypoint_count = width // 3
    pair_predicted = predicted.unsqueeze(-2) - predicted.unsqueeze(-3)
    pair_target = target.unsqueeze(-2) - target.unsqueeze(-3)
    pair_mask = point_mask.unsqueeze(-1) * point_mask.unsqueeze(-2)
    upper_triangle = torch.triu(
        torch.ones(
            (keypoint_count, keypoint_count),
            dtype=predicted.dtype,
            device=predicted.device,
        ),
        diagonal=1,
    ).view(1, 1, keypoint_count, keypoint_count)
    pair_mask = pair_mask * upper_triangle
    losses["global_keypoint_pair_mse"] = (
        (pair_predicted - pair_target).square().sum(dim=-1) * pair_mask
    ).sum() / (pair_mask.sum() + 1e-6)
    return losses


def g1_spatial_rotation_geodesic_loss(
    normalized_action_estimate: torch.Tensor,
    physical_action_target: torch.Tensor,
    action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    groups: OrderedDict[str, int],
    action_mask: torch.Tensor,
    *,
    quat_group: str = "future_local_key_rot",
    quat_width: int = 4,
) -> torch.Tensor:
    """Supervise physical local-keypoint rotations by stable SO(3) distance."""

    return g1_spatial_rotation_losses(
        normalized_action_estimate,
        physical_action_target,
        action_offset,
        action_scale,
        groups,
        action_mask,
        quat_group=quat_group,
        quat_width=quat_width,
    )["absolute_geodesic_rad2"]


def _quat_geodesic_angle_xyzw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Sign-invariant SO(3) angle with stable gradients near zero error."""

    # Compute the SO(3) metric in fp32.  In bf16, values close to one round to
    # exactly one; differentiating sqrt(1 - dot**2) there produces 0 * inf and
    # poisons the first full-backbone optimizer update.  Keeping a small open
    # interval at the endpoint makes the loss finite without changing rollout
    # quaternion projection.
    a = normalize_quat_xyzw(a.float())
    b = normalize_quat_xyzw(b.float())
    dot = (a * b).sum(dim=-1).abs().clamp(max=1.0 - 1e-6)
    sin_half = (1.0 - dot.square()).clamp_min(0.0).sqrt()
    return 2.0 * torch.atan2(sin_half, dot)


def _quat_conjugate_xyzw(quat: torch.Tensor) -> torch.Tensor:
    return torch.cat((-quat[..., :3], quat[..., 3:4]), dim=-1)


def _quat_multiply_xyzw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    av, aw = a[..., :3], a[..., 3:4]
    bv, bw = b[..., :3], b[..., 3:4]
    vector = aw * bv + bw * av + torch.cross(av, bv, dim=-1)
    scalar = aw * bw - (av * bv).sum(dim=-1, keepdim=True)
    return torch.cat((vector, scalar), dim=-1)


def so3_sample_uniform_quat_xyzw(shape: tuple[int, ...], *, device, dtype) -> torch.Tensor:
    """Sample Haar-uniform SO(3) rotations through normalized S^3 samples."""

    sample = torch.randn(*shape, 4, device=device, dtype=torch.float32)
    return normalize_quat_xyzw(sample).to(dtype=dtype)


def so3_exp_quat_xyzw(rotvec: torch.Tensor) -> torch.Tensor:
    """SO(3) exponential map, returning an xyzw unit quaternion."""

    work = rotvec.float()
    theta = work.norm(dim=-1, keepdim=True)
    half = 0.5 * theta
    # sin(theta/2)/theta has the stable limit 1/2 at the origin.
    scale = torch.where(
        theta > 1e-6,
        torch.sin(half) / theta.clamp_min(1e-6),
        0.5 - theta.square() / 48.0,
    )
    quat = torch.cat((work * scale, torch.cos(half)), dim=-1)
    return normalize_quat_xyzw(quat).to(dtype=rotvec.dtype)


def so3_log_quat_xyzw(quat: torch.Tensor) -> torch.Tensor:
    """Shortest-path SO(3) logarithm from an xyzw quaternion."""

    work = normalize_quat_xyzw(quat.float())
    # q and -q are the same rotation. Select w >= 0 so the returned tangent
    # vector is the principal rotation with norm in [0, pi].
    work = torch.where(work[..., 3:4] < 0.0, -work, work)
    vector, scalar = work[..., :3], work[..., 3:4]
    sin_half = vector.norm(dim=-1, keepdim=True)
    theta = 2.0 * torch.atan2(sin_half, scalar.clamp_min(0.0))
    scale = torch.where(
        sin_half > 1e-6,
        theta / sin_half.clamp_min(1e-6),
        2.0 + sin_half.square() / 3.0,
    )
    return (vector * scale).to(dtype=quat.dtype)


def so3_relative_log_xyzw(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Body-frame tangent taking ``source`` to ``target`` on SO(3)."""

    source = normalize_quat_xyzw(source)
    target = normalize_quat_xyzw(target)
    relative = _quat_multiply_xyzw(_quat_conjugate_xyzw(source), target)
    return so3_log_quat_xyzw(relative)


def so3_integrate_quat_xyzw(quat: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Right-trivialized group update ``R <- R Exp(omega)``."""

    return normalize_quat_xyzw(_quat_multiply_xyzw(quat, so3_exp_quat_xyzw(omega)))


def g1_spatial_rotation_losses(
    normalized_action_estimate: torch.Tensor,
    physical_action_target: torch.Tensor,
    action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    groups: OrderedDict[str, int],
    action_mask: torch.Tensor,
    *,
    quat_group: str = "future_local_key_rot",
    quat_width: int = 4,
) -> dict[str, torch.Tensor]:
    """Absolute/relative SO(3) losses plus a quaternion gauge stabilizer.

    ``future_local_key_rot`` is an identity-embedded modality, so its model
    action slice is already a physical xyzw quaternion.  ``action_offset`` and
    ``action_scale`` remain in the signature for compatibility with the other
    physical action losses but must not be applied to this group.
    """

    del action_offset, action_scale

    if quat_group not in groups:
        zero = torch.zeros(
            (), device=normalized_action_estimate.device, dtype=normalized_action_estimate.dtype
        )
        return {
            "absolute_geodesic_rad2": zero,
            "relative_geodesic_rad2": zero,
            "quat_norm": zero,
        }
    group_slice = action_group_slices(groups)[quat_group]
    width = int(groups[quat_group])
    if width <= 0 or width % int(quat_width) != 0:
        raise ValueError(f"{quat_group} must be a packed xyzw quaternion group")
    predicted_raw = normalized_action_estimate[..., group_slice].reshape(
        *normalized_action_estimate.shape[:-1], width // int(quat_width), int(quat_width)
    )
    target = physical_action_target.to(
        device=normalized_action_estimate.device, dtype=normalized_action_estimate.dtype
    )[..., group_slice].reshape(*normalized_action_estimate.shape[:-1], width // int(quat_width), int(quat_width))
    predicted = normalize_quat_xyzw(predicted_raw)
    target = normalize_quat_xyzw(target)
    mask = action_mask[..., group_slice].reshape(
        *normalized_action_estimate.shape[:-1], width // int(quat_width), int(quat_width)
    )
    quat_mask = (mask.to(dtype=predicted.dtype).mean(dim=-1) > 0).to(dtype=predicted.dtype)
    angle = _quat_geodesic_angle_xyzw(predicted, target)
    absolute = (angle.square() * quat_mask).sum() / (quat_mask.sum() + 1e-6)

    relative = torch.zeros_like(absolute)
    if predicted.shape[-3] > 1:
        predicted_delta = _quat_multiply_xyzw(
            _quat_conjugate_xyzw(predicted[..., :-1, :, :]), predicted[..., 1:, :, :]
        )
        target_delta = _quat_multiply_xyzw(
            _quat_conjugate_xyzw(target[..., :-1, :, :]), target[..., 1:, :, :]
        )
        pair_mask = quat_mask[..., :-1, :] * quat_mask[..., 1:, :]
        relative_angle = _quat_geodesic_angle_xyzw(predicted_delta, target_delta)
        relative = (relative_angle.square() * pair_mask).sum() / (pair_mask.sum() + 1e-6)

    raw_norm = predicted_raw.norm(dim=-1)
    norm_loss = ((raw_norm - 1.0).square() * quat_mask).sum() / (quat_mask.sum() + 1e-6)
    return {
        "absolute_geodesic_rad2": absolute,
        "relative_geodesic_rad2": relative,
        "quat_norm": norm_loss,
    }


def g1_spatial_extra_control_losses(
    normalized_action_estimate: torch.Tensor,
    physical_action_target: torch.Tensor,
    action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    groups: OrderedDict[str, int],
    action_mask: torch.Tensor,
    *,
    control_group: str = "extra_control_target",
    wrist_dim: int = 6,
) -> dict[str, torch.Tensor]:
    """Supervise wrist and hand control targets in physical joint space.

    ``extra_control_target`` contains six wrist targets in radians followed by
    the left/right binary gripper-close triggers. It intentionally does not
    expose individual hand joints: the runtime maps each trigger to the same
    open/closed hand templates used during collection.
    """

    if control_group not in groups:
        return {}
    group_slice = action_group_slices(groups)[control_group]
    action_offset = action_offset.to(
        device=normalized_action_estimate.device, dtype=normalized_action_estimate.dtype
    ).view(-1, 1, normalized_action_estimate.shape[-1])
    action_scale = action_scale.to(
        device=normalized_action_estimate.device, dtype=normalized_action_estimate.dtype
    ).view(-1, 1, normalized_action_estimate.shape[-1])
    predicted = (normalized_action_estimate * action_scale + action_offset)[..., group_slice]
    target = physical_action_target.to(
        device=normalized_action_estimate.device, dtype=normalized_action_estimate.dtype
    )[..., group_slice]
    mask = action_mask[..., group_slice].to(dtype=predicted.dtype)
    def masked_errors(
        predicted_values: torch.Tensor,
        target_values: torch.Tensor,
        mask_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        denominator = mask_values.sum() + 1e-6
        return (
            ((predicted_values - target_values).square() * mask_values).sum() / denominator,
            ((predicted_values - target_values).abs() * mask_values).sum() / denominator,
        )

    target_mse, target_mae = masked_errors(predicted, target, mask)
    terms = {
        "target_mse_rad2": target_mse,
        "target_mae_rad": target_mae,
    }
    split = max(0, min(int(wrist_dim), predicted.shape[-1]))
    if split:
        wrist_mse, wrist_mae = masked_errors(
            predicted[..., :split], target[..., :split], mask[..., :split]
        )
        terms["wrist_mse_rad2"] = wrist_mse
        terms["wrist_mae_rad"] = wrist_mae
    if split < predicted.shape[-1]:
        trigger_mse, trigger_mae = masked_errors(
            predicted[..., split:], target[..., split:], mask[..., split:]
        )
        terms["gripper_trigger_mse"] = trigger_mse
        terms["gripper_trigger_mae"] = trigger_mae
    return terms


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
            output_dim=3,
        )
        self.extra_head = CategorySpecificMLP(
            num_categories=num_categories,
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            # The two binary gripper triggers are predicted by the independent
            # vision-language-state classifier, not transported through flow.
            output_dim=min(6, self.action_groups.get("extra_control_target", 0)),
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
                    "future_local_key_pos",
                    "future_local_key_rot",
                    "extra_control_target",
                }
            }
        )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.keypoint_embedding, mean=0.0, std=0.02)
        _reset_module_tree(self)

    def _infer_keypoint_count(self) -> int:
        counts = []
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

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> dict[str, torch.Tensor]:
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

        outputs: dict[str, torch.Tensor] = {}
        for name, width in self.action_groups.items():
            if name == "future_local_key_pos":
                value = self.pos_head(flat_keypoints, cat_ids).reshape(
                    B,
                    T,
                    self.keypoint_count * 3,
                )
            elif name == "future_local_key_rot":
                value = self.rot_head(flat_keypoints, cat_ids).reshape(
                    B,
                    T,
                    self.keypoint_count * 3,
                )
            elif name == "extra_control_target":
                value = self.extra_head(global_context, cat_ids)
            else:
                value = self.fallback_decoders[name](global_context, cat_ids)
            expected_width = width
            if name == "future_local_key_rot":
                expected_width = self.keypoint_count * 3
            elif name == "extra_control_target":
                expected_width = min(6, width)
            if value.shape[-1] != expected_width:
                raise ValueError(
                    f"Decoded group {name} has width {value.shape[-1]}, expected {expected_width}"
                )
            outputs[name] = value

        return outputs


class G1SpatialTriggerClassifier(nn.Module):
    """Predict one left/right close command for the current VLA request."""

    def __init__(
        self,
        *,
        vl_dim: int,
        state_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.vl_projection = nn.Sequential(
            nn.LayerNorm(int(vl_dim)),
            nn.Linear(int(vl_dim), int(hidden_dim)),
            nn.SiLU(),
        )
        self.state_projection = nn.Sequential(
            nn.LayerNorm(int(state_dim)),
            nn.Linear(int(state_dim), int(hidden_dim)),
            nn.SiLU(),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * int(hidden_dim)),
            nn.Linear(2 * int(hidden_dim), int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), 2),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        _reset_module_tree(self)

    def forward(
        self,
        vl_tokens: torch.Tensor,
        state_tokens: torch.Tensor,
        vl_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vl = self.vl_projection(vl_tokens)
        if vl_attention_mask is None:
            vl_pooled = vl.mean(dim=1)
        else:
            mask = vl_attention_mask.to(device=vl.device, dtype=vl.dtype).unsqueeze(-1)
            vl_pooled = (vl * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        state_pooled = self.state_projection(state_tokens).mean(dim=1)
        fused = torch.cat((vl_pooled, state_pooled), dim=-1)
        return self.classifier(fused)
