# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from gr00t.model.modules.embodiment_conditioned_mlp import CategorySpecificMLP


DEFAULT_G1_SPATIAL_ACTION_GROUP_ORDER = (
    "future_heading_xy_world_z_key_pos",
    "future_heading_key_rot",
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


def rectified_flow_endpoint(
    noisy_trajectory: torch.Tensor,
    predicted_velocity: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct x_1 from x_t and a rectified-flow velocity estimate."""

    return noisy_trajectory + (1.0 - time) * predicted_velocity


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
    quat_group: str = "future_heading_key_rot",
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
    quat_group: str = "future_heading_key_rot",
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
            dots = (quat_proj[..., 1:, :, :] * quat_proj[..., :-1, :, :]).sum(dim=-1, keepdim=True)
            pair_valid = quat_valid[..., 1:, :, :] * quat_valid[..., :-1, :, :]
            losses["quat_geodesic_smooth"] = ((1.0 - dots.abs()).square() * pair_valid).sum() / (
                pair_valid.sum() + 1e-6
            )

    smooth_parts = []
    smooth_masks = []
    for name in ("future_heading_xy_world_z_key_pos", "extra_control_target"):
        if name not in slices:
            continue
        values = action_estimate[..., slices[name]]
        masks = valid[..., slices[name]]
        # The final fourteen values are contact-sensitive hand joint targets.
        # Do not smooth a rapid physical close through intermediate values.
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


def g1_spatial_keypoint_position_losses(
    normalized_action_estimate: torch.Tensor,
    physical_action_target: torch.Tensor,
    action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    groups: OrderedDict[str, int],
    action_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Measure physical errors for predicted heading-XY/world-Z positions.

    ``future_heading_xy_world_z_key_pos`` uses request-root-relative heading
    XY and absolute world Z. It is the fixed world trajectory used by the
    low-level tracker after its planar request-frame origin has been removed.
    The current-pelvis-base-relative
    ``future_dif_local_key_pos`` value is derived from this trajectory and the
    live keypoint pose by the recorder/deployment chain, so it is intentionally
    not an independent model loss.
    """

    group_name = "future_heading_xy_world_z_key_pos"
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
    coordinate_mask = (
        action_mask[..., group_slice]
        .reshape(*normalized_action_estimate.shape[:-1], width // 3, 3)
        .to(dtype=predicted.dtype)
    )
    point_mask = (coordinate_mask.mean(dim=-1) > 0).to(dtype=predicted.dtype)
    losses["keypoint_position_mse"] = (
        (predicted - target).square().sum(dim=-1) * point_mask
    ).sum() / (point_mask.sum() + 1e-6)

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
    losses["keypoint_pair_mse"] = (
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
    quat_group: str = "future_heading_key_rot",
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


def so3_right_relative_quat_xyzw(
    base: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Return the right/body-frame rotation taking ``base`` to ``target``.

    Quaternions use the ``xyzw`` convention and represent active rotations.
    The returned relative rotation satisfies, up to the quaternion sign gauge,

    ``target == base * relative``.

    In matrix notation this is ``R_relative = R_base.T @ R_target``.  The
    representative is chosen in the identity hemisphere (non-negative scalar
    component), making the result invariant to independently replacing either
    input quaternion by its antipode away from the unavoidable pi-rotation
    gauge boundary.
    """

    base = normalize_quat_xyzw(base)
    target = normalize_quat_xyzw(target)
    relative = normalize_quat_xyzw(_quat_multiply_xyzw(_quat_conjugate_xyzw(base), target))
    return torch.where(relative[..., 3:4] < 0.0, -relative, relative)


def so3_right_compose_quat_xyzw(
    base: torch.Tensor,
    relative: torch.Tensor,
) -> torch.Tensor:
    """Apply a right/body-frame ``relative`` rotation to ``base``.

    Both inputs and the returned quaternion use ``xyzw``.  In matrix notation
    this computes ``R_result = R_base @ R_relative``.  The output is normalized
    but its quaternion sign is intentionally not fixed: callers handling a
    trajectory should choose the sign continuously with
    :func:`canonicalize_quat_sequence_to_anchor_xyzw`.
    """

    base = normalize_quat_xyzw(base)
    relative = normalize_quat_xyzw(relative)
    return normalize_quat_xyzw(_quat_multiply_xyzw(base, relative))


def canonicalize_quat_sequence_to_anchor_xyzw(
    quat: torch.Tensor,
    anchor: torch.Tensor,
) -> torch.Tensor:
    """Normalize and sign-canonicalize an ``[..., T, K, 4]`` trajectory.

    The first row of every keypoint is aligned to the corresponding
    ``[..., K, 4]`` anchor, then each later row is aligned to its preceding
    canonicalized row.  This removes the otherwise arbitrary first-row sign
    left by ordinary temporal hemisphere canonicalization.  It is important
    when quaternion coordinates are passed through a Euclidean conditioner,
    even though downstream SO(3) metrics themselves are sign invariant.

    No physical rotation is changed; only unit projection and the ``q/-q``
    representative are selected.  ``anchor`` may use any leading dimensions
    broadcastable to the sequence's leading dimensions.
    """

    if quat.ndim < 3 or quat.shape[-1] != 4:
        raise ValueError(
            f"Quaternion sequence must have shape [..., T, K, 4], got {tuple(quat.shape)}"
        )
    if quat.shape[-3] <= 0:
        raise ValueError("Quaternion sequence must contain at least one timestep")
    if anchor.shape[-1] != 4:
        raise ValueError(f"Quaternion anchor must end in width 4, got {tuple(anchor.shape)}")

    quat = normalize_quat_xyzw(quat)
    anchor = normalize_quat_xyzw(anchor).to(device=quat.device, dtype=quat.dtype)
    first = quat[..., 0, :, :]
    try:
        anchor = torch.broadcast_to(anchor, first.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"Quaternion anchor shape {tuple(anchor.shape)} is not broadcastable "
            f"to first-row shape {tuple(first.shape)}"
        ) from exc
    first = torch.where(
        (first * anchor).sum(dim=-1, keepdim=True) < 0.0,
        -first,
        first,
    )
    chunks = [first.unsqueeze(-3)]
    previous = first
    for index in range(1, quat.shape[-3]):
        current = quat[..., index, :, :]
        current = torch.where(
            (current * previous).sum(dim=-1, keepdim=True) < 0.0,
            -current,
            current,
        )
        chunks.append(current.unsqueeze(-3))
        previous = current
    return torch.cat(chunks, dim=-3)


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


@torch.no_grad()
def so3_trajectory_log_xyzw(
    source: torch.Tensor, target: torch.Tensor, valid: torch.Tensor | None = None
) -> torch.Tensor:
    """A time-continuous logarithm for each valid trajectory segment/keypoint.

    Only flow-training bridges use this lift; geodesic pose/temporal metrics
    keep the principal SO(3) log. Inputs broadcast to [..., T, K, 4]; valid is
    [..., T]. Antipodal quaternion signs are removed by a vectorized prefix
    product, with independent restarts at invalid-frame gaps. One sign for the
    WHOLE segment then chooses the lift furthest from the -identity log pole.
    Angles may exceed pi, preserving the same physical target without a pi-cut
    jump. A full winding through both quaternion poles has no single log chart;
    reject its singular case explicitly instead of inventing a zero tangent.
    This detached label computation adds no model forward/backward or RNG draw.
    """
    source, target = torch.broadcast_tensors(source.float(), target.float())
    if source.ndim < 3 or source.shape[-1] != 4 or source.shape[-3] == 0:
        raise ValueError("Rotation trajectories require [..., T, K, 4]")
    if valid is None:
        valid = torch.ones(source.shape[:-2], device=source.device, dtype=torch.bool)
    elif valid.shape != source.shape[:-2]:
        raise ValueError("Rotation trajectory mask must be [..., T]")
    else:
        valid = valid.to(device=source.device, dtype=torch.bool)
    relative = normalize_quat_xyzw(
        _quat_multiply_xyzw(
            _quat_conjugate_xyzw(normalize_quat_xyzw(source)), normalize_quat_xyzw(target)
        )
    )
    scalar = relative[..., 3]
    # Make the first representative of a segment invariant to q/-q, including
    # exactly pi (w=0), where the largest vector component breaks the tie.
    vector = relative[..., :3]
    pivot = vector.gather(-1, vector.abs().argmax(-1, keepdim=True)).squeeze(-1)
    first_sign = torch.where(torch.where(scalar.abs() < 1e-7, pivot, scalar) < 0, -1.0, 1.0)
    links = valid[..., 1:] & valid[..., :-1]
    dot = (relative[..., 1:, :, :] * relative[..., :-1, :, :]).sum(-1)
    edges = torch.cat(
        (
            torch.ones_like(scalar[..., :1, :]),
            torch.where(links[..., None] & (dot < 0), -1.0, 1.0),
        ),
        dim=-2,
    )
    prefix = edges.cumprod(dim=-2)
    prior_valid = torch.cat((torch.zeros_like(valid[..., :1]), valid[..., :-1]), -1)
    starts = valid & ~prior_valid
    tick = torch.arange(source.shape[-3], device=source.device)
    segment = torch.where(starts, tick, 0).cummax(-1).values
    index = segment[..., None].expand_as(scalar)
    initial = (first_sign * prefix).gather(-2, index)
    lifted = relative * (prefix * initial)[..., None]
    w = lifted[..., 3]
    low = torch.full_like(w, float("inf")).scatter_reduce_(
        -2, index, torch.where(valid[..., None], w, float("inf")), reduce="amin"
    )
    high = torch.full_like(w, -float("inf")).scatter_reduce_(
        -2, index, torch.where(valid[..., None], w, -float("inf")), reduce="amax"
    )
    balance = torch.where(valid[..., None], (low + high).gather(-2, index), 0.0)
    lifted = torch.where((balance < -1e-6)[..., None], -lifted, lifted)
    # Padding keeps the previous principal bridge; it cannot select a valid
    # segment's chart and it never connects two separated valid segments.
    principal = torch.where((scalar < 0)[..., None], -relative, relative)
    lifted = torch.where(valid[..., None, None], lifted, principal)
    vector, scalar = lifted[..., :3], lifted[..., 3:4]
    sin_half = vector.norm(dim=-1, keepdim=True)
    if ((sin_half[..., 0] < 1e-6) & (scalar[..., 0] < 0) & valid[..., None]).any():
        raise ValueError("Rotation flow trajectory crosses the full-turn logarithm pole")
    theta = 2.0 * torch.atan2(sin_half, scalar)
    scale = torch.where(
        sin_half > 1e-6,
        theta / sin_half.clamp_min(1e-6),
        2.0 + sin_half.square() / 3.0,
    )
    return vector * scale


def so3_integrate_quat_xyzw(quat: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Right-trivialized group update ``R <- R Exp(omega)``."""

    return normalize_quat_xyzw(_quat_multiply_xyzw(quat, so3_exp_quat_xyzw(omega)))


def _heading_xy_world_z_to_world(
    positions: torch.Tensor,
    anchor_xy_yaw: torch.Tensor,
) -> torch.Tensor:
    """Invert the request heading-frame position representation."""

    yaw = anchor_xy_yaw[:, 2].view(-1, 1, 1)
    cosine = torch.cos(yaw)
    sine = torch.sin(yaw)
    x_local = positions[..., 0]
    y_local = positions[..., 1]
    world = positions.clone()
    world[..., 0] = cosine * x_local - sine * y_local + anchor_xy_yaw[:, 0].view(-1, 1, 1)
    world[..., 1] = sine * x_local + cosine * y_local + anchor_xy_yaw[:, 1].view(-1, 1, 1)
    # Z is already an absolute world coordinate in the G1 action ABI.
    return world


def _heading_rotation_to_world(
    rotations: torch.Tensor,
    anchor_xy_yaw: torch.Tensor,
) -> torch.Tensor:
    yaw = anchor_xy_yaw[:, 2].view(-1, 1, 1)
    heading = torch.zeros((*yaw.shape, 4), device=rotations.device, dtype=rotations.dtype)
    heading[..., 2] = torch.sin(0.5 * yaw)
    heading[..., 3] = torch.cos(0.5 * yaw)
    return normalize_quat_xyzw(_quat_multiply_xyzw(heading, rotations))


def _linear_time_gather(values: torch.Tensor, sample_indices: torch.Tensor) -> torch.Tensor:
    """Linearly sample [B,H,...] values at fractional per-batch indices."""

    horizon = int(values.shape[1])
    left = sample_indices.floor().long().clamp(0, horizon - 1)
    right = (left + 1).clamp(0, horizon - 1)
    tail_shape = values.shape[2:]
    gather_shape = (*left.shape, *tail_shape)
    left_index = left.view(*left.shape, *([1] * len(tail_shape))).expand(gather_shape)
    right_index = right.view(*right.shape, *([1] * len(tail_shape))).expand(gather_shape)
    left_value = torch.gather(values, 1, left_index)
    right_value = torch.gather(values, 1, right_index)
    alpha = (sample_indices - left.to(sample_indices.dtype)).view(
        *sample_indices.shape, *([1] * len(tail_shape))
    )
    return torch.lerp(left_value, right_value, alpha)


def _so3_time_gather(rotations: torch.Tensor, sample_indices: torch.Tensor) -> torch.Tensor:
    """Geodesically sample [B,H,K,4] rotations at fractional indices."""

    horizon = int(rotations.shape[1])
    left = sample_indices.floor().long().clamp(0, horizon - 1)
    right = (left + 1).clamp(0, horizon - 1)
    index_shape = (*left.shape, rotations.shape[2], rotations.shape[3])
    left_index = left[:, :, None, None].expand(index_shape)
    right_index = right[:, :, None, None].expand(index_shape)
    left_rotation = torch.gather(rotations, 1, left_index)
    right_rotation = torch.gather(rotations, 1, right_index)
    alpha = (sample_indices - left.to(sample_indices.dtype))[:, :, None, None]
    tangent = so3_relative_log_xyzw(left_rotation, right_rotation)
    return so3_integrate_quat_xyzw(left_rotation, alpha * tangent)


def g1_spatial_async_overlap_consistency_losses(
    normalized_action_estimate: torch.Tensor,
    action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    groups: OrderedDict[str, int],
    action_mask: torch.Tensor,
    query_anchor_xy_yaw: torch.Tensor,
    trajectory_origin_time_s: torch.Tensor,
    pair_count: int,
    *,
    reference_step_s: float = 0.1,
    position_tolerance_m: float = 0.01,
    rotation_tolerance_rad: float = 0.0349065850,
    wrist_tolerance_rad: float = 0.03,
    hand_joint_tolerance_rad: float = 0.10,
    decay_s: float = 0.5,
    activation_step: int | None = None,
    pre_activation_weight: float = 0.25,
    position_velocity_tolerance_m_s: float = 0.10,
    position_acceleration_tolerance_m_s2: float = 1.0,
    rotation_velocity_tolerance_rad_s: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Match adjacent asynchronous chunks over their world-frame overlap.

    The first ``pair_count`` rows are query i and the second half query i+1.
    Each action chunk is decoded with its own loss-only root XY/yaw anchor.
    The older chunk is sampled at ``delta_t + k * reference_step_s`` and
    compared with row k of the newer chunk. Rotation interpolation follows the
    SO(3) geodesic. The tolerance arguments are robust Huber scales derived
    from the p95 overlap stability of same-stage data; they are deliberately
    independent of the looser 3 cm / 5 degree open-loop acceptance limits.
    No timing or anchor value is fed through the VLA backbone.
    """

    if pair_count <= 0:
        raise ValueError(f"pair_count must be positive, got {pair_count}")
    if normalized_action_estimate.shape[0] != 2 * pair_count:
        raise ValueError(
            "Paired consistency expects [current_batch, following_batch], got "
            f"batch={normalized_action_estimate.shape[0]}, pair_count={pair_count}"
        )
    if reference_step_s <= 0.0:
        raise ValueError(f"reference_step_s must be positive, got {reference_step_s}")
    if (
        position_tolerance_m <= 0.0
        or rotation_tolerance_rad <= 0.0
        or wrist_tolerance_rad <= 0.0
        or hand_joint_tolerance_rad <= 0.0
        or position_velocity_tolerance_m_s <= 0.0
        or position_acceleration_tolerance_m_s2 <= 0.0
        or rotation_velocity_tolerance_rad_s <= 0.0
    ):
        raise ValueError("Consistency tolerances must be positive")

    device = normalized_action_estimate.device
    work_dtype = torch.float32
    estimate = normalized_action_estimate.float()
    offset = action_offset.to(device=device, dtype=work_dtype).view(
        -1, 1, normalized_action_estimate.shape[-1]
    )
    scale = action_scale.to(device=device, dtype=work_dtype).view(
        -1, 1, normalized_action_estimate.shape[-1]
    )
    physical = estimate * scale + offset
    mask = action_mask.to(device=device, dtype=work_dtype)
    anchor = query_anchor_xy_yaw.to(device=device, dtype=work_dtype).reshape(-1, 3)
    origin_time = trajectory_origin_time_s.to(device=device, dtype=work_dtype).reshape(-1)
    slices = action_group_slices(groups)

    current_origin = origin_time[:pair_count]
    following_origin = origin_time[pair_count:]
    delta_s = following_origin - current_origin
    if torch.any(delta_s <= 0.0):
        raise ValueError(
            "Following G1 trajectory-origin times must be strictly later than current times; "
            f"received min delta {float(delta_s.min().item()):.6f}s"
        )

    horizon = int(normalized_action_estimate.shape[1])
    following_indices = torch.arange(horizon, device=device, dtype=work_dtype)
    delta_steps = delta_s / float(reference_step_s)
    # Query times are stored as float32 metadata.  A grid-aligned 0.4 s
    # interval can consequently decode as 20.00000x ticks and incorrectly
    # discard the final overlap row (70/20 should have exactly 50 rows).
    # Preserve genuinely asynchronous fractional offsets, but snap values
    # that are numerically indistinguishable from an integer control tick.
    rounded_delta_steps = delta_steps.round()
    delta_steps = torch.where(
        (delta_steps - rounded_delta_steps).abs() <= 1e-3,
        rounded_delta_steps,
        delta_steps,
    )
    current_sample_indices = delta_steps[:, None] + following_indices[None, :]
    valid_time = current_sample_indices <= float(horizon - 1) + 1e-6
    left_index = current_sample_indices.floor().long().clamp(0, horizon - 1)
    right_index = (left_index + 1).clamp(0, horizon - 1)
    if activation_step is None:
        decay = max(float(decay_s), 1e-6)
        horizon_weight = torch.exp(-following_indices * float(reference_step_s) / decay).view(
            1, horizon
        )
    else:
        activation_step = int(activation_step)
        if activation_step < 0 or activation_step >= horizon:
            raise ValueError(
                f"Consistency activation step {activation_step} is outside horizon {horizon}"
            )
        if not 0.0 <= float(pre_activation_weight) <= 1.0:
            raise ValueError("pre_activation_weight must be in [0,1]")
        # Rows before activation describe inference time that has already
        # elapsed when this chunk reaches the controller.  Keep a weak semantic
        # constraint there, but put the main budget on rows that can actually
        # be executed (new[activation_step:overlap]).
        horizon_weight = torch.where(
            following_indices < activation_step,
            torch.full_like(following_indices, float(pre_activation_weight)),
            torch.ones_like(following_indices),
        ).view(1, horizon)

    losses: dict[str, torch.Tensor] = {
        "delta_s_mean": delta_s.mean(),
        "overlap_steps_mean": valid_time.float().sum(dim=1).mean(),
    }

    position_name = "future_heading_xy_world_z_key_pos"
    if position_name in groups:
        position_slice = slices[position_name]
        width = int(groups[position_name])
        if width % 3 != 0:
            raise ValueError(f"{position_name} must contain xyz keypoints")
        positions = physical[..., position_slice].reshape(2 * pair_count, horizon, width // 3, 3)
        positions = _heading_xy_world_z_to_world(positions, anchor)
        current_position = _linear_time_gather(positions[:pair_count], current_sample_indices)
        following_position = positions[pair_count:]

        position_mask = (
            mask[..., position_slice].reshape(2 * pair_count, horizon, width // 3, 3).mean(dim=-1)
        )
        current_position_mask = position_mask[:pair_count]
        left_mask = torch.gather(
            current_position_mask, 1, left_index[:, :, None].expand(pair_count, horizon, width // 3)
        )
        right_mask = torch.gather(
            current_position_mask,
            1,
            right_index[:, :, None].expand(pair_count, horizon, width // 3),
        )
        position_valid_unweighted = (
            valid_time[:, :, None].float() * left_mask * right_mask * position_mask[pair_count:]
        )
        position_valid = position_valid_unweighted * horizon_weight[:, :, None]
        position_error_m = (current_position - following_position).norm(dim=-1)
        position_normalized_huber = F.smooth_l1_loss(
            position_error_m / float(position_tolerance_m),
            torch.zeros_like(position_error_m),
            reduction="none",
        )
        losses["position_normalized_huber"] = (position_normalized_huber * position_valid).sum() / (
            position_valid.sum() + 1e-6
        )
        losses["position_rmse_m"] = torch.sqrt(
            (position_error_m.square() * position_valid).sum() / (position_valid.sum() + 1e-6)
        )
        if horizon > 1:
            current_velocity = (current_position[:, 1:] - current_position[:, :-1]) / float(
                reference_step_s
            )
            following_velocity = (following_position[:, 1:] - following_position[:, :-1]) / float(
                reference_step_s
            )
            velocity_error = (current_velocity - following_velocity).norm(dim=-1)
            velocity_valid = (
                position_valid_unweighted[:, 1:]
                * position_valid_unweighted[:, :-1]
                * torch.minimum(horizon_weight[:, 1:], horizon_weight[:, :-1])[:, :, None]
            )
            velocity_huber = F.smooth_l1_loss(
                velocity_error / float(position_velocity_tolerance_m_s),
                torch.zeros_like(velocity_error),
                reduction="none",
            )
            losses["position_velocity_normalized_huber"] = (
                velocity_huber * velocity_valid
            ).sum() / (velocity_valid.sum() + 1e-6)
            losses["position_velocity_rmse_m_s"] = torch.sqrt(
                (velocity_error.square() * velocity_valid).sum() / (velocity_valid.sum() + 1e-6)
            )
        if horizon > 2:
            current_acceleration = (
                current_position[:, 2:] - 2.0 * current_position[:, 1:-1] + current_position[:, :-2]
            ) / float(reference_step_s) ** 2
            following_acceleration = (
                following_position[:, 2:]
                - 2.0 * following_position[:, 1:-1]
                + following_position[:, :-2]
            ) / float(reference_step_s) ** 2
            acceleration_error = (current_acceleration - following_acceleration).norm(dim=-1)
            acceleration_valid = (
                position_valid_unweighted[:, 2:]
                * position_valid_unweighted[:, 1:-1]
                * position_valid_unweighted[:, :-2]
                * torch.minimum(
                    torch.minimum(horizon_weight[:, 2:], horizon_weight[:, 1:-1]),
                    horizon_weight[:, :-2],
                )[:, :, None]
            )
            acceleration_huber = F.smooth_l1_loss(
                acceleration_error / float(position_acceleration_tolerance_m_s2),
                torch.zeros_like(acceleration_error),
                reduction="none",
            )
            losses["position_acceleration_normalized_huber"] = (
                acceleration_huber * acceleration_valid
            ).sum() / (acceleration_valid.sum() + 1e-6)
            losses["position_acceleration_rmse_m_s2"] = torch.sqrt(
                (acceleration_error.square() * acceleration_valid).sum()
                / (acceleration_valid.sum() + 1e-6)
            )

    rotation_name = "future_heading_key_rot"
    if rotation_name in groups:
        rotation_slice = slices[rotation_name]
        width = int(groups[rotation_name])
        if width % 4 != 0:
            raise ValueError(f"{rotation_name} must contain xyzw quaternions")
        rotations = normalize_quat_xyzw(
            estimate[..., rotation_slice].reshape(2 * pair_count, horizon, width // 4, 4)
        )
        rotations = _heading_rotation_to_world(rotations, anchor)
        current_rotation = _so3_time_gather(rotations[:pair_count], current_sample_indices)
        following_rotation = rotations[pair_count:]

        rotation_mask = (
            mask[..., rotation_slice].reshape(2 * pair_count, horizon, width // 4, 4).mean(dim=-1)
        )
        current_rotation_mask = rotation_mask[:pair_count]
        left_mask = torch.gather(
            current_rotation_mask, 1, left_index[:, :, None].expand(pair_count, horizon, width // 4)
        )
        right_mask = torch.gather(
            current_rotation_mask,
            1,
            right_index[:, :, None].expand(pair_count, horizon, width // 4),
        )
        rotation_valid_unweighted = (
            valid_time[:, :, None].float() * left_mask * right_mask * rotation_mask[pair_count:]
        )
        rotation_valid = rotation_valid_unweighted * horizon_weight[:, :, None]
        rotation_error_rad = so3_relative_log_xyzw(current_rotation, following_rotation).norm(
            dim=-1
        )
        rotation_normalized_huber = F.smooth_l1_loss(
            rotation_error_rad / float(rotation_tolerance_rad),
            torch.zeros_like(rotation_error_rad),
            reduction="none",
        )
        losses["rotation_normalized_huber"] = (rotation_normalized_huber * rotation_valid).sum() / (
            rotation_valid.sum() + 1e-6
        )
        losses["rotation_mean_deg"] = (
            (rotation_error_rad * rotation_valid).sum()
            / (rotation_valid.sum() + 1e-6)
            * (180.0 / torch.pi)
        )
        if horizon > 1:
            current_rotation_increment = so3_right_relative_quat_xyzw(
                current_rotation[:, :-1], current_rotation[:, 1:]
            )
            following_rotation_increment = so3_right_relative_quat_xyzw(
                following_rotation[:, :-1], following_rotation[:, 1:]
            )
            # Compare finite SO(3) increments as group elements before taking
            # the logarithm.  Directly subtracting two log vectors is only a
            # small-angle approximation and gives the wrong answer for
            # non-commuting increments.  This is the geodesic discrepancy
            # between the two right/body-frame per-tick rotations, expressed
            # as an angular-rate magnitude.
            angular_velocity_error = so3_relative_log_xyzw(
                current_rotation_increment,
                following_rotation_increment,
            ).norm(dim=-1) / float(reference_step_s)
            angular_velocity_valid = (
                rotation_valid_unweighted[:, 1:]
                * rotation_valid_unweighted[:, :-1]
                * torch.minimum(horizon_weight[:, 1:], horizon_weight[:, :-1])[:, :, None]
            )
            angular_velocity_huber = F.smooth_l1_loss(
                angular_velocity_error / float(rotation_velocity_tolerance_rad_s),
                torch.zeros_like(angular_velocity_error),
                reduction="none",
            )
            losses["rotation_velocity_normalized_huber"] = (
                angular_velocity_huber * angular_velocity_valid
            ).sum() / (angular_velocity_valid.sum() + 1e-6)
            losses["rotation_velocity_rmse_rad_s"] = torch.sqrt(
                (angular_velocity_error.square() * angular_velocity_valid).sum()
                / (angular_velocity_valid.sum() + 1e-6)
            )

    # Wrist and absolute hand joints are part of the same noised action trajectory
    # as body references. Deployment samples both on the absolute request clock,
    # so adjacent asynchronous predictions must agree on that clock too.
    control_name = "extra_control_target"
    if control_name in groups and int(groups[control_name]) >= 6:
        control_slice = slices[control_name]
        wrist_slice = slice(control_slice.start, control_slice.start + 6)
        wrists = physical[..., wrist_slice]
        current_wrist = _linear_time_gather(wrists[:pair_count], current_sample_indices)
        following_wrist = wrists[pair_count:]
        wrist_mask = mask[..., wrist_slice]
        current_wrist_mask = wrist_mask[:pair_count]
        wrist_width = int(wrist_slice.stop - wrist_slice.start)
        left_wrist_mask = torch.gather(
            current_wrist_mask,
            1,
            left_index[:, :, None].expand(pair_count, horizon, wrist_width),
        )
        right_wrist_mask = torch.gather(
            current_wrist_mask,
            1,
            right_index[:, :, None].expand(pair_count, horizon, wrist_width),
        )
        wrist_valid = (
            valid_time[:, :, None].float()
            * left_wrist_mask
            * right_wrist_mask
            * wrist_mask[pair_count:]
            * horizon_weight[:, :, None]
        )
        wrist_error = current_wrist - following_wrist
        wrist_normalized_huber = F.smooth_l1_loss(
            wrist_error / float(wrist_tolerance_rad),
            torch.zeros_like(wrist_error),
            reduction="none",
        )
        losses["wrist_normalized_huber"] = (wrist_normalized_huber * wrist_valid).sum() / (
            wrist_valid.sum() + 1e-6
        )
        losses["wrist_mae_rad"] = (wrist_error.abs() * wrist_valid).sum() / (
            wrist_valid.sum() + 1e-6
        )

    if control_name in groups and int(groups[control_name]) > 6:
        control_slice = slices[control_name]
        hand_slice = slice(control_slice.start + 6, control_slice.stop)
        hand_joints = physical[..., hand_slice]
        current_hand = _linear_time_gather(hand_joints[:pair_count], current_sample_indices)
        following_hand = hand_joints[pair_count:]

        hand_mask = mask[..., hand_slice]
        current_hand_mask = hand_mask[:pair_count]
        hand_width = int(hand_slice.stop - hand_slice.start)
        left_mask = torch.gather(
            current_hand_mask,
            1,
            left_index[:, :, None].expand(pair_count, horizon, hand_width),
        )
        right_mask = torch.gather(
            current_hand_mask,
            1,
            right_index[:, :, None].expand(pair_count, horizon, hand_width),
        )
        hand_valid = (
            valid_time[:, :, None].float()
            * left_mask
            * right_mask
            * hand_mask[pair_count:]
            * horizon_weight[:, :, None]
        )
        hand_error = current_hand - following_hand
        hand_normalized_huber = F.smooth_l1_loss(
            hand_error / float(hand_joint_tolerance_rad),
            torch.zeros_like(hand_error),
            reduction="none",
        )
        losses["hand_joint_normalized_huber"] = (hand_normalized_huber * hand_valid).sum() / (
            hand_valid.sum() + 1e-6
        )
        losses["hand_joint_mae_rad"] = (hand_error.abs() * hand_valid).sum() / (
            hand_valid.sum() + 1e-6
        )

    return losses


def g1_spatial_rotation_losses(
    normalized_action_estimate: torch.Tensor,
    physical_action_target: torch.Tensor,
    action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    groups: OrderedDict[str, int],
    action_mask: torch.Tensor,
    *,
    quat_group: str = "future_heading_key_rot",
    quat_width: int = 4,
) -> dict[str, torch.Tensor]:
    """Absolute/relative SO(3) losses plus a quaternion gauge stabilizer.

    ``future_heading_key_rot`` is an identity-embedded modality, so its model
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
    )[..., group_slice].reshape(
        *normalized_action_estimate.shape[:-1], width // int(quat_width), int(quat_width)
    )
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
    the seven absolute commanded joints for each hand. This matches the native
    GR00T+SONIC hand action semantics; the runtime does not threshold or expand
    a closure trigger.
    """

    if control_group not in groups:
        return {}
    group_slice = action_group_slices(groups)[control_group]
    # Decode physical joint targets in fp32.  Several wrist channels are almost
    # constant in narrow task distributions (their scale can be ~1e-10); doing
    # the multiply/square under bf16 autocast can turn an otherwise finite
    # diagnostic into inf/NaN on the first batch.
    estimate_fp32 = normalized_action_estimate.float()
    action_offset = action_offset.to(
        device=normalized_action_estimate.device, dtype=torch.float32
    ).view(-1, 1, normalized_action_estimate.shape[-1])
    action_scale = action_scale.to(
        device=normalized_action_estimate.device, dtype=torch.float32
    ).view(-1, 1, normalized_action_estimate.shape[-1])
    predicted = (estimate_fp32 * action_scale + action_offset)[..., group_slice]
    target = physical_action_target.to(
        device=normalized_action_estimate.device, dtype=torch.float32
    )[..., group_slice]
    mask = action_mask[..., group_slice].to(dtype=predicted.dtype)

    # Fail at the source tensor so a normalization or decoder failure cannot be
    # mistaken for a bad scalar loss reduction.
    finite_inputs = {
        "normalized_estimate": estimate_fp32[..., group_slice],
        "offset": action_offset[..., group_slice],
        "scale": action_scale[..., group_slice],
        "predicted_physical": predicted,
        "target_physical": target,
        "mask": mask,
    }
    for name, value in finite_inputs.items():
        invalid = ~torch.isfinite(value)
        if torch.any(invalid):
            indices = torch.nonzero(invalid, as_tuple=False)[:8].detach().cpu().tolist()
            raise FloatingPointError(
                f"Non-finite extra-control {name}: invalid={int(invalid.sum().item())}/"
                f"{value.numel()}, shape={tuple(value.shape)}, indices={indices}"
            )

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
        hand_mse, hand_mae = masked_errors(
            predicted[..., split:], target[..., split:], mask[..., split:]
        )
        terms["hand_joint_mse_rad2"] = hand_mse
        terms["hand_joint_mae_rad"] = hand_mae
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
            # Six wrist and fourteen hand-joint targets are Euclidean flow
            # variables on the same physical timeline.
            output_dim=self.action_groups.get("extra_control_target", 0),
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
                    "future_heading_xy_world_z_key_pos",
                    "future_heading_key_rot",
                    "extra_control_target",
                }
            }
        )

    def reset_parameters(self) -> None:
        nn.init.normal_(self.keypoint_embedding, mean=0.0, std=0.02)
        _reset_module_tree(self)

    def reset_extra_head_parameters(self) -> None:
        """Initialize the 20-D wrist/hand flow decoder after an ABI upgrade."""

        _reset_module_tree(self.extra_head)

    def _infer_keypoint_count(self) -> int:
        counts = []
        if self.action_groups.get("future_heading_xy_world_z_key_pos", 0) > 0:
            counts.append(self.action_groups["future_heading_xy_world_z_key_pos"] // 3)
        if self.action_groups.get("future_heading_key_rot", 0) > 0:
            counts.append(self.action_groups["future_heading_key_rot"] // 4)
        counts = [int(count) for count in counts if count > 0]
        if not counts:
            return 1
        if len(set(counts)) != 1:
            raise ValueError(
                f"Inconsistent G1 keypoint counts inferred from action groups: {counts}"
            )
        return counts[0]

    @property
    def action_dim(self) -> int:
        return sum(self.action_groups.values())

    def forward(
        self,
        x: torch.Tensor,
        cat_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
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
            if name == "future_heading_xy_world_z_key_pos":
                value = self.pos_head(flat_keypoints, cat_ids).reshape(
                    B,
                    T,
                    self.keypoint_count * 3,
                )
            elif name == "future_heading_key_rot":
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
            if name == "future_heading_key_rot":
                expected_width = self.keypoint_count * 3
            elif name == "extra_control_target":
                expected_width = width
            if value.shape[-1] != expected_width:
                raise ValueError(
                    f"Decoded group {name} has width {value.shape[-1]}, expected {expected_width}"
                )
            outputs[name] = value

        return outputs
