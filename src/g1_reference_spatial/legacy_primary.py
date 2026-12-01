"""Frozen legacy Spatial primary kernels; transition target selection lives outside.

Copied verbatim from the completed October30/31 previous40 Spatial version.
Keep vector-squared position means and temporal relative SO3 geodesic terms.
"""

from collections import OrderedDict

import torch

from .so3 import _quat_conjugate_xyzw, _quat_multiply_xyzw, normalize_quat_xyzw


def action_group_slices(groups: OrderedDict[str, int]) -> OrderedDict[str, slice]:
    slices: OrderedDict[str, slice] = OrderedDict()
    start = 0
    for name, width in groups.items():
        end = start + int(width)
        slices[name] = slice(start, end)
        start = end
    return slices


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


GROUPS = OrderedDict(
    future_heading_xy_world_z_key_pos=18, future_heading_key_rot=24, extra_control_target=20
)


def legacy_primary_losses(
    physical, target, rotation_velocity, target_velocity, action_mask, sample_weight=None
):
    """Same historical loss, with the existing zero-filler DDP correction.

    Native paired sampler weights are either zero or a common rank-padding
    correction. Masks exclude zero fillers; the mean sample weight retains
    the effective132-pair denominator. This adds no neural forward.
    """
    physical, target = physical.float(), target.float()
    if sample_weight is None:
        sample_weight = physical.new_ones(len(physical))
    active = (sample_weight > 0).float()
    mask = action_mask.float() * active[:, None, None]
    offset = physical.new_zeros(len(physical), 62)
    scale = physical.new_ones(len(physical), 62)
    position = g1_spatial_keypoint_position_losses(physical, target, offset, scale, GROUPS, mask)
    rotation = g1_spatial_rotation_losses(physical, target, offset, scale, GROUPS, mask)
    control = g1_spatial_extra_control_losses(physical, target, offset, scale, GROUPS, mask)
    rotation_mask = mask[..., 18:42].reshape(*mask.shape[:2], 6, 4).mean(-1)
    error = (rotation_velocity.float() - target_velocity.float()).square().sum(-1)
    flow = (error * rotation_mask).sum() / (rotation_mask.sum() * 3.0 + 1e-6)
    correction = sample_weight.float().mean()
    terms = dict(
        position=position["keypoint_position_mse"],
        relative_position=position["keypoint_pair_mse"],
        rotation_flow=flow,
        rotation_endpoint=rotation["absolute_geodesic_rad2"],
        rotation_relative=rotation["relative_geodesic_rad2"],
        wrist=control["wrist_mse_rad2"],
        finger=control["hand_joint_mse_rad2"],
    )
    terms = {key: value * correction for key, value in terms.items()}
    primary = (
        8.5 * (terms["position"] + 0.25 * terms["relative_position"])
        + terms["rotation_flow"]
        + 0.1 * (terms["rotation_endpoint"] + 0.05 * terms["rotation_relative"])
        + 4 * terms["wrist"]
        + terms["finger"]
    )
    return primary, terms
