"""One detached blend reference for pose and physical-time derivatives.

RTC rows are fixed context, not directly supervised outputs. Backward stencils
ending at generated tick15 include real RTC ticks13/14. There is no cross-query
prediction target, special seam weight or extra model invocation.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .so3 import (
    _quat_conjugate_xyzw,
    _quat_multiply_xyzw,
    normalize_quat_xyzw,
    so3_relative_log_xyzw,
)

LOSS_RECIPE = "rtc15-single-blend-pose-derivatives-v1"


def configure_supervision(config):
    """Apply loss-only migration to fresh and same-architecture resumed heads."""
    profile = json.loads((Path(__file__).resolve().with_name("rtc_native_config.json")).read_text())
    before = getattr(config, "g1_camera_loss_recipe", None)
    for key, value in profile.items():
        if key.startswith(("g1_spatial_temporal_", "g1_shared_action_head_")) or key in {
            "g1_camera_loss_recipe",
            "g1_spatial_unified_temporal_max_total_fraction",
            "g1_spatial_rotation_relative_loss_weight",
            "g1_spatial_physics_loss_weight",
            "g1_spatial_quat_smooth_loss_weight",
            "g1_spatial_quat_unit_loss_weight",
        }:
            setattr(config, key, value)
    # Old GR00T dataclass configs may serialize these legacy fields. Disable
    # them explicitly as well as removing their calls from the common forward.
    for name in dir(config):
        if name.startswith("g1_spatial_consistency_") and name.endswith("_loss_weight"):
            setattr(config, name, 0.0)
    config.g1_spatial_cross_query_consistency = False
    return dict(previous_recipe=before, recipe=LOSS_RECIPE, architecture_changed=False)


def _mean(value, valid):
    mask = valid.to(value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1)


def _huber_magnitude(error, scale):
    if scale <= 0:
        raise ValueError("Physical derivative tolerance must be positive")
    value = torch.linalg.vector_norm(error, dim=-1) / float(scale)
    return F.smooth_l1_loss(value, torch.zeros_like(value), reduction="none")


def _rotation_increment(q):
    # Spatial increments share the same immutable query frame at every tick.
    return normalize_quat_xyzw(_quat_multiply_xyzw(q[:, 1:], _quat_conjugate_xyzw(q[:, :-1])))


def reference_derivative_losses(
    physical, reference, action_mask, rtc_mask, *, config, dt=0.02, prefix_steps=15
):
    """Return pose derivative tracking and one optional acceleration regularizer.

    Velocity uses two points and acceleration three, with the scored tick at
    the RIGHT end. Prefix context is valid only where the actual RTC clamp is
    valid. This retains13/14→15 and14/15→16 stencils without scoring the prefix.
    Quaternion derivatives compare SO(3) increments, not quaternion subtraction.
    """
    if physical.shape != reference.shape or physical.shape[1:] != (45, 62):
        raise ValueError("Derivative supervision requires matched [B,45,62] trajectories")
    if action_mask.shape != physical.shape or rtc_mask.shape != physical.shape[:2]:
        raise ValueError("Derivative supervision mask mismatch")
    if abs(float(dt) - 0.02) > 1e-9 or prefix_steps != 15:
        raise ValueError("Require the RTC15/20ms action contract")
    target = reference.detach().float()
    estimate = physical.float()
    if not torch.isfinite(estimate).all() or not torch.isfinite(target).all():
        raise FloatingPointError("Non-finite blend trajectory or model endpoint")
    score = action_mask.bool().all(-1)
    score = score & (torch.arange(45, device=score.device)[None] >= prefix_steps)
    # A fixed prefix is an input boundary condition. Its values and targets
    # cannot receive gradients through derivative or self-smoothing losses.
    context = rtc_mask.bool() & (torch.arange(45, device=score.device)[None] < prefix_steps)
    estimate = torch.where(context[..., None], estimate.detach(), estimate)
    target = torch.where(context[..., None], estimate.detach(), target)
    valid = score | context
    velocity_mask = valid[:, :-1] & valid[:, 1:] & score[:, 1:]
    acceleration_mask = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:] & score[:, 2:]
    p = estimate[..., :18].reshape(-1, 45, 6, 3)
    r = target[..., :18].reshape(-1, 45, 6, 3)
    v, vr = p.diff(dim=1) / dt, r.diff(dim=1) / dt
    a, ar = v.diff(dim=1) / dt, vr.diff(dim=1) / dt
    vm = velocity_mask[..., None].expand(*velocity_mask.shape, 6)
    am = acceleration_mask[..., None].expand(*acceleration_mask.shape, 6)
    q = normalize_quat_xyzw(estimate[..., 18:42].reshape(-1, 45, 6, 4))
    qr = normalize_quat_xyzw(target[..., 18:42].reshape(-1, 45, 6, 4))
    dq, dqr = _rotation_increment(q), _rotation_increment(qr)
    ddq, ddqr = _rotation_increment(dq), _rotation_increment(dqr)
    angular_velocity_error = so3_relative_log_xyzw(dqr, dq) / dt
    angular_acceleration_error = so3_relative_log_xyzw(ddqr, ddq) / dt**2
    terms = {
        "position_velocity": _mean(
            _huber_magnitude(v - vr, config.g1_spatial_temporal_position_velocity_tolerance_m_s), vm
        ),
        "position_acceleration": _mean(
            _huber_magnitude(
                a - ar, config.g1_spatial_temporal_position_acceleration_tolerance_m_s2
            ),
            am,
        ),
        "rotation_velocity": _mean(
            _huber_magnitude(
                angular_velocity_error, config.g1_spatial_temporal_rotation_velocity_tolerance_rad_s
            ),
            vm,
        ),
        "rotation_acceleration": _mean(
            _huber_magnitude(
                angular_acceleration_error,
                config.g1_spatial_temporal_rotation_acceleration_tolerance_rad_s2,
            ),
            am,
        ),
    }
    # Preserve the historical small self-acceleration regularizer on XYZ and
    # wrists; contact-sensitive finger joints are never smoothed to zero.
    controls = torch.cat((estimate[..., :18], estimate[..., 42:48]), dim=-1)
    self_acceleration = controls.diff(dim=1).diff(dim=1) / dt**2
    self_mask = acceleration_mask[..., None].expand_as(self_acceleration)
    terms["self_acceleration"] = _mean(self_acceleration.square(), self_mask)
    metrics = {
        "velocity_scored_ticks": velocity_mask.float().sum(1).mean(),
        "acceleration_scored_ticks": acceleration_mask.float().sum(1).mean(),
        "seam_velocity_valid": velocity_mask[:, 14].float().mean(),
        "seam_acceleration_valid": acceleration_mask[:, 13].float().mean(),
        "second_generated_acceleration_valid": acceleration_mask[:, 14].float().mean(),
    }
    return terms, metrics


def temporal_supervision_loss(primary, physical, reference, action_mask, rtc_mask, config, step):
    terms, metrics = reference_derivative_losses(
        physical,
        reference,
        action_mask,
        rtc_mask,
        config=config,
        dt=config.g1_spatial_reference_step_s,
    )
    weights = {
        name: float(getattr(config, f"g1_spatial_temporal_{name}_loss_weight")) for name in terms
    }
    if any(value < 0 for value in weights.values()):
        raise ValueError("Temporal loss weights must be nonnegative")
    weighted = {name: term * weights[name] for name, term in terms.items()}
    raw = sum(weighted.values())
    warmup = int(config.g1_spatial_temporal_warmup_steps)
    ramp = int(config.g1_spatial_temporal_ramp_steps)
    if warmup < 0 or ramp < 0:
        raise ValueError("Temporal warmup/ramp must be nonnegative")
    u = min(max((int(step) - warmup) / max(ramp, 1), 0.0), 1.0)
    schedule = (u * u * (3 - 2 * u)) if ramp else float(step >= warmup)
    scheduled = schedule * raw
    fraction = float(config.g1_spatial_unified_temporal_max_total_fraction)
    if not 0 <= fraction < 1:
        raise ValueError("Temporal total-loss cap must lie in [0,1)")
    budget = fraction / (1 - fraction) * (1 - 1e-6) * primary.detach().clamp_min(0)
    factor = (budget / scheduled.detach().clamp_min(1e-12)).clamp(max=1)
    effective = schedule * factor
    loss = effective * raw
    logs = {f"loss/temporal/{name}_raw": value.detach() for name, value in terms.items()}
    logs.update(
        {
            f"loss/temporal/{name}_weighted": (effective * value).detach()
            for name, value in weighted.items()
        }
    )
    logs.update({f"metric/temporal/{name}": value.detach() for name, value in metrics.items()})
    logs.update(
        {
            "loss/temporal/raw_weighted": raw.detach(),
            "loss/temporal/weighted": loss.detach(),
            "metric/temporal/schedule_scale": primary.new_tensor(schedule),
            "metric/temporal/budget_scale": factor.detach(),
            "metric/temporal/fraction": loss.detach()
            / (primary.detach() + loss.detach()).clamp_min(1e-12),
            "metric/temporal/max_total_fraction": primary.new_tensor(fraction),
        }
    )
    return loss, logs
