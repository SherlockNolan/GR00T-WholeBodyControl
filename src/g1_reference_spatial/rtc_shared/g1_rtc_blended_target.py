"""RTC15 suffix target, after causal previous30 transport into the query anchor.

No cached/model prediction is manufactured here. Training keeps the original
demonstrated previous; inference clamps the real predicted prefix without GT.
All supervision is detached, physical-unit FP32, and source tensors stay immutable.
"""

import torch

from .g1_spatial_ref_head import (
    normalize_quat_xyzw,
    so3_integrate_quat_xyzw,
    so3_trajectory_log_xyzw,
)


def previous_weights(valid):
    """Known prefix15, quintic previous→GT over15:30, GT-only30:45."""
    if valid.ndim != 2 or valid.shape[1] != 30 or not torch.isfinite(valid).all():
        raise ValueError("RTC target requires finite [B,30] previous validity")
    contiguous = torch.cumprod((valid > 0.5).long(), dim=1).bool()
    count = contiguous.sum(1)
    tick = torch.arange(45, device=valid.device).float()[None]
    # Short real tails transition earlier; a hole cannot revive later entries.
    end = (count - 1).clamp_min(15).float()[:, None]
    u = ((tick - 15) / (end - 15).clamp_min(1)).clamp(0, 1)
    gt_weight = u.pow(3) * (10 - 15 * u + 6 * u.square())
    weight = 1 - gt_weight
    valid_horizon = torch.nn.functional.pad(contiguous, (0, 15))
    return weight * valid_horizon


@torch.no_grad()
def build_rtc_blended_supervision(actions, physical_gt, prepared, offset, scale):
    """Return matched flow endpoint and physical GT target for every loss.

    XY/height/joints interpolate linearly with a quintic time weight. Rotations
    follow the shortest SO(3) geodesic with that same weight, including q/-q.
    The caller must transport previous to the SAME query anchor before calling.
    """
    if actions.ndim != 3 or actions.shape[1:] != (45, 62):
        raise ValueError("RTC actions must be [B,45,62]")
    if physical_gt.shape != actions.shape or prepared is None:
        raise ValueError("RTC requires matching physical GT and explicit previous")
    prev = prepared["previous"].detach().float()
    valid = prepared["valid"].detach().float()
    if prev.shape != (len(actions), 30, 62):
        raise ValueError("RTC previous must be [B,30,62]")
    off = offset.detach().float().reshape(len(actions), 1, 62)
    scl = scale.detach().float().reshape(len(actions), 1, 62)
    if not all(torch.isfinite(x).all() for x in (actions, physical_gt, prev, off, scl)):
        raise ValueError("Non-finite RTC target/normalization")
    if (scl <= 0).any():
        raise ValueError("RTC normalization scales must be positive")
    w = previous_weights(valid)[..., None]
    rows = prepared.get("transition_rows")
    if rows is not None:
        if rows.shape != (len(actions),):
            raise ValueError("Transition source must have one flag per query")
        w = w * rows.detach().to(device=w.device, dtype=w.dtype)[:, None, None]
    # The known prefix is the same fixed boundary in both GT/model branches.
    # GT rows have no suffix transition, but cannot replace an executed prefix
    # with unrelated labels when derivative stencils cross13/14→15.
    prefix_valid = torch.cumprod((valid[:, :15] > 0.5).long(), dim=1).bool()
    w[:, :15] = prefix_valid[..., None].to(w)
    gt = physical_gt.detach().float()
    prior = gt.clone()
    prior[:, :30] = prev * scl + off
    # Invalid bootstrap rows may carry zero quaternions. Do not feed them to SO3.
    prior = torch.where(w > 0, prior, gt)
    target = prior * w + gt * (1 - w)
    shape = (len(actions), 45, 6, 4)
    qp = normalize_quat_xyzw(prior[..., 18:42].reshape(shape))
    qg = normalize_quat_xyzw(gt[..., 18:42].reshape(shape))
    q = so3_integrate_quat_xyzw(
        qp, (1 - w)[..., None] * so3_trajectory_log_xyzw(qp, qg, (w[..., 0] > 0) & (w[..., 0] < 1))
    )
    target[..., 18:42] = q.flatten(-2)
    # Preserve original GT exactly wherever previous has no contribution.
    target = torch.where(w > 0, target, gt)
    normalized = (target - off) / scl
    normalized[..., 18:42] = target[..., 18:42]
    normalized = torch.where(w > 0, normalized, actions.detach().float())
    return normalized.to(actions.dtype), target
