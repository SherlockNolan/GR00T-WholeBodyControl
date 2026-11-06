"""One prior and one temporal objective for Spatial H60.

All tensors share the immutable current-query ground anchor. Previous is detached;
the committed prefix is never optimized. Position and orientation interpolation
use Euclidean space and SO(3), respectively. No extra decoder invocation is used.
"""

import torch
import torch.nn.functional as F

from gr00t.model.modules.g1_spatial_ref_head import (
    normalize_quat_xyzw,
    so3_integrate_quat_xyzw,
    so3_log_quat_xyzw,
    so3_relative_log_xyzw,
)


def prior_weights(prepared, horizon=60, *, source=False):
    """Committed20, then a cosine fade to the teacher/noise by tick39.

    Source-prior strength is capped at .5 on editable ticks: it biases the
    starting distribution without presenting an erroneous plan as already clean.
    Bootstrap, holes and expired tail are never filled from invalid previous.
    """
    previous = prepared["previous"]
    valid = prepared["valid"].detach() > 0.5
    if previous.shape[1:] != (40, 62) or valid.shape != previous.shape[:2]:
        raise ValueError("Temporal prior requires aligned previous40 x62")
    ready = valid[:, :20].all(1)
    phase = torch.linspace(0, torch.pi, 20, device=previous.device, dtype=torch.float32)
    fade = 0.5 * (1 + phase.cos())
    if source:
        fade = 0.5 * fade
    weights = previous.new_zeros(previous.shape[0], horizon)
    weights[:, :20] = 1
    weights[:, 20:40] = fade.to(previous)
    weights[:, :40] *= (valid & ready[:, None]).to(previous)
    return weights


def blend_prior(base, prepared, *, source=False):
    """Shared train/inference input prior; never a supervision target."""
    weights = prior_weights(prepared, base.shape[1], source=source).to(base)
    previous = prepared["previous"].detach().to(base)
    # Identity quaternions for padding/invalid transport, never normalize zero.
    padded = torch.zeros_like(base)
    padded[..., 18:42] = base.new_tensor([0, 0, 0, 1] * 6)
    padded[:, :40] = previous
    q0 = normalize_quat_xyzw(base[..., 18:42].float().reshape(*base.shape[:2], 6, 4))
    q1_raw = padded[..., 18:42].float().reshape(*base.shape[:2], 6, 4)
    q1 = torch.where((weights > 0)[..., None, None], q1_raw, q0)
    q1 = normalize_quat_xyzw(q1)
    result = torch.lerp(base, padded, weights[..., None])
    rotations = so3_integrate_quat_xyzw(
        q0, weights[..., None, None].float() * so3_relative_log_xyzw(q0, q1)
    )
    result[..., 18:42] = rotations.reshape(*base.shape[:2], 24).to(base)
    return result


def _spatial_increment(q):
    """Log(q[t+1] * inverse(q[t])) in the shared spatial frame (xyzw)."""
    a, b = q[:, 1:], q[:, :-1]
    av, bv = a[..., :3], -b[..., :3]
    aw, bw = a[..., 3:], b[..., 3:]
    product = torch.cat(
        (
            aw * bv + bw * av + torch.cross(av, bv, dim=-1),
            aw * bw - (av * bv).sum(-1, keepdim=True),
        ),
        -1,
    )
    return so3_log_quat_xyzw(product)


def unified_temporal_loss(
    estimate, target, action_mask, prefix_mask, offset, scale, *, dt=0.02, orders=(0, 1, 2)
):
    """Robust Sobolev error against the detached, clean demonstration only.

    Orders0/1/2 share valid stencils, group averaging and coefficient.
    Select orders=(1,2) to remove duplicated absolute-pose supervision. Keep
    the original12-term denominator so retained derivative weights do not grow.
    Derivatives target demonstrated motion, not zero velocity/acceleration.
    Stencils crossing19->20 naturally cover the seam. Fixed-only stencils are
    excluded. Quaternion increments live in the common anchor's spatial frame.
    Tolerances have physical units: (value, value/s, value/s²).
    The caller clamps estimate's committed prefix to the actual RTC input.
    Those immutable rows participate only in boundary stencils. Augmented or
    cached previous remains an input/boundary, never the editable target.
    """
    orders = tuple(orders)
    if orders not in ((0, 1, 2), (1, 2)):
        raise ValueError("Temporal orders must be (0,1,2) or derivative-only (1,2)")
    if estimate.shape != target.shape or estimate.shape[-2:] != (60, 62):
        raise ValueError("Temporal objective requires matching H60 x62")
    if dt <= 0 or action_mask.shape != estimate.shape:
        raise ValueError("Invalid temporal dt/mask")
    offset = offset.detach().reshape(-1, 1, 62).float()
    scale = scale.detach().reshape(-1, 1, 62).float()
    pred = estimate.float() * scale + offset
    ref = target.detach().float() * scale + offset
    # RTC rows must remain visible to difference stencils even though primary
    # imitation masks them. The caller supplies the original valid-action mask.
    editable = ~prefix_mask.bool()
    diagnostics, terms = {}, []
    definitions = (
        ("position", slice(0, 18), (0.01, 0.10, 1.0)),
        ("rotation", slice(18, 42), (0.035, 0.35, 3.5)),
        ("wrist", slice(42, 48), (0.03, 0.30, 3.0)),
        ("finger", slice(48, 62), (0.10, 1.0, 10.0)),
    )
    for name, group, tolerances in definitions:
        p, r = pred[..., group], ref[..., group]
        valid = (action_mask[..., group] > 0.5).all(-1)
        eligible = editable
        rotation = name == "rotation"
        if rotation:
            p = normalize_quat_xyzw(p.reshape(*p.shape[:2], 6, 4))
            r = normalize_quat_xyzw(r.reshape(*r.shape[:2], 6, 4))
        for order, tolerance in enumerate(tolerances):
            if order == 0:
                if 0 not in orders:
                    continue
                error = so3_relative_log_xyzw(r, p) if rotation else p - r
            else:
                if rotation and order == 1:
                    p, r = _spatial_increment(p) / dt, _spatial_increment(r) / dt
                else:
                    p, r = p.diff(dim=1) / dt, r.diff(dim=1) / dt
                valid = valid[:, 1:] & valid[:, :-1]
                eligible = eligible[:, 1:] | eligible[:, :-1]
                error = p - r
            mask = valid & eligible
            per_tick = (
                F.smooth_l1_loss(error / tolerance, torch.zeros_like(error), reduction="none")
                .flatten(2)
                .mean(-1)
            )
            count = mask.sum()
            value = (per_tick * mask).sum() / count.clamp_min(1)
            terms.append(value)
            diagnostics[f"diagnostic/temporal/{name}_order{order}"] = value.detach()
    return torch.stack(terms).sum() / (len(definitions) * 3), diagnostics


def budget_temporal_loss(primary, temporal, weight, max_total_fraction=0.20):
    """Cap the *optimized* temporal term at a fraction of the final total.

    S/(P+S)<=f iff S<=f/(1-f)*P. Detach the adaptive coefficient so the
    temporal gradient survives clipping; differentiating through the ratio
    would cancel that gradient and silently turn S into a multiple of P.
    Per-rank caps also bound a positive weighted DDP/global-batch reduction.
    """
    if not 0 <= max_total_fraction < 1 or weight < 0:
        raise ValueError("Invalid temporal total-loss fraction or weight")
    raw = float(weight) * temporal
    # A tiny roundoff margin keeps the reported FP32 ratio below the bound too.
    budget = (
        (max_total_fraction / (1 - max_total_fraction)) * (1 - 1e-6) * primary.detach().clamp_min(0)
    )
    factor = (budget / raw.detach().clamp_min(1e-12)).clamp(max=1)
    return raw * factor, factor


def adjacent_rotation_smoothness(quat, valid, *, sample_weight=None):
    """Historical Spatial (1-|<q[t],q[t+1]>|)^2, with native pair masks.

    This is a direct prediction regularizer, not another GT derivative error.
    The small-angle penalty is quartic, so ordinary motion is penalized much
    less than a large single-tick flip. Quaternion signs do not change it.
    A fixed batch/window denominator preserves zero-loss DDP filler semantics.
    """
    if quat.ndim != 4 or quat.shape[-1] != 4 or valid.shape != quat.shape[:2]:
        raise ValueError("Rotation smoothness requires [B,T,K,4] and [B,T] validity")
    q = normalize_quat_xyzw(quat.float())
    if q.shape[1] < 2:
        return q.sum() * 0
    if sample_weight is None:
        sample_weight = q.new_ones(len(q))
    if sample_weight.shape != (len(q),):
        raise ValueError("Rotation smoothness requires one sample weight per observation")
    dot = (q[:, 1:] * q[:, :-1]).sum(-1).abs().clamp(max=1)
    error = (1 - dot).square().mean(-1)
    pairs = valid[:, 1:].bool() & valid[:, :-1].bool()
    return (error * pairs * sample_weight[:, None]).sum() / (len(q) * (q.shape[1] - 1))
