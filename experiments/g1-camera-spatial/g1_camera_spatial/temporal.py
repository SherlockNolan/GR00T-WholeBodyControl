# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact spatial increments and detached shared loss budget."""

import torch

from .so3 import normalize_quat_xyzw, so3_log_quat_xyzw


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
