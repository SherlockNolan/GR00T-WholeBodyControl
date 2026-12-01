# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact SO(3) math from the active GR00T Spatial head."""

import torch


def normalize_quat_xyzw(quat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Project raw quaternion logits to the unit 3-sphere in xyzw order."""

    if quat.shape[-1] != 4:
        raise ValueError(f"Expected quaternion last dim 4, got {quat.shape[-1]}")
    norm = quat.norm(dim=-1, keepdim=True)
    normalized = quat / norm.clamp_min(eps)
    identity = torch.zeros_like(quat)
    identity[..., 3] = 1.0
    return torch.where(norm > eps, normalized, identity)


def _quat_conjugate_xyzw(quat: torch.Tensor) -> torch.Tensor:
    return torch.cat((-quat[..., :3], quat[..., 3:4]), dim=-1)


def _quat_multiply_xyzw(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    av, aw = a[..., :3], a[..., 3:4]
    bv, bw = b[..., :3], b[..., 3:4]
    vector = aw * bv + bw * av + torch.cross(av, bv, dim=-1)
    scalar = aw * bw - (av * bv).sum(dim=-1, keepdim=True)
    return torch.cat((vector, scalar), dim=-1)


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
