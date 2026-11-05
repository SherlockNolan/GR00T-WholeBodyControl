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


def so3_integrate_quat_xyzw(quat: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Right-trivialized group update ``R <- R Exp(omega)``."""

    return normalize_quat_xyzw(_quat_multiply_xyzw(quat, so3_exp_quat_xyzw(omega)))
