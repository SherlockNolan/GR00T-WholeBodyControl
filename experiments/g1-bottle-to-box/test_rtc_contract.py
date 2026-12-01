# ruff: noqa: E402
"""Canonical target and anchor checks shared by all native backbone environments."""

import sys
from pathlib import Path

import numpy as np
import torch

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
from g1_reference_spatial.geometry import pack_camera_action, unpack_camera_action
from g1_reference_spatial.rtc_shared.g1_rtc_blended_target import build_rtc_blended_supervision
from g1_reference_spatial.rtc_shared.g1_spatial_ref_head import (
    so3_integrate_quat_xyzw,
    so3_trajectory_log_xyzw,
)


def action(b=2):
    a = torch.randn(b, 45, 62) * 0.01
    a[..., 18:42] = torch.tensor([0.0, 0.0, 0.0, 1.0] * 6)
    return a


def test_gt_exact_and_AR_only_transition_with_detached_target_and_continuous_rotation():
    gt = action()
    prev = gt[:, :30].clone()
    prev[..., :18] += 0.03
    q = prev[..., 18:42].reshape(2, 30, 6, 4)
    prev[..., 18:42] = so3_integrate_quat_xyzw(q, torch.ones(2, 30, 6, 3) * 0.08).flatten(-2)
    _, target = build_rtc_blended_supervision(
        gt,
        gt,
        dict(previous=prev, valid=torch.ones(2, 30), transition_rows=torch.tensor([False, True])),
        torch.zeros(2, 62),
        torch.ones(2, 62),
    )
    torch.testing.assert_close(target[0, :15], prev[0, :15], atol=0, rtol=0)
    torch.testing.assert_close(target[0, 15:], gt[0, 15:], atol=0, rtol=0)
    torch.testing.assert_close(target[:, 30:], gt[:, 30:], atol=0, rtol=0)
    assert not target.requires_grad and not torch.equal(target[1, 15:29], gt[1, 15:29])
    for start in [0, 15, 29]:
        assert torch.isfinite(target[:, start:]).all()


def test_coordinate_transport_roundtrip_preserves_world_poses():
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(37)
    p = rng.normal(size=(45, 6, 3))
    q = Rotation.random(270, random_state=rng).as_quat().reshape(45, 6, 4)
    u = rng.normal(size=(45, 20))
    anchor = np.array([1.0, -0.4, 1.3])
    aq = Rotation.from_euler("z", 0.7).as_quat()
    local = pack_camera_action(p, q, u, anchor, aq)
    pp, qq, uu = unpack_camera_action(local, anchor, aq)
    np.testing.assert_allclose(pp, p, atol=1e-6)
    np.testing.assert_allclose(abs((qq * q).sum(-1)), 1, atol=1e-6)
    np.testing.assert_allclose(uu, u, atol=1e-6)


def test_pi_crossing_uses_continuous_flow_chart_and_antipodal_equivalence():
    angle = torch.linspace(2.9, 3.4, 45)
    v = torch.zeros(1, 45, 6, 3)
    v[..., 2] = angle[None, :, None]
    q0 = torch.zeros(1, 1, 6, 4)
    q0[..., 3] = 1
    q = so3_integrate_quat_xyzw(q0, v)
    mask = torch.ones(1, 45, dtype=torch.bool)
    mask[:, :15] = False
    log = so3_trajectory_log_xyzw(q0, q, mask)
    assert log[:, 15:].diff(dim=1).norm(dim=-1).max() < 0.1
    flips = q.clone()
    flips[:, ::2] *= -1
    torch.testing.assert_close(log, so3_trajectory_log_xyzw(q0, flips, mask), atol=1e-5, rtol=0)
