"""Ground-XY semantics, offline/live parity and world-space RTC transport."""

import numpy as np
from scipy.spatial.transform import Rotation

from g1_reference_spatial.geometry import (
    camera_heading_anchor,
    observe_history,
    pack_camera_action,
    unpack_camera_action,
)
from g1_reference_spatial.policy import SpatialCameraHistory


def episode():
    t = np.arange(30) * 0.02
    p = np.zeros((30, 6, 3))
    p[..., 2] = np.linspace(0.1, 1.5, 6)
    p[..., 0] = t[:, None]
    q = np.broadcast_to([0.0, 0.0, 0.0, 1.0], (30, 6, 4)).copy()
    u = np.zeros((30, 20))
    cp = np.stack([t + 0.5, t - 0.3, t * 0 + 1.4], -1)
    cq = np.broadcast_to(Rotation.from_euler("zy", [0.8, 1.1]).as_quat(), (30, 4)).copy()
    return dict(
        measured_times=t,
        measured_positions=p,
        measured_quaternions=q,
        measured_controls=u,
        camera_times=t,
        camera_positions=cp,
        camera_quaternions=cq,
    )


def test_height_does_not_affect_anchor_and_input_not_mutated():
    p = np.array([1.0, 2.0, 1.4])
    q = Rotation.from_euler("zy", [0.8, 1.1]).as_quat()
    a, r = camera_heading_anchor(p, q)
    np.testing.assert_array_equal(a, [1, 2, 0])
    np.testing.assert_array_equal(p, [1, 2, 1.4])
    b, s = camera_heading_anchor([1, 2, 9], q)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(r, s)
    forward = Rotation.from_quat(q).as_matrix()[:2, 2]
    np.testing.assert_allclose(
        Rotation.from_quat(r).as_matrix()[:2, 0], forward / np.linalg.norm(forward)
    )


def test_offline_live_history_and_world_roundtrip():
    e = episode()
    live = SpatialCameraHistory()
    for i, t in enumerate(e["measured_times"]):
        live.append(
            t,
            e["measured_positions"][i],
            e["measured_quaternions"][i],
            e["measured_controls"][i],
            e["camera_positions"][i],
            e["camera_quaternions"][i],
        )
    a = observe_history(e, e["measured_times"][-1])
    b = live.observation(e["measured_times"][-1])
    for key in ["state", "state_valid", "anchor_position", "anchor_quaternion"]:
        np.testing.assert_allclose(a[key], b[key])
    assert a["anchor_position"][2] == 0
    # Local Z remains world Z for all six points; never subtract camera height.
    np.testing.assert_allclose(
        a["state"][-1, 20:38].reshape(6, 3)[:, 2], e["measured_positions"][-1, :, 2]
    )
    oldp, oldq = camera_heading_anchor(e["camera_positions"][0], e["camera_quaternions"][0])
    action = pack_camera_action(
        e["measured_positions"], e["measured_quaternions"], e["measured_controls"], oldp, oldq
    )
    p, q, u = unpack_camera_action(action, oldp, oldq)
    repacked = pack_camera_action(p, q, u, a["anchor_position"], a["anchor_quaternion"])
    pp, qq, _ = unpack_camera_action(repacked, a["anchor_position"], a["anchor_quaternion"])
    np.testing.assert_allclose(pp, e["measured_positions"], atol=1e-6)
    np.testing.assert_allclose(np.abs((qq * e["measured_quaternions"]).sum(-1)), 1, atol=1e-6)
