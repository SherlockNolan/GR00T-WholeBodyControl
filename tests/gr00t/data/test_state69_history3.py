"""History geometry, fresh-cache identity and temporal observation noise."""

import json
from pathlib import Path
import sys
import types
from types import SimpleNamespace

from gr00t.data.predicted_previous import (
    reexpress_pelvis_history_in_query_anchor,
    validate_cache_state_contract,
)
from gr00t.data.self_forcing_anchor import reanchor_batch
from gr00t.data.state_action.g1_measured_sixpoint import reanchor_sixpoint
from gr00t.data.state_action.g1_state_noise import KEYS, augment_ground_state27
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch


ROOT = Path(__file__).resolve().parents[3]
package = types.ModuleType("gr00t.model")
package.__path__ = [str(ROOT / "gr00t/model")]
sys.modules.setdefault("gr00t.model", package)
from gr00t.model.modules.g1_spatial_receding_v2_head import (  # noqa: E402
    G1SpatialRecedingV2Conditioner,
)


def history():
    rng = np.random.default_rng(70)
    s = rng.normal(0, 0.03, (3, 69)).astype(np.float32)
    s[:, 20:23] += [0.2, -0.1, 0.8]
    s[:, 23:27] = Rotation.from_euler("xyz", [[0.1, 0.2, 0.3]] * 3).as_quat()
    s[:, 27:45] = (s[:, None, 20:23] + rng.normal(0, 0.2, (3, 6, 3))).reshape(3, 18)
    s[:, 45:69] = Rotation.from_rotvec(rng.normal(0, 0.1, (18, 3))).as_quat().reshape(3, 24)
    return s


def test_three_frame_reanchor_preserves_world_pose_and_z():
    s = history()
    roots = np.array([[2, -1, 7], [3, -0.5, -2], [3.2, -0.1, 20]])
    yaws = np.array([0.7, -0.8, 1.2])
    new_root, new_yaw = np.array([3.3, -0.2, -90]), 0.4
    for pos, rot in [
        (s[:, 20:23], s[:, 23:27]),
        (s[:, 27:45].reshape(3, 6, 3), s[:, 45:69].reshape(3, 6, 4)),
    ]:
        if pos.ndim == 2:
            p, q = reexpress_pelvis_history_in_query_anchor(
                pos, rot, roots, yaws, new_root, new_yaw
            )
        else:
            p, q = reanchor_sixpoint(pos, rot, roots, yaws, new_root, new_yaw)
            p, q = p.reshape(3, 6, 3), q.reshape(3, 6, 4)
        for i in range(3):
            old_r = Rotation.from_euler("z", yaws[i])
            new_r = Rotation.from_euler("z", new_yaw)
            origin, destination = roots[i].copy(), new_root.copy()
            origin[2] = destination[2] = 0
            world = old_r.apply(pos[i]) + origin
            np.testing.assert_allclose(new_r.apply(p[i]) + destination, world, atol=3e-7)
            expected_rot = old_r * Rotation.from_quat(rot[i])
            actual_rot = new_r * Rotation.from_quat(q[i])
            assert np.max((expected_rot.inv() * actual_rot).magnitude()) < 3e-7
        np.testing.assert_array_equal(p[..., 2], pos[..., 2])


def test_history3_noise_preserves_each_frame_rigid_geometry_and_joints_shape():
    s = history()
    names = KEYS + ("measured_key_pos", "measured_key_rot")
    bounds = [0, 6, 20, 23, 27, 45, 69]
    state = {name: s[:, a:b].copy() for name, a, b in zip(names, bounds, bounds[1:])}
    noisy = augment_ground_state27(
        state, {"probability": 1}, training=True, rng=np.random.default_rng(21)
    )
    for name in names:
        assert noisy[name].shape == state[name].shape
        assert np.isfinite(noisy[name]).all()
    for i in range(3):
        a = state["measured_key_pos"][i].reshape(6, 3) - state[KEYS[2]][i]
        b = noisy["measured_key_pos"][i].reshape(6, 3) - noisy[KEYS[2]][i]
        np.testing.assert_allclose(a @ a.T, b @ b.T, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(noisy[KEYS[3]], axis=-1), 1, atol=1e-7)


def test_late_self_forcing_reanchors_all_three_frames_without_world_label_change():
    s = history()
    old_root, old_yaw = np.array([1, 2, 10]), -0.3
    new_root, new_yaw = np.array([2, 3, -100]), 0.7
    action = np.tile(s[-1, 27:69], (1, 60, 1))
    action = np.concatenate((action, np.zeros((1, 60, 20))), -1).astype(np.float32)
    b = dict(
        state=torch.tensor(s[None]),
        action=torch.tensor(action),
        g1_spatial_action_target=torch.tensor(action),
        g1_spatial_action_offset=torch.zeros(1, 62),
        g1_spatial_action_scale=torch.ones(1, 62),
        g1_spatial_state_offset=torch.zeros(1, 69),
        g1_spatial_state_scale=torch.ones(1, 69),
        g1_spatial_v2_query_root_xyz=torch.tensor(old_root[None], dtype=torch.float32),
        g1_spatial_v2_query_root_heading_yaw=torch.tensor([old_yaw]),
    )
    expected_p, expected_q = reanchor_sixpoint(
        s[:, 27:45], s[:, 45:69], np.tile(old_root, (3, 1)), np.full(3, old_yaw), new_root, new_yaw
    )
    reanchor_batch(b, [0], [[*new_root, new_yaw]])
    np.testing.assert_allclose(b["state"][0, :, 27:45], expected_p, atol=5e-7)
    np.testing.assert_allclose(b["state"][0, :, 45:69], expected_q, atol=2e-7)
    np.testing.assert_array_equal(b["state"][0, :, :20], s[:, :20])


def test_conditioner_reads_and_backpropagates_all_three_distinct_frames():
    torch.manual_seed(70)
    model = G1SpatialRecedingV2Conditioner(69, 32, 16, max_history_length=3)
    s = torch.tensor(history()[None], requires_grad=True)
    output = model(s)
    assert output.shape == (1, 3, 16)
    output.square().sum().backward()
    assert torch.isfinite(s.grad).all()
    assert (s.grad.abs().sum(-1) > 0).all()


def test_producer_rejects_one_frame_manifest_for_three_frame_model(tmp_path):
    (tmp_path / "meta").mkdir()
    model = SimpleNamespace(
        g1_spatial_state_pelvis_anchor_pose=True,
        g1_spatial_state_measured_sixpoint_pose=True,
        g1_spatial_condition_dim=69,
        g1_spatial_query_anchor_source="reference_pelvis",
        state_history_length=3,
    )
    keys = [
        "wrist_pos",
        "hand_joint_pos",
        "pelvis_heading_xy_world_z_pos",
        "pelvis_heading_rot",
        "measured_key_pos",
        "measured_key_rot",
    ]
    configs = {"state": SimpleNamespace(modality_keys=keys, delta_indices=[-2, -1, 0])}
    manifest = dict(
        effective_state_dim=69,
        state_profile="hands_pelvis_measured_sixpoint_ground69_v1",
        query_anchor_source="reference_pelvis",
        state_pose_anchor_frame="query_ground_xy_yaw_v1",
        state_pose_anchor_z=0.0,
        state_pelvis_quat_order="xyzw",
        state_history=1,
        state_contains_projected_gravity=False,
        state_pose_history_frame="current_query_ground_anchor",
    )
    path = tmp_path / "meta/g1_spatial_receding_v2_manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="state/history"):
        validate_cache_state_contract(model, configs, tmp_path)
    manifest["state_history"] = 3
    path.write_text(json.dumps(manifest))
    validate_cache_state_contract(model, configs, tmp_path)
