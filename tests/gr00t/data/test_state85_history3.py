"""Deduplicated pelvis, measured body joints, and common-anchor history."""

import json
from types import SimpleNamespace

from gr00t.data.predicted_previous import validate_cache_state_contract
from gr00t.data.self_forcing_anchor import measured_bootstrap, reanchor_batch, reanchor_step
from gr00t.data.state_action.g1_measured_sixpoint import (
    BODY_JOINT_NAMES,
    STATE85_GROUPS,
    STATE85_PROFILE,
    reanchor_sixpoint,
)
from gr00t.data.state_action.g1_state_noise import augment_ground_state27
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch


def state():
    rng = np.random.default_rng(85)
    return dict(
        wrist_pos=rng.normal(0, 0.2, (3, 6)).astype("f"),
        hand_joint_pos=rng.normal(0, 0.2, (3, 14)).astype("f"),
        measured_key_pos=rng.normal(0, 0.2, (3, 18)).astype("f"),
        measured_key_rot=Rotation.from_rotvec(rng.normal(0, 0.1, (18, 3)))
        .as_quat()
        .reshape(3, 24)
        .astype("f"),
        body_joint_pos=rng.normal(0, 0.2, (3, 23)).astype("f"),
    )


def test_layout_has_one_pelvis_and_no_duplicate_wrists():
    s = state()
    assert tuple(s) == tuple(STATE85_GROUPS) and sum(STATE85_GROUPS.values()) == 85
    assert len(BODY_JOINT_NAMES) == 23 and not any("wrist" in k for k in BODY_JOINT_NAMES)
    assert "pelvis_heading_rot" not in s and "pelvis_heading_xy_world_z_pos" not in s


def test_50k_core27_migration_preserves_per_frame_features_and_new_joint_gradients():
    from gr00t.model.modules.g1_spatial_receding_v2_head import G1SpatialRecedingV2Conditioner

    torch.manual_seed(85)
    old = G1SpatialRecedingV2Conditioner(27, 32, 16, max_history_length=1)
    new = G1SpatialRecedingV2Conditioner(85, 32, 16, max_history_length=3)
    core = [*range(23), *range(38, 42)]
    weights = old.state_dict()
    value = weights["frame_projector.1.weight"]
    weights["frame_projector.1.weight"] = value.new_zeros((32, 85))
    weights["frame_projector.1.weight"][:, core] = value
    weights["time_embedding"] = weights["time_embedding"].repeat(1, 3, 1)
    new.load_state_dict(weights, strict=True)
    state = torch.randn(2, 3, 85)
    expected = old.frame_projector(state[..., core]) + old.time_embedding
    torch.testing.assert_close(new(state), expected, atol=1e-6, rtol=1e-6)
    unchanged = state.clone()
    unchanged[..., 62:85] += 1000
    torch.testing.assert_close(new(unchanged), expected, atol=1e-6, rtol=1e-6)
    new(state).square().sum().backward()
    grad = new.frame_projector[1].weight.grad
    assert torch.isfinite(grad).all() and grad[:, 62:85].abs().sum() > 0


def test_bootstrap_and_cache_reanchor_use_sixpoint_pelvis_and_keep_body_joints():
    s = state()
    old = {k: v.copy() for k, v in s.items()}
    root = np.array([1.0, 2.0, 99.0])
    yaw = 0.7
    step = SimpleNamespace(
        states=s,
        actions={},
        metadata=dict(
            g1_spatial_v2_query_root_xyz=root, g1_spatial_v2_query_root_heading_yaw=np.asarray(yaw)
        ),
    )
    p, qyaw = measured_bootstrap(step)
    expected = Rotation.from_euler("z", yaw).apply(s["measured_key_pos"][-1, :3]) + [1, 2, 0]
    np.testing.assert_allclose(p, expected, atol=2e-7)
    new = np.array([-1.0, 3.0, -100.0])
    newyaw = -0.8
    reanchor_step(step, new, newyaw)
    expectedp, expectedq = reanchor_sixpoint(
        old["measured_key_pos"],
        old["measured_key_rot"],
        np.tile(root, (3, 1)),
        np.full(3, yaw),
        new,
        newyaw,
    )
    np.testing.assert_allclose(step.states["measured_key_pos"], expectedp, atol=2e-7)
    np.testing.assert_allclose(step.states["measured_key_rot"], expectedq, atol=2e-7)
    np.testing.assert_array_equal(step.states["body_joint_pos"], old["body_joint_pos"])
    assert np.isfinite(qyaw)


def test_late_injection_changes_pose_frame_only_and_preserves_world_action():
    s = state()
    vector = np.concatenate(list(s.values()), -1)
    action = np.concatenate((s["measured_key_pos"][-1], s["measured_key_rot"][-1], np.zeros(20)))
    action = np.tile(action, (1, 60, 1)).astype("f")
    root = np.array([1.0, 2.0, 99.0])
    yaw = 0.7
    new = np.array([-1.0, 3.0, -100.0])
    newyaw = -0.8
    batch = dict(
        state=torch.tensor(vector[None]),
        action=torch.tensor(action),
        g1_spatial_action_target=torch.tensor(action),
        g1_spatial_state_offset=torch.zeros(1, 85),
        g1_spatial_state_scale=torch.ones(1, 85),
        g1_spatial_action_offset=torch.zeros(1, 62),
        g1_spatial_action_scale=torch.ones(1, 62),
        g1_spatial_v2_query_root_xyz=torch.tensor(root[None], dtype=torch.float32),
        g1_spatial_v2_query_root_heading_yaw=torch.tensor([yaw]),
    )
    p, q = reanchor_sixpoint(
        s["measured_key_pos"],
        s["measured_key_rot"],
        np.tile(root, (3, 1)),
        np.full(3, yaw),
        new,
        newyaw,
    )
    reanchor_batch(batch, [0], [[*new, newyaw]])
    actual = batch["state"][0].numpy()
    np.testing.assert_allclose(actual[:, 20:38], p, atol=5e-7)
    np.testing.assert_allclose(actual[:, 38:62], q, atol=2e-7)
    np.testing.assert_array_equal(actual[:, :20], vector[:, :20])
    np.testing.assert_array_equal(actual[:, 62:], vector[:, 62:])
    world = Rotation.from_euler("z", newyaw).apply(batch["g1_spatial_action_target"][0, :, :3]) + [
        new[0],
        new[1],
        0,
    ]
    expected = Rotation.from_euler("z", yaw).apply(action[0, :, :3]) + [root[0], root[1], 0]
    np.testing.assert_allclose(world, expected, atol=5e-7)


def test_noise_retains_rigid_sixpoints_unit_quats_and_bounded_body_angles():
    s = state()
    cfg = dict(probability=1, relative_std=0.1)
    stds = {k: np.full(v, 0.05) for k, v in STATE85_GROUPS.items() if k != "measured_key_rot"}
    noisy = augment_ground_state27(
        s, cfg, training=True, rng=np.random.default_rng(13), normalization_std=stds
    )
    assert tuple(noisy) == tuple(s) and all(np.isfinite(v).all() for v in noisy.values())
    assert np.max(np.abs(noisy["body_joint_pos"] - s["body_joint_pos"])) <= 0.015001
    for i in range(3):
        a = s["measured_key_pos"][i].reshape(6, 3)
        b = noisy["measured_key_pos"][i].reshape(6, 3)
        np.testing.assert_allclose(
            np.linalg.norm(a[:, None] - a[None], axis=-1),
            np.linalg.norm(b[:, None] - b[None], axis=-1),
            atol=2e-7,
        )
    np.testing.assert_allclose(
        np.linalg.norm(noisy["measured_key_rot"].reshape(3, 6, 4), axis=-1), 1, atol=1e-7
    )
    assert augment_ground_state27(s, cfg, training=False) is s
    zero = augment_ground_state27(
        s, {**cfg, "probability": 0}, training=True, normalization_std=stds
    )
    for k in s:
        np.testing.assert_array_equal(zero[k], s[k])


def test_cache_rejects_old69_and_duplicate_pelvis(tmp_path):
    (tmp_path / "meta").mkdir()
    manifest = dict(
        effective_state_dim=85,
        state_profile=STATE85_PROFILE,
        query_anchor_source="reference_pelvis",
        state_pose_anchor_frame="query_ground_xy_yaw_v1",
        state_pose_anchor_z=0.0,
        state_pelvis_quat_order="xyzw",
        state_history=3,
        state_contains_projected_gravity=False,
        state_pose_history_frame="current_query_ground_anchor",
    )
    path = tmp_path / "meta/g1_spatial_receding_v2_manifest.json"
    path.write_text(json.dumps(manifest))
    model = SimpleNamespace(
        g1_spatial_state_pelvis_anchor_pose=True,
        g1_spatial_state_measured_sixpoint_pose=True,
        g1_spatial_state_body_joint_angles=True,
        g1_spatial_condition_dim=85,
        state_history_length=3,
        g1_spatial_query_anchor_source="reference_pelvis",
    )
    config = {
        "state": SimpleNamespace(modality_keys=list(STATE85_GROUPS), delta_indices=[-2, -1, 0])
    }
    validate_cache_state_contract(model, config, tmp_path)
    manifest["effective_state_dim"] = 69
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        validate_cache_state_contract(model, config, tmp_path)
