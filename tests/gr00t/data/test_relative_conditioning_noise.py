"""Input corruption has bounded normalized strength across data scales."""

import importlib.util
from pathlib import Path

from gr00t.data.state_action.g1_state_noise import augment_ground_state27
from gr00t.model.modules.g1_spatial_receding_v2_head import (
    add_calibrated_receding_v2_previous_noise,
)
import numpy as np
import pytest
from scipy.spatial.transform import Rotation  # noqa: F401
import torch


ROOT = Path(__file__).resolve().parents[3]
EU = list(range(18)) + list(range(42, 62))


def previous(scale_value, dtype=torch.float32, relative=0.1):
    p = torch.zeros(3, 40, 62, dtype=dtype)
    p[..., 21:42:4] = 1
    scale = torch.full((3, 62), scale_value, dtype=dtype)
    scale[:, 18:42] = 1
    valid = torch.ones(3, 40, dtype=dtype)
    valid[:, 35:] = 0
    torch.manual_seed(73)
    result = add_calibrated_receding_v2_previous_noise(
        p,
        valid,
        scale,
        torch.tensor([1, 0, 1]),
        position_std_m=0.03,
        position_clip_m=0.09,
        rotation_std_rad=0.075,
        rotation_clip_rad=0.225,
        wrist_std_rad=0.03,
        wrist_clip_rad=0.09,
        hand_joint_std_rad=0.045,
        hand_joint_clip_rad=0.15,
        relative_std=relative,
        minimum_action_scale=0,
    )
    return p, result


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_previous_relative_strength_crosses_old_threshold_without_discontinuity(dtype):
    base, a = previous(1e-6, dtype)
    _, b = previous(1e-4, dtype)
    assert torch.equal(a, b)  # Scales cancel, including either side of1e-5.
    assert torch.isfinite(a).all() and a[..., EU].abs().max() < 0.55
    assert torch.equal(a[1], base[1]) and torch.equal(a[:, 35:], base[:, 35:])
    assert a[[0, 2], :35][:, :, EU].float().square().mean().sqrt() > 0.06


def test_zero_scale_skips_noise_and_large_scale_retains_physical_ceiling():
    p, a = previous(0.0)
    assert torch.equal(p[..., EU], a[..., EU])
    _, relative = previous(10.0)
    _, physical = previous(10.0, relative=0.0)
    torch.testing.assert_close(relative, physical, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("relative", [-1.0, float("nan"), float("inf")])
def test_previous_rejects_invalid_relative_std(relative):
    with pytest.raises(ValueError, match="relative noise"):
        previous(0.1, relative=relative)


def state_and_scales(small):
    state = dict(
        wrist_pos=np.zeros((1, 6), np.float32),
        hand_joint_pos=np.zeros((1, 14), np.float32),
        pelvis_heading_xy_world_z_pos=np.zeros((1, 3), np.float32),
        pelvis_heading_rot=np.array([[0, 0, 0, 1]], np.float32),
    )
    scales = {k: np.full(v.shape[-1], small) for k, v in state.items() if k != "pelvis_heading_rot"}
    return state, scales


def test_state_relative_noise_respects_all_scales_and_preserves_inputs():
    a, sa = state_and_scales(1e-8)
    b, sb = state_and_scales(1e-4)
    cfg = dict(probability=1, relative_std=0.1, rotation_std_rad=0)
    x = augment_ground_state27(
        a, cfg, training=True, rng=np.random.default_rng(79), normalization_std=sa
    )
    y = augment_ground_state27(
        b, cfg, training=True, rng=np.random.default_rng(79), normalization_std=sb
    )
    for k in sa:
        np.testing.assert_allclose(x[k] / sa[k], y[k] / sb[k], rtol=2e-6, atol=2e-7)
        assert np.abs(x[k] / sa[k]).max() <= 0.300001
        assert not a[k].any() and not b[k].any()
    sa["hand_joint_pos"][:] = 0
    x = augment_ground_state27(
        a, cfg, training=True, rng=np.random.default_rng(79), normalization_std=sa
    )
    assert not x["hand_joint_pos"].any()
    rng = np.random.default_rng(31)
    same = np.random.default_rng(31)
    assert augment_ground_state27(a, cfg, training=False, rng=rng) is a
    assert rng.random() == same.random()


def test_relative_state_requires_the_actual_normalizer_and_valid_scales():
    state, scales = state_and_scales(0.1)
    cfg = dict(probability=1, relative_std=0.1)
    with pytest.raises(ValueError, match="normalization statistics"):
        augment_ground_state27(state, cfg, training=True)
    scales["hand_joint_pos"][0] = -1
    with pytest.raises(ValueError, match="normalization standard deviation"):
        augment_ground_state27(state, cfg, training=True, normalization_std=scales)


def test_state69_sixpoint_geometry_stays_rigid_under_adaptive_noise():
    state, scales = state_and_scales(0.03)
    points = np.arange(18, dtype=np.float32).reshape(6, 3) / 20
    state["measured_key_pos"] = points.reshape(1, 18)
    state["measured_key_rot"] = np.tile([0, 0, 0, 1], (1, 6)).astype(np.float32)
    noisy = augment_ground_state27(
        state,
        dict(probability=1, relative_std=0.1),
        training=True,
        rng=np.random.default_rng(45),
        normalization_std=scales,
    )
    p = noisy["measured_key_pos"].reshape(6, 3)
    np.testing.assert_allclose(
        np.linalg.norm(p[:, None] - p[None, :], axis=-1),
        np.linalg.norm(points[:, None] - points[None, :], axis=-1),
        atol=2e-7,
    )
    np.testing.assert_allclose(
        np.linalg.norm(noisy["measured_key_rot"].reshape(6, 4), axis=-1), 1, atol=1e-7
    )


def test_native_head_routes_relative_noise_and_does_not_recorrupt_real_predictions():
    spec = importlib.util.spec_from_file_location(
        "relative_head_fixture", ROOT / "tests/gr00t/data/test_rtc_soft_overlap.py"
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    head, batch, _ = fixture.head_fixture()
    head.config.g1_spatial_previous_chunk_noise_probability = 1.0
    head.config.g1_spatial_previous_chunk_clean_prob = 0.0
    head.config.g1_spatial_previous_chunk_dropout_prob = 0.0
    head.config.g1_spatial_previous_hand_joint_noise_std_rad = 0.045
    head.config.g1_spatial_previous_hand_joint_noise_clip_rad = 0.15
    head.config.g1_spatial_previous_noise_relative_std = 0.1
    batch["g1_spatial_action_scale"][:, 48:] = 1e-6
    target = batch["g1_spatial_action_target"].clone()
    original = batch["g1_spatial_previous_chunk_aligned_action"].clone()
    prepared = head._prepare_g1_previous_chunk_condition(batch, batch.state)
    delta = prepared["previous"][..., 48:] - original[..., 48:]
    assert 0.01 < delta.abs().max() < 0.4
    assert torch.equal(target, batch["g1_spatial_action_target"])
    batch["g1_spatial_predicted_previous"] = torch.ones(2)
    cached = head._prepare_g1_previous_chunk_condition(batch, batch.state)
    assert torch.equal(cached["previous"], original)


def test_true_dataset_sigma_is_independent_of_decode_affine_and_constants():
    base = torch.zeros(3, 40, 62)
    base[..., 21:42:4] = 1
    data_std = torch.full((3, 62), 0.02)
    data_std[:, [0, 42, 61]] = 1e-6

    def apply(decode):
        torch.manual_seed(30)
        return add_calibrated_receding_v2_previous_noise(
            base,
            torch.ones(3, 40),
            decode,
            torch.ones(3),
            position_std_m=0.02,
            position_clip_m=0.06,
            rotation_std_rad=0,
            rotation_clip_rad=0,
            wrist_std_rad=0.02,
            wrist_clip_rad=0.06,
            hand_joint_std_rad=0.03,
            hand_joint_clip_rad=0.1,
            relative_std=0.05,
            data_std=data_std,
            minimum_action_scale=1e-5,
        )

    decode_a = torch.ones(3, 62)
    decode_b = torch.full((3, 62), 0.03)
    decode_b[:, 18:42] = 1
    a, b = apply(decode_a), apply(decode_b)
    torch.testing.assert_close(
        a[..., EU] * decode_a[:, None, EU], b[..., EU] * decode_b[:, None, EU], atol=1e-9, rtol=2e-6
    )
    assert not a[:, :, [0, 42, 61]].count_nonzero()
    physical = a[..., [1, 2, 43, 44, 48, 49]]
    assert physical.square().mean().sqrt() < 0.002
    assert physical.abs().sum() > 0
