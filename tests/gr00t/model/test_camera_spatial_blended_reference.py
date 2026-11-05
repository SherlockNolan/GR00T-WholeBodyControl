"""Unified physical targets: bootstrap, SO3 blend, paired time and flow oracle."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from gr00t.model.modules.g1_camera_spatial import (
    CameraSpatialActionHead,
    blended_supervision_trajectory,
    consistency_weights,
    gt_supervision_weights,
    sample_paired_flow_time,
    so3_integrate_quat_xyzw,
    so3_relative_log_xyzw,
    trajectory_error,
)
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature


def references():
    gt = torch.zeros(2, 45, 62)
    gt[..., 18:42] = torch.tensor([0.0, 0.0, 0.0, 1.0] * 6)
    previous = gt[:, :30].clone()
    previous[..., :18] = torch.linspace(0.01, 0.03, 30)[None, :, None]
    previous[..., 42:] = 0.1
    q = previous[..., 18:42].reshape(2, 30, 6, 4)
    delta = torch.zeros(2, 30, 6, 3)
    delta[..., 2] = 0.4
    previous[..., 18:42] = so3_integrate_quat_xyzw(q, delta).flatten(-2)
    inputs = dict(
        camera_previous=previous.requires_grad_(),
        camera_previous_reference=gt[:, :30].clone(),
        camera_previous_valid=torch.ones(2, 30),
    )
    return gt, inputs


def test_blend_has_exact_prefix_tail_and_complementary_c2_transition():
    gt, inputs = references()
    target, weights = blended_supervision_trajectory(gt, inputs)
    assert not target.requires_grad
    torch.testing.assert_close(target[:, :15], inputs["camera_previous"][:, :15])
    assert not torch.allclose(target[:, :15], inputs["camera_previous_reference"][:, :15])
    torch.testing.assert_close(target[:, 30:], gt[:, 30:])
    alpha = consistency_weights()
    torch.testing.assert_close(alpha + gt_supervision_weights(), torch.ones(45))
    assert (alpha[:15] == 1).all() and not alpha[30:].any()
    assert (alpha[:-1] >= alpha[1:]).all()
    torch.testing.assert_close(weights, alpha[None, :30].expand(2, -1))
    for tick in [15, 20, 29]:
        torch.testing.assert_close(
            target[:, tick, :18],
            alpha[tick] * inputs["camera_previous"][:, tick, :18],
        )
        angle = so3_relative_log_xyzw(
            gt[:, tick, 18:42].reshape(2, 6, 4),
            target[:, tick, 18:42].reshape(2, 6, 4),
        )
        torch.testing.assert_close(angle[..., 2], torch.full((2, 6), 0.4 * alpha[tick]))


def test_dropout_bootstrap_partial_validity_and_quaternion_sign():
    gt, inputs = references()
    inputs["camera_previous_valid"][0] = 0
    inputs["camera_previous_valid"][1, 7] = 0
    target, _ = blended_supervision_trajectory(gt, inputs)
    torch.testing.assert_close(target[0], gt[0])
    torch.testing.assert_close(target[1, 7], gt[1, 7])
    flipped = dict(inputs, camera_previous=inputs["camera_previous"].detach().clone())
    flipped["camera_previous"][..., 18:42] *= -1
    other, _ = blended_supervision_trajectory(gt, flipped)
    error = so3_relative_log_xyzw(
        target[..., 18:42].reshape(2, 45, 6, 4),
        other[..., 18:42].reshape(2, 45, 6, 4),
    )
    assert error.abs().max() < 1e-6


def test_matching_blend_has_zero_derivative_loss_despite_biased_previous():
    gt, inputs = references()
    target, _ = blended_supervision_trajectory(gt, inputs)
    valid = torch.ones(2, 45, dtype=torch.bool)
    exact, _ = trajectory_error(target, target, valid, torch.ones(45), orders=(1, 2))
    wrong, _ = trajectory_error(target, gt, valid, torch.ones(45), orders=(1, 2))
    assert exact == 0 and wrong > 0


def test_pair_time_is_shared_and_nonpaired_batches_remain_independent():
    sizes = []

    def sample(count, device, dtype):
        sizes.append(count)
        return torch.arange(count, device=device, dtype=dtype) / max(1, count)

    time = sample_paired_flow_time(
        sample, dict(g1_spatial_consistency_pair_count=2), 4, "cpu", torch.float32
    )
    torch.testing.assert_close(time[:2], time[2:])
    assert sizes == [2] and time[0] != time[1]
    time = sample_paired_flow_time(sample, {}, 4, "cpu", torch.float32)
    assert len(time.unique()) == 4
    with pytest.raises(ValueError, match="pair_count"):
        sample_paired_flow_time(
            sample, dict(g1_spatial_consistency_pair_count=2), 3, "cpu", torch.float32
        )


def test_rotation_source_is_identity_plus_shared_noise_in_train_and_inference():
    owner = SimpleNamespace(config=SimpleNamespace(g1_spatial_rotation_base_noise_std_rad=0.5))
    first = dict(state=torch.zeros(2, 3, 85))
    second = dict(state=torch.randn(2, 3, 85))
    source = CameraSpatialActionHead._rotation_source
    torch.manual_seed(345)
    a = source(owner, first)
    torch.manual_seed(345)
    b = source(owner, second)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[:, :1].expand_as(a), a)
    owner.config.g1_spatial_rotation_base_noise_std_rad = 0
    zero = source(owner, second)
    assert not zero[..., :3].any() and (zero[..., 3] == 1).all()


@pytest.mark.parametrize("flow_time", [0.01, 0.5, 0.99])
def test_actual_forward_oracle_uses_one_target_for_flow_endpoint_and_derivatives(
    monkeypatch, flow_time
):
    spec = importlib.util.spec_from_file_location(
        "camera_blend_fixture", Path(__file__).with_name("test_camera_spatial.py")
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    head = fixture.small_head()
    clean, inputs = references()
    target, _ = blended_supervision_trajectory(clean, inputs)
    offset, scale = torch.zeros(2, 62), torch.ones(2, 62)
    offset[:, :18] = 0.7
    scale[:, :18] = 0.2
    normalized = (target - offset[:, None]) / scale[:, None]
    state = torch.zeros(2, 3, 85)
    state[..., 38:62] = torch.tensor([0.0, 0.0, 0.0, 1.0] * 6)
    inputs.update(
        state=state,
        state_valid=torch.ones(2, 3, dtype=torch.bool),
        action=(clean - offset[:, None]) / scale[:, None],
        action_mask=torch.ones_like(clean),
        embodiment_id=torch.tensor([0, 1]),
        camera_previous=inputs["camera_previous"].detach().clone(),
        camera_previous_source=torch.tensor([0, 2]),
        camera_action_offset=offset,
        camera_action_scale=scale,
        g1_spatial_consistency_pair_count=1,
    )
    calls = []

    def velocity(backbone, context, xt, time, embodiment):
        calls.append(time)
        remaining = (1 - time)[:, None, None]
        rotation = (
            so3_relative_log_xyzw(
                xt[..., 18:42].reshape(2, 45, 6, 4),
                target[..., 18:42].reshape(2, 45, 6, 4),
            )
            / remaining[..., None]
        )
        return dict(
            future_heading_xy_world_z_key_pos=(normalized[..., :18] - xt[..., :18]) / remaining,
            future_heading_key_rot=rotation.flatten(-2),
            extra_control_target=(normalized[..., 42:] - xt[..., 42:]) / remaining,
        )

    monkeypatch.setattr(head, "_velocity", velocity)
    monkeypatch.setattr(
        head,
        "sample_time",
        lambda n, device, dtype: torch.full((n,), flow_time, device=device, dtype=dtype),
    )
    import gr00t.model.modules.g1_camera_spatial as module

    def circular_reference(*args):
        raise AssertionError("A prediction may not redefine its own flow training target")

    monkeypatch.setattr(module, "paired_previous_reference", circular_reference)
    bb = BatchFeature(
        dict(
            backbone_features=torch.randn(2, 8, 64),
            backbone_attention_mask=torch.ones(2, 8, dtype=torch.long),
            image_mask=torch.ones(2, 8, dtype=torch.bool),
        )
    )
    output = head(bb, BatchFeature(inputs))
    assert len(calls) == 1 and calls[0][0] == calls[0][1]
    assert output.loss < 1e-7
    assert output.loss_metrics["metric/target/rotation_rmse_rad"] < 1e-5
    assert output.loss_metrics["metric/rotation_rmse_rad"] > 0.1
