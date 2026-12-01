"""Unified physical targets: bootstrap, SO3 blend, paired time and flow oracle."""

from types import SimpleNamespace

import pytest
import torch

from g1_camera_spatial.objective import (
    CameraSpatialObjective as CameraSpatialActionHead,
)
from g1_camera_spatial.objective import (
    blended_supervision_trajectory,
    consistency_weights,
    gt_supervision_weights,
    sample_paired_flow_time,
    so3_integrate_quat_xyzw,
    so3_relative_log_xyzw,
    trajectory_error,
)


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
