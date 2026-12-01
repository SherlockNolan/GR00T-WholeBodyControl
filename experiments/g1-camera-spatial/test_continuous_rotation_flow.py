"""Pi-cut regressions for the detached camera Spatial training bridge."""

import pytest
import torch

from g1_camera_spatial.so3 import (
    normalize_quat_xyzw,
    so3_exp_quat_xyzw,
    so3_integrate_quat_xyzw,
    so3_relative_log_xyzw,
    so3_trajectory_log_xyzw,
)


def z_trajectory(start=179.0, stop=181.0, *, batch=2):
    angle = torch.zeros(batch, 45, 6, 3)
    angle[..., 2] = torch.linspace(start, stop, 45)[None, :, None] * torch.pi / 180
    target = so3_exp_quat_xyzw(angle)
    source = torch.zeros(batch, 1, 6, 4)
    source[..., 3] = 1
    return source, target


def assert_same_rotation(a, b, atol=2e-6):
    error = so3_relative_log_xyzw(a, b)
    assert error.abs().max() < atol


def test_pi_crossing_has_smooth_target_and_identical_endpoints():
    source, target = z_trajectory()
    old = so3_relative_log_xyzw(source, target)
    fixed = so3_trajectory_log_xyzw(source, target)
    assert torch.diff(old, dim=1).norm(dim=-1).max() > 6
    assert torch.diff(fixed, dim=1).norm(dim=-1).max() < 0.001
    assert_same_rotation(so3_integrate_quat_xyzw(source, fixed), target)
    # Pose metrics retain the physically correct shortest distance.
    assert so3_relative_log_xyzw(target[:, :-1], target[:, 1:]).abs().max() < 0.001


def test_arbitrary_quaternion_signs_and_source_sign_do_not_change_bridge():
    source, target = z_trajectory()
    expected = so3_trajectory_log_xyzw(source, target)
    torch.manual_seed(84)
    signs = torch.where(torch.rand(*target.shape[:-1], 1) > 0.5, -1.0, 1.0)
    torch.testing.assert_close(so3_trajectory_log_xyzw(-source, target * signs), expected)


def test_exact_pi_tie_is_antipodal_invariant():
    source, target = z_trajectory(180, 182)
    target[:, 0, :, :3] = torch.tensor([0.0, 0.0, 1.0])
    target[:, 0, :, 3] = 0.0
    a = so3_trajectory_log_xyzw(source, target)
    b = so3_trajectory_log_xyzw(-source, -target)
    torch.testing.assert_close(a, b)
    assert torch.diff(a, dim=1).norm(dim=-1).max() < 0.001


def test_invalid_gaps_and_padding_cannot_select_a_valid_segment_branch():
    source, target = z_trajectory()
    valid = torch.ones(2, 45, dtype=torch.bool)
    valid[:, 10:20] = False
    valid[:, 40:] = False
    expected = so3_trajectory_log_xyzw(source, target, valid)
    changed = target.clone()
    torch.manual_seed(15)
    changed[~valid] = normalize_quat_xyzw(torch.randn_like(changed[~valid]))
    actual = so3_trajectory_log_xyzw(source, changed, valid)
    torch.testing.assert_close(actual[valid], expected[valid])
    for sl in [slice(0, 10), slice(20, 40)]:
        standalone = so3_trajectory_log_xyzw(source, target[:, sl])
        torch.testing.assert_close(expected[:, sl], standalone)
    assert_same_rotation(so3_integrate_quat_xyzw(source, actual), changed)


def test_empty_validity_uses_finite_legacy_padding_bridge():
    source, target = z_trajectory()
    got = so3_trajectory_log_xyzw(source, target, torch.zeros(2, 45, dtype=torch.bool))
    torch.testing.assert_close(got, so3_relative_log_xyzw(source, target))
    assert torch.isfinite(got).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_small_angles_are_finite_and_labels_have_no_autograd_graph(dtype):
    source, target = z_trajectory(-0.0001, 0.0001)
    source = source.to(dtype).requires_grad_()
    target = target.to(dtype).requires_grad_()
    omega = so3_trajectory_log_xyzw(source, target)
    assert omega.dtype == torch.float32 and torch.isfinite(omega).all()
    assert not omega.requires_grad
    assert_same_rotation(so3_integrate_quat_xyzw(source.float(), omega), target.float())


def test_identity_and_same_quaternion_are_zero_not_full_turn():
    source, _ = z_trajectory()
    q = source.expand(2, 45, 6, 4)
    assert not so3_trajectory_log_xyzw(source, q).any()
    assert not so3_trajectory_log_xyzw(source, -q).any()


def test_near_identity_path_chooses_safe_common_chart():
    source, target = z_trajectory(350, 370)
    omega = so3_trajectory_log_xyzw(source, target)
    assert omega.norm(dim=-1).max() < 0.18
    assert torch.diff(omega, dim=1).norm(dim=-1).max() < 0.01
    assert_same_rotation(so3_integrate_quat_xyzw(source, omega), target)


def test_unsupported_full_winding_is_rejected_explicitly():
    source, target = z_trajectory(0, 360)
    with pytest.raises(ValueError, match="full-turn"):
        so3_trajectory_log_xyzw(source, target)


def test_teacher_path_and_velocity_recover_identical_target_for_all_flow_times():
    source, target = z_trajectory()
    omega = so3_trajectory_log_xyzw(source, target)
    for time in [0.0, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0]:
        qt = so3_integrate_quat_xyzw(source, time * omega)
        endpoint = so3_integrate_quat_xyzw(qt, (1 - time) * omega)
        assert_same_rotation(endpoint, target)


def test_global_world_rotation_does_not_change_body_frame_flow():
    source, target = z_trajectory()
    from g1_camera_spatial.so3 import _quat_multiply_xyzw

    torch.manual_seed(97)
    global_q = normalize_quat_xyzw(torch.randn(2, 1, 1, 4))
    a = so3_trajectory_log_xyzw(source, target)
    b = so3_trajectory_log_xyzw(
        _quat_multiply_xyzw(global_q, source), _quat_multiply_xyzw(global_q, target)
    )
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)


def test_native_forward_uses_continuous_bridge_but_metrics_use_principal_log():
    import inspect

    from g1_camera_spatial import objective

    text = inspect.getsource(objective.CameraSpatialObjective.forward)
    assert "omega = so3_trajectory_log_xyzw(q0, qgt, valid)" in text
    assert "angle = so3_relative_log_xyzw(qgt, qp)" in text
    assert text.count("self._velocity(") == 1


def test_random_smooth_trajectories_preserve_endpoints_without_pi_spikes_or_rng_draws():
    torch.manual_seed(329)
    n = 512
    source = so3_exp_quat_xyzw(torch.randn(n, 1, 6, 3) * 0.5)
    base = normalize_quat_xyzw(torch.randn(n, 1, 6, 4))
    speed = torch.randn(n, 1, 6, 3) * 0.3
    time = torch.linspace(0, 1, 45)[None, :, None, None]
    target = so3_integrate_quat_xyzw(base, time * speed)
    rng_before = torch.get_rng_state().clone()
    got = so3_trajectory_log_xyzw(source, target)
    assert torch.equal(rng_before, torch.get_rng_state())
    assert torch.isfinite(got).all()
    assert torch.diff(got, dim=1).norm(dim=-1).max() < 0.1
    assert_same_rotation(so3_integrate_quat_xyzw(source, got), target)
    old = so3_relative_log_xyzw(source, target)
    assert (torch.diff(old, dim=1).norm(dim=-1) > 6).sum() > 50
