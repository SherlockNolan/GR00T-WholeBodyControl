from collections import OrderedDict

import torch

from gr00t.model.modules.g1_spatial_ref_head import (
    G1SpatialTriggerClassifier,
    g1_spatial_global_keypoint_losses,
    g1_spatial_extra_control_losses,
    g1_spatial_rotation_geodesic_loss,
    g1_spatial_rotation_losses,
    so3_exp_quat_xyzw,
    so3_integrate_quat_xyzw,
    so3_relative_log_xyzw,
    so3_sample_uniform_quat_xyzw,
)


GROUPS = OrderedDict(
    [
        ("future_local_key_pos", 18),
        ("future_local_key_rot", 24),
        ("extra_control_target", 8),
    ]
)


def test_trigger_classifier_outputs_one_request_level_command():
    classifier = G1SpatialTriggerClassifier(vl_dim=12, state_dim=8, hidden_dim=16)
    logits = classifier(
        torch.randn(3, 7, 12),
        torch.randn(3, 4, 8),
        torch.ones(3, 7),
    )
    assert logits.shape == (3, 2)


def test_so3_exp_log_roundtrip_and_group_integration_are_finite():
    rotvec = torch.tensor(
        [[[0.0, 0.0, 0.0], [0.2, -0.3, 0.4], [2.8, 0.1, -0.2]]],
        requires_grad=True,
    )
    identity = torch.zeros(1, 3, 4)
    identity[..., 3] = 1.0
    target = so3_exp_quat_xyzw(rotvec)
    recovered = so3_relative_log_xyzw(identity, target)
    assert torch.allclose(recovered, rotvec, atol=1e-5)
    integrated = so3_integrate_quat_xyzw(identity, recovered)
    assert torch.allclose(integrated, target, atol=1e-5)
    integrated.square().sum().backward()
    assert torch.isfinite(rotvec.grad).all()


def test_so3_uniform_samples_are_unit_quaternions():
    sample = so3_sample_uniform_quat_xyzw((128,), device="cpu", dtype=torch.float32)
    assert sample.shape == (128, 4)
    assert torch.allclose(sample.norm(dim=-1), torch.ones(128), atol=1e-5)


def test_global_keypoint_loss_uses_physical_coordinates_after_unnormalization():
    estimate = torch.zeros(1, 1, 50)
    target = torch.zeros_like(estimate)
    action_offset = torch.full((1, 50), 0.5)
    action_scale = torch.full((1, 50), 0.5)
    start, end = 0, 18
    # A normalized zero decodes to 0.5 m. The physical target is 0.5 m, so
    # both global point and pairwise geometry losses must be exactly zero.
    target[..., start:end] = 0.5
    terms = g1_spatial_global_keypoint_losses(
        estimate,
        target,
        action_offset,
        action_scale,
        GROUPS,
        torch.ones_like(estimate),
    )
    assert torch.allclose(terms["global_keypoint_mse"], torch.zeros(()))
    assert torch.allclose(terms["global_keypoint_pair_mse"], torch.zeros(()))


def test_global_keypoint_loss_penalizes_global_translation_and_relative_geometry():
    estimate = torch.zeros(1, 1, 50)
    target = torch.zeros_like(estimate)
    action_offset = torch.full((1, 50), 0.5)
    action_scale = torch.full((1, 50), 0.5)
    start, end = 0, 18
    target[..., start:end] = 0.5
    estimate[..., start : start + 3] = 1.0  # Decodes first keypoint to 1 m.
    terms = g1_spatial_global_keypoint_losses(
        estimate,
        target,
        action_offset,
        action_scale,
        GROUPS,
        torch.ones_like(estimate),
    )
    assert terms["global_keypoint_mse"] > 0
    assert terms["global_keypoint_pair_mse"] > 0


def test_rotation_geodesic_loss_is_sign_invariant_and_supervised():
    estimate = torch.zeros(1, 1, 50)
    target = torch.zeros_like(estimate)
    action_offset = torch.zeros(1, 50)
    action_scale = torch.ones(1, 50)
    start, end = 18, 42
    target[..., start + 3 : end : 4] = -1.0
    # With [-1, 1] statistics, normalized -1 decodes to physical -1.
    # q and -q are the same SO(3) rotation.
    estimate[..., start + 3 : end : 4] = 1.0
    loss = g1_spatial_rotation_geodesic_loss(
        estimate, target, action_offset, action_scale, GROUPS, torch.ones_like(estimate)
    )
    assert torch.allclose(loss, torch.zeros(()), atol=1e-5)
    estimate[..., start] = 1.0
    assert g1_spatial_rotation_geodesic_loss(
        estimate, target, action_offset, action_scale, GROUPS, torch.ones_like(estimate)
    ) > 0


def test_rotation_geodesic_loss_uses_identity_embedded_quaternions_directly():
    estimate = torch.zeros(1, 1, 50)
    target = torch.zeros_like(estimate)
    action_offset = torch.full((1, 50), -2.0)
    action_scale = torch.full((1, 50), 2.0)
    start, end = 18, 42
    # Quaternion actions are identity-embedded, so the model action slice is
    # already physical and must not be transformed by min/max statistics.
    estimate[..., start : end : 4] = 0.0
    estimate[..., start + 1 : end : 4] = 0.0
    estimate[..., start + 2 : end : 4] = 0.0
    estimate[..., start + 3 : end : 4] = 1.0
    target[..., start + 3 : end : 4] = 1.0
    loss = g1_spatial_rotation_geodesic_loss(
        estimate, target, action_offset, action_scale, GROUPS, torch.ones_like(estimate)
    )
    assert torch.allclose(loss, torch.zeros(()), atol=1e-5)


def test_relative_rotation_loss_supervises_motion_not_static_smoothness():
    estimate = torch.zeros(1, 2, 50)
    target = torch.zeros_like(estimate)
    action_offset = torch.zeros(1, 50)
    action_scale = torch.ones(1, 50)
    start, end = 18, 42
    estimate[..., start + 3 : end : 4] = 1.0
    target[..., start + 3 : end : 4] = 1.0
    # Give both trajectories the same 90-degree second-frame rotation. A plain
    # smoothness penalty would be nonzero; relative-to-target supervision is zero.
    value = 2**-0.5
    estimate[:, 1, start:end:4] = value
    estimate[:, 1, start + 3 : end : 4] = value
    target.copy_(estimate)
    terms = g1_spatial_rotation_losses(
        estimate, target, action_offset, action_scale, GROUPS, torch.ones_like(estimate)
    )
    assert torch.allclose(terms["absolute_geodesic_rad2"], torch.zeros(()), atol=1e-5)
    assert torch.allclose(terms["relative_geodesic_rad2"], torch.zeros(()), atol=1e-5)
    assert torch.allclose(terms["quat_norm"], torch.zeros(()), atol=1e-5)


def test_extra_control_loss_uses_physical_joint_coordinates():
    estimate = torch.zeros(1, 1, 50)
    target = torch.zeros_like(estimate)
    action_offset = torch.zeros(1, 50)
    action_scale = torch.full((1, 50), 2.0)
    start, end = 42, 50
    # Normalized zero decodes to 0 rad and exactly matches the target.
    terms = g1_spatial_extra_control_losses(
        estimate, target, action_offset, action_scale, GROUPS, torch.ones_like(estimate)
    )
    assert torch.allclose(terms["target_mse_rad2"], torch.zeros(()))
    assert torch.allclose(terms["target_mae_rad"], torch.zeros(()))
    assert torch.allclose(terms["wrist_mse_rad2"], torch.zeros(()))
    assert torch.allclose(terms["gripper_trigger_mse"], torch.zeros(()))

    # A normalized 0.5 decodes to +1 rad under [-2, 2] statistics.
    estimate[..., start:end] = 0.5
    terms = g1_spatial_extra_control_losses(
        estimate, target, action_offset, action_scale, GROUPS, torch.ones_like(estimate)
    )
    assert torch.allclose(terms["target_mse_rad2"], torch.ones(()), atol=1e-5)
    assert torch.allclose(terms["target_mae_rad"], torch.ones(()), atol=1e-5)
    assert torch.allclose(terms["wrist_mse_rad2"], torch.ones(()), atol=1e-5)
    assert torch.allclose(terms["gripper_trigger_mse"], torch.ones(()), atol=1e-5)
