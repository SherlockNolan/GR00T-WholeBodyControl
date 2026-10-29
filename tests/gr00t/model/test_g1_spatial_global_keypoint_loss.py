from collections import OrderedDict

from gr00t.model.modules.g1_spatial_ref_head import (
    G1SpatialActionDecoder,
    canonicalize_quat_sequence_to_anchor_xyzw,
    g1_spatial_async_overlap_consistency_losses,
    g1_spatial_extra_control_losses,
    g1_spatial_keypoint_position_losses,
    g1_spatial_rotation_geodesic_loss,
    g1_spatial_rotation_losses,
    rectified_flow_endpoint,
    so3_exp_quat_xyzw,
    so3_integrate_quat_xyzw,
    so3_relative_log_xyzw,
    so3_right_compose_quat_xyzw,
    so3_right_relative_quat_xyzw,
    so3_sample_uniform_quat_xyzw,
)
import torch


GROUPS = OrderedDict(
    [
        ("future_heading_xy_world_z_key_pos", 18),
        ("future_heading_key_rot", 24),
        ("extra_control_target", 20),
    ]
)


def test_rectified_flow_endpoint_uses_the_remaining_one_minus_t_interval():
    source = torch.tensor([[[2.0, -1.0]]])
    target = torch.tensor([[[5.0, 3.0]]])
    time = torch.tensor([[[0.4]]])
    velocity = target - source
    noisy = (1.0 - time) * source + time * target
    estimate = rectified_flow_endpoint(noisy, velocity, time)
    assert torch.allclose(estimate, target)


def _consistent_async_pair(delta_s: float = 0.28):
    horizon = 15
    estimate = torch.zeros(2, horizon, 62)
    offset = torch.zeros(2, 62)
    scale = torch.ones(2, 62)
    mask = torch.ones_like(estimate)
    anchors = torch.tensor([[0.0, 0.0, 0.0], [1.0, -0.3, 0.4]])
    trajectory_origin = torch.tensor([0.0, delta_s])
    point_offsets = torch.tensor(
        [
            [0.00, 0.00, 0.80],
            [0.10, 0.10, 0.90],
            [0.10, -0.10, 0.90],
            [-0.05, 0.12, 0.10],
            [-0.05, -0.12, 0.10],
            [0.00, 0.00, 1.10],
        ]
    )

    for batch_index, start in enumerate((0.0, delta_s)):
        time = start + 0.1 * torch.arange(horizon)
        world = point_offsets[None].repeat(horizon, 1, 1)
        world[..., 0] += time[:, None]
        world[..., 1] += 0.2 * time[:, None]
        yaw = anchors[batch_index, 2]
        cosine, sine = torch.cos(yaw), torch.sin(yaw)
        relative = world[..., :2] - anchors[batch_index, :2]
        local = world.clone()
        local[..., 0] = cosine * relative[..., 0] + sine * relative[..., 1]
        local[..., 1] = -sine * relative[..., 0] + cosine * relative[..., 1]
        estimate[batch_index, :, :18] = local.reshape(horizon, 18)

        inverse_heading = torch.tensor([0.0, 0.0, -torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)])
        estimate[batch_index, :, 18:42] = inverse_heading.repeat(horizon, 6)
        estimate[batch_index, :, 42:48] = (0.1 * time)[:, None].repeat(1, 6)
        estimate[batch_index, :, 48:62] = (0.25 * time)[:, None].repeat(1, 14)
    return estimate, offset, scale, mask, anchors, trajectory_origin


def test_async_overlap_consistency_uses_fractional_world_frame_alignment():
    estimate, offset, scale, mask, anchors, trajectory_origin = _consistent_async_pair()
    terms = g1_spatial_async_overlap_consistency_losses(
        estimate,
        offset,
        scale,
        GROUPS,
        mask,
        anchors,
        trajectory_origin,
        1,
    )
    assert torch.allclose(terms["position_rmse_m"], torch.zeros(()), atol=1e-6)
    assert torch.allclose(terms["position_normalized_huber"], torch.zeros(()), atol=1e-6)
    assert torch.allclose(terms["rotation_normalized_huber"], torch.zeros(()), atol=1e-6)
    assert torch.allclose(terms["wrist_normalized_huber"], torch.zeros(()), atol=1e-6)
    assert torch.allclose(terms["hand_joint_normalized_huber"], torch.zeros(()), atol=1e-6)
    assert torch.allclose(terms["overlap_steps_mean"], torch.tensor(12.0))
    assert torch.allclose(terms["delta_s_mean"], torch.tensor(0.28))


def test_async_overlap_consistency_penalizes_chunk_boundary_jitter():
    estimate, offset, scale, mask, anchors, trajectory_origin = _consistent_async_pair()
    estimate[1, 0, 0] += 0.06
    base_rotation = estimate[1, 0, 18:22]
    estimate[1, 0, 18:22] = so3_integrate_quat_xyzw(
        base_rotation, torch.tensor([torch.pi / 18.0, 0.0, 0.0])
    )
    estimate[1, 0, 42] += 0.2
    estimate[1, 0, 48] += 0.5
    terms = g1_spatial_async_overlap_consistency_losses(
        estimate,
        offset,
        scale,
        GROUPS,
        mask,
        anchors,
        trajectory_origin,
        1,
    )
    assert terms["position_normalized_huber"] > 0
    assert terms["position_rmse_m"] > 0
    assert terms["rotation_normalized_huber"] > 0
    assert terms["rotation_mean_deg"] > 0
    assert terms["wrist_normalized_huber"] > 0
    assert terms["wrist_mae_rad"] > 0
    assert terms["hand_joint_normalized_huber"] > 0
    assert terms["hand_joint_mae_rad"] > 0


def test_decoder_diffuses_fourteen_hand_joints_per_horizon_timestep():
    decoder = G1SpatialActionDecoder(
        num_categories=4,
        input_dim=12,
        hidden_dim=16,
        action_groups=GROUPS,
    )
    decoded = decoder(torch.randn(3, 15, 12), torch.tensor([1, 1, 1]))
    assert decoded["extra_control_target"].shape == (3, 15, 20)


def test_decoder_extra_head_reset_materializes_finite_flow_parameters():
    decoder = G1SpatialActionDecoder(
        num_categories=4,
        input_dim=12,
        hidden_dim=16,
        action_groups=GROUPS,
    )
    with torch.no_grad():
        next(decoder.extra_head.parameters()).fill_(float("nan"))
    decoder.reset_extra_head_parameters()
    assert all(torch.isfinite(parameter).all() for parameter in decoder.extra_head.parameters())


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


def test_so3_right_residual_uses_base_then_delta_for_noncommuting_rotations():
    base = so3_exp_quat_xyzw(torch.tensor([0.0, 0.0, torch.pi / 2.0]))
    delta = so3_exp_quat_xyzw(torch.tensor([torch.pi / 6.0, 0.0, 0.0]))
    target = so3_right_compose_quat_xyzw(base, delta)

    recovered_delta = so3_right_relative_quat_xyzw(base, target)
    reconstructed = so3_right_compose_quat_xyzw(base, recovered_delta)
    assert torch.allclose(so3_relative_log_xyzw(delta, recovered_delta), torch.zeros(3), atol=1e-6)
    assert torch.allclose(so3_relative_log_xyzw(target, reconstructed), torch.zeros(3), atol=1e-6)

    # Left composition is physically different for these noncommuting axes.
    wrong_left_composition = so3_right_compose_quat_xyzw(delta, base)
    assert so3_relative_log_xyzw(target, wrong_left_composition).norm() > 0.1


def test_so3_right_residual_is_antipode_invariant_and_composition_is_unit():
    base = 3.0 * so3_exp_quat_xyzw(torch.tensor([0.2, -0.1, 0.4]))
    target = 0.25 * so3_exp_quat_xyzw(torch.tensor([-0.3, 0.5, 0.1]))
    expected = so3_right_relative_quat_xyzw(base, target)

    for signed_base, signed_target in (
        (base, target),
        (-base, target),
        (base, -target),
        (-base, -target),
    ):
        actual = so3_right_relative_quat_xyzw(signed_base, signed_target)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        composed = so3_right_compose_quat_xyzw(signed_base, actual)
        torch.testing.assert_close(composed.norm(), torch.ones(()), atol=1e-6, rtol=1e-6)
        assert so3_relative_log_xyzw(composed, signed_target).norm() < 1e-5


def test_so3_right_residual_composition_has_finite_nonzero_gradients():
    base_rotvec = torch.tensor([0.15, -0.25, 0.35], requires_grad=True)
    residual_rotvec = torch.tensor([0.08, 0.03, -0.06], requires_grad=True)
    base = so3_exp_quat_xyzw(base_rotvec)
    residual = so3_exp_quat_xyzw(residual_rotvec)
    prediction = so3_right_compose_quat_xyzw(base, residual)
    fixed_target = so3_exp_quat_xyzw(torch.tensor([-0.2, 0.1, 0.5]))
    loss = so3_relative_log_xyzw(prediction, fixed_target).square().sum()
    loss.backward()

    assert base_rotvec.grad is not None and torch.isfinite(base_rotvec.grad).all()
    assert residual_rotvec.grad is not None and torch.isfinite(residual_rotvec.grad).all()
    assert base_rotvec.grad.norm() > 0
    assert residual_rotvec.grad.norm() > 0


def test_quaternion_sequence_canonicalization_uses_anchor_then_time():
    anchor = so3_exp_quat_xyzw(torch.tensor([[0.1, -0.2, 0.3], [-0.2, 0.1, 0.05]]))
    physical = so3_exp_quat_xyzw(
        torch.tensor(
            [
                [[0.11, -0.20, 0.30], [-0.20, 0.11, 0.05]],
                [[0.12, -0.19, 0.31], [-0.21, 0.11, 0.06]],
                [[0.13, -0.18, 0.32], [-0.22, 0.12, 0.07]],
            ]
        )
    )
    signed = physical.clone()
    signed[0] *= -1.0
    signed[2, 1] *= -1.0
    canonical = canonicalize_quat_sequence_to_anchor_xyzw(signed, anchor)

    assert torch.all((canonical[0] * anchor).sum(dim=-1) >= 0.0)
    assert torch.all((canonical[1:] * canonical[:-1]).sum(dim=-1) >= 0.0)
    torch.testing.assert_close(canonical.norm(dim=-1), torch.ones(3, 2), atol=1e-6, rtol=1e-6)
    assert so3_relative_log_xyzw(canonical, physical).norm(dim=-1).max() < 1e-5


def test_keypoint_position_loss_uses_physical_coordinates_after_unnormalization():
    estimate = torch.zeros(1, 1, 62)
    target = torch.zeros_like(estimate)
    action_offset = torch.full((1, 62), 0.5)
    action_scale = torch.full((1, 62), 0.5)
    start, end = 0, 18
    # A normalized zero decodes to 0.5 m. The physical target is 0.5 m, so
    # both global point and pairwise geometry losses must be exactly zero.
    target[..., start:end] = 0.5
    terms = g1_spatial_keypoint_position_losses(
        estimate,
        target,
        action_offset,
        action_scale,
        GROUPS,
        torch.ones_like(estimate),
    )
    assert torch.allclose(terms["keypoint_position_mse"], torch.zeros(()))
    assert torch.allclose(terms["keypoint_pair_mse"], torch.zeros(()))


def test_keypoint_position_loss_penalizes_translation_and_relative_geometry():
    estimate = torch.zeros(1, 1, 62)
    target = torch.zeros_like(estimate)
    action_offset = torch.full((1, 62), 0.5)
    action_scale = torch.full((1, 62), 0.5)
    start, end = 0, 18
    target[..., start:end] = 0.5
    estimate[..., start : start + 3] = 1.0  # Decodes first keypoint to 1 m.
    terms = g1_spatial_keypoint_position_losses(
        estimate,
        target,
        action_offset,
        action_scale,
        GROUPS,
        torch.ones_like(estimate),
    )
    assert terms["keypoint_position_mse"] > 0
    assert terms["keypoint_pair_mse"] > 0


def test_rotation_geodesic_loss_is_sign_invariant_and_supervised():
    estimate = torch.zeros(1, 1, 62)
    target = torch.zeros_like(estimate)
    action_offset = torch.zeros(1, 62)
    action_scale = torch.ones(1, 62)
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
    assert (
        g1_spatial_rotation_geodesic_loss(
            estimate, target, action_offset, action_scale, GROUPS, torch.ones_like(estimate)
        )
        > 0
    )


def test_rotation_geodesic_loss_uses_identity_embedded_quaternions_directly():
    estimate = torch.zeros(1, 1, 62)
    target = torch.zeros_like(estimate)
    action_offset = torch.full((1, 62), -2.0)
    action_scale = torch.full((1, 62), 2.0)
    start, end = 18, 42
    # Quaternion actions are identity-embedded, so the model action slice is
    # already physical and must not be transformed by min/max statistics.
    estimate[..., start:end:4] = 0.0
    estimate[..., start + 1 : end : 4] = 0.0
    estimate[..., start + 2 : end : 4] = 0.0
    estimate[..., start + 3 : end : 4] = 1.0
    target[..., start + 3 : end : 4] = 1.0
    loss = g1_spatial_rotation_geodesic_loss(
        estimate, target, action_offset, action_scale, GROUPS, torch.ones_like(estimate)
    )
    assert torch.allclose(loss, torch.zeros(()), atol=1e-5)


def test_relative_rotation_loss_supervises_motion_not_static_smoothness():
    estimate = torch.zeros(1, 2, 62)
    target = torch.zeros_like(estimate)
    action_offset = torch.zeros(1, 62)
    action_scale = torch.ones(1, 62)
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
    estimate = torch.zeros(1, 1, 62)
    target = torch.zeros_like(estimate)
    action_offset = torch.zeros(1, 62)
    action_scale = torch.full((1, 62), 2.0)
    start, end = 42, 62
    # Normalized zero decodes to 0 rad and exactly matches the target.
    terms = g1_spatial_extra_control_losses(
        estimate, target, action_offset, action_scale, GROUPS, torch.ones_like(estimate)
    )
    assert torch.allclose(terms["target_mse_rad2"], torch.zeros(()))
    assert torch.allclose(terms["target_mae_rad"], torch.zeros(()))
    assert torch.allclose(terms["wrist_mse_rad2"], torch.zeros(()))
    assert torch.allclose(terms["hand_joint_mse_rad2"], torch.zeros(()))

    # A normalized 0.5 decodes to +1 rad under [-2, 2] statistics.
    estimate[..., start:end] = 0.5
    terms = g1_spatial_extra_control_losses(
        estimate, target, action_offset, action_scale, GROUPS, torch.ones_like(estimate)
    )
    assert torch.allclose(terms["target_mse_rad2"], torch.ones(()), atol=1e-5)
    assert torch.allclose(terms["target_mae_rad"], torch.ones(()), atol=1e-5)
    assert torch.allclose(terms["wrist_mse_rad2"], torch.ones(()), atol=1e-5)
    assert torch.allclose(terms["hand_joint_mse_rad2"], torch.ones(()), atol=1e-5)


def test_physical_trajectory_losses_supervise_the_last_of_all_15_steps():
    horizon = 15
    estimate = torch.zeros(1, horizon, 62, requires_grad=True)
    target = torch.zeros_like(estimate)
    action_offset = torch.zeros(1, 62)
    action_scale = torch.ones(1, 62)
    mask = torch.ones_like(estimate)

    # Identity rotations everywhere, then inject errors only in timestep 14.
    estimate_data = estimate.detach().clone()
    estimate_data[..., 21:42:4] = 1.0
    target[..., 21:42:4] = 1.0
    estimate_data[:, -1, 0:3] = 0.10
    estimate_data[:, -1, 18] = 2**-0.5
    estimate_data[:, -1, 21] = 2**-0.5
    estimate_data[:, -1, 42:48] = 0.20
    estimate = estimate_data.requires_grad_(True)

    pos = g1_spatial_keypoint_position_losses(
        estimate, target, action_offset, action_scale, GROUPS, mask
    )["keypoint_position_mse"]
    rot = g1_spatial_rotation_losses(estimate, target, action_offset, action_scale, GROUPS, mask)[
        "absolute_geodesic_rad2"
    ]
    wrist = g1_spatial_extra_control_losses(
        estimate, target, action_offset, action_scale, GROUPS, mask
    )["wrist_mse_rad2"]
    total = pos + rot + wrist
    assert pos > 0
    assert rot > 0
    assert wrist > 0
    total.backward()
    assert estimate.grad is not None
    assert estimate.grad[:, -1].abs().sum() > 0

    # Masking only the last row removes all three injected errors. This guards
    # against a future regression that accidentally supervises row zero only.
    masked = mask.clone()
    masked[:, -1] = 0.0
    assert torch.allclose(
        g1_spatial_keypoint_position_losses(
            estimate.detach(), target, action_offset, action_scale, GROUPS, masked
        )["keypoint_position_mse"],
        torch.zeros(()),
    )
    assert torch.allclose(
        g1_spatial_rotation_losses(
            estimate.detach(), target, action_offset, action_scale, GROUPS, masked
        )["absolute_geodesic_rad2"],
        torch.zeros(()),
        atol=1e-5,
    )
    assert torch.allclose(
        g1_spatial_extra_control_losses(
            estimate.detach(), target, action_offset, action_scale, GROUPS, masked
        )["wrist_mse_rad2"],
        torch.zeros(()),
    )
