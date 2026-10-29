from collections import OrderedDict

from gr00t.model.modules.g1_spatial_receding_v2_head import (
    V2_ACTION_GROUPS,
    G1SpatialRecedingV2ActionDecoder,
    add_calibrated_receding_v2_previous_noise,
    build_receding_v2_residual_base,
    encode_receding_v2_action_residual,
    g1_spatial_receding_v2_physics_losses,
    parse_receding_v2_action_groups,
    reconstruct_receding_v2_absolute_action,
)
from gr00t.model.modules.g1_spatial_ref_head import (
    g1_spatial_async_overlap_consistency_losses,
    so3_exp_quat_xyzw,
    so3_relative_log_xyzw,
    so3_right_compose_quat_xyzw,
    so3_right_relative_quat_xyzw,
)
import pytest
import torch


def test_v2_action_layout_is_fail_closed():
    assert parse_receding_v2_action_groups(dict(V2_ACTION_GROUPS), 62) == V2_ACTION_GROUPS
    with pytest.raises(ValueError, match="expected"):
        parse_receding_v2_action_groups(
            {"future_heading_xy_world_z_key_pos": 18, "future_heading_key_rot": 24},
            42,
        )


def test_v2_decoder_emits_dense_60_row_physical_groups():
    decoder = G1SpatialRecedingV2ActionDecoder(
        num_categories=2,
        input_dim=32,
        hidden_dim=32,
        action_groups=V2_ACTION_GROUPS,
    )
    output = decoder(torch.randn(2, 65, 32), torch.tensor([0, 1]))
    assert output["future_heading_xy_world_z_key_pos"].shape == (2, 60, 18)
    assert output["future_heading_key_rot"].shape == (2, 60, 6, 3)
    assert output["extra_control_target"].shape == (2, 60, 20)


def test_v2_dt_aware_regularizer_ignores_invalid_tail():
    action = torch.zeros(1, 60, 62)
    action[..., 18:42] = 0.0
    action[..., 21:42:4] = 1.0  # six identity xyzw quaternions
    time = torch.arange(60, dtype=torch.float32) * 0.02
    action[0, :, 0] = 0.5 * 2.0 * time.square()  # 2 m/s^2 in one channel
    mask = torch.ones_like(action)
    mask[:, 50:] = 0.0
    baseline = g1_spatial_receding_v2_physics_losses(action, OrderedDict(V2_ACTION_GROUPS), mask)
    corrupted = action.clone()
    corrupted[:, 50:, 0] = 1e5
    compared = g1_spatial_receding_v2_physics_losses(corrupted, OrderedDict(V2_ACTION_GROUPS), mask)
    assert baseline["temporal_accel"] > 0
    torch.testing.assert_close(baseline["temporal_accel"], compared["temporal_accel"])
    torch.testing.assert_close(baseline["quat_unit"], torch.zeros(()))


def test_v2_overlap_aligns_40_rows_by_world_time_and_query_frame():
    action = torch.zeros(2, 60, 62)
    mask = torch.ones_like(action)
    anchors = torch.tensor([[0.0, 0.0, 0.0], [0.7, -0.2, 0.4]])
    origins = torch.tensor([0.0, 0.4])
    points = torch.tensor(
        [
            [0.0, 0.0, 0.8],
            [0.1, 0.1, 0.9],
            [0.1, -0.1, 0.9],
            [-0.1, 0.1, 0.1],
            [-0.1, -0.1, 0.1],
            [0.0, 0.0, 1.1],
        ]
    )
    for sample, origin in enumerate(origins):
        time = origin + 0.02 * torch.arange(60)
        world = points[None].repeat(60, 1, 1)
        world[..., 0] += 0.2 * time[:, None]
        world[..., 1] -= 0.1 * time[:, None]
        yaw = anchors[sample, 2]
        c, s = torch.cos(yaw), torch.sin(yaw)
        relative = world[..., :2] - anchors[sample, :2]
        local = world.clone()
        local[..., 0] = c * relative[..., 0] + s * relative[..., 1]
        local[..., 1] = -s * relative[..., 0] + c * relative[..., 1]
        action[sample, :, :18] = local.reshape(60, 18)
        inverse_heading = torch.tensor([0.0, 0.0, -torch.sin(yaw / 2), torch.cos(yaw / 2)])
        action[sample, :, 18:42] = inverse_heading.repeat(60, 6)
        action[sample, :, 42:48] = (0.1 * time)[:, None]
        action[sample, :, 48:62] = (0.5 * time)[:, None]
    terms = g1_spatial_async_overlap_consistency_losses(
        action,
        torch.zeros(2, 62),
        torch.ones(2, 62),
        OrderedDict(V2_ACTION_GROUPS),
        mask,
        anchors,
        origins,
        1,
        reference_step_s=0.02,
    )
    torch.testing.assert_close(terms["overlap_steps_mean"], torch.tensor(40.0))
    assert terms["position_rmse_m"] < 1e-5
    assert terms["rotation_mean_deg"] < 1e-4
    assert terms["wrist_mae_rad"] < 1e-5
    assert terms["hand_joint_mae_rad"] < 1e-5


def test_v2_h70_overlap_snaps_float32_query_times_to_50_rows():
    """Float32 query metadata must not turn a 20-tick gap into 20+epsilon."""

    action = torch.zeros(2, 70, 62)
    action[..., 21:42:4] = 1.0  # identity xyzw for all six key bodies
    terms = g1_spatial_async_overlap_consistency_losses(
        action,
        torch.zeros(2, 62),
        torch.ones(2, 62),
        OrderedDict(V2_ACTION_GROUPS),
        torch.ones_like(action),
        torch.zeros(2, 3),
        torch.tensor([4.4, 4.8], dtype=torch.float32),
        1,
        reference_step_s=0.02,
    )
    torch.testing.assert_close(terms["overlap_steps_mean"], torch.tensor(50.0))


def test_residual_previous40_builds_hold_base_and_roundtrips_absolute_action():
    previous = torch.zeros(1, 40, 62)
    current_rotation = so3_exp_quat_xyzw(torch.tensor([[[0.0, 0.0, torch.pi / 2]] * 6]))
    previous_rotation = current_rotation[:, None].expand(-1, 40, -1, -1).clone()
    previous[..., 18:42] = previous_rotation.reshape(1, 40, 24)
    previous[..., :18] = torch.arange(40).view(1, 40, 1) / 100.0
    previous[..., 42:] = torch.arange(40).view(1, 40, 1) / 200.0
    valid = torch.cat((torch.ones(1, 35), torch.zeros(1, 5)), dim=1)

    base, canonical = build_receding_v2_residual_base(
        previous, valid, current_rotation, action_horizon=60
    )
    assert base.shape == (1, 60, 62)
    torch.testing.assert_close(base[:, :35], canonical[:, :35])
    torch.testing.assert_close(base[:, 35:], canonical[:, 34:35].expand(-1, 25, -1))

    target = base.clone()
    target[..., :18] += 0.07
    target[..., 42:] -= 0.11
    delta_rotation = so3_exp_quat_xyzw(torch.tensor([[[0.4, 0.0, 0.0]] * 6]))[:, None].expand(
        -1, 60, -1, -1
    )
    base_rotation = base[..., 18:42].reshape(1, 60, 6, 4)
    target_rotation = so3_right_compose_quat_xyzw(base_rotation, delta_rotation)
    target[..., 18:42] = target_rotation.reshape(1, 60, 24)

    residual = encode_receding_v2_action_residual(target, base)
    reconstructed = reconstruct_receding_v2_absolute_action(residual, base)
    torch.testing.assert_close(reconstructed[..., :18], target[..., :18])
    torch.testing.assert_close(reconstructed[..., 42:], target[..., 42:])
    reconstructed_rotation = reconstructed[..., 18:42].reshape(1, 60, 6, 4)
    target_rotation = target[..., 18:42].reshape(1, 60, 6, 4)
    torch.testing.assert_close(
        (reconstructed_rotation * target_rotation).sum(dim=-1).abs(),
        torch.ones(1, 60, 6),
        atol=1e-5,
        rtol=1e-5,
    )


def test_calibrated_previous_noise_stays_on_so3_and_residual_corrects_it():
    torch.manual_seed(7)
    clean = torch.zeros(2, 40, 62)
    clean[..., 21:42:4] = 1.0
    valid = torch.ones(2, 40)
    current_rotation = clean[:, 0, 18:42].reshape(2, 6, 4)
    noisy = add_calibrated_receding_v2_previous_noise(
        clean,
        valid,
        torch.ones(2, 62),
        torch.tensor([True, False]),
        position_std_m=0.01,
        position_clip_m=0.03,
        rotation_std_rad=0.04,
        rotation_clip_rad=0.09,
        wrist_std_rad=0.01,
        wrist_clip_rad=0.03,
        hand_joint_std_rad=0.02,
        hand_joint_clip_rad=0.06,
    )
    assert not torch.equal(noisy[0], clean[0])
    torch.testing.assert_close(noisy[1], clean[1])
    torch.testing.assert_close(
        noisy[..., 18:42].reshape(2, 40, 6, 4).norm(dim=-1),
        torch.ones(2, 40, 6),
        atol=1e-6,
        rtol=1e-6,
    )

    noisy_base, _ = build_receding_v2_residual_base(
        noisy, valid, current_rotation, action_horizon=60
    )
    clean_base, _ = build_receding_v2_residual_base(
        clean, valid, current_rotation, action_horizon=60
    )
    clean_target = clean_base.clone()
    clean_target[..., :18] += 0.02
    correction = encode_receding_v2_action_residual(clean_target, noisy_base)
    reconstructed = reconstruct_receding_v2_absolute_action(correction, noisy_base)
    torch.testing.assert_close(reconstructed, clean_target, atol=1e-5, rtol=1e-5)


def test_consistency_prioritizes_rows_that_survive_activation_latency():
    base = torch.zeros(2, 60, 62)
    base[..., 21:42:4] = 1.0
    mask = torch.ones_like(base)
    anchors = torch.zeros(2, 3)
    origins = torch.tensor([0.0, 0.4])

    early = base.clone()
    early[1, :20, :18] = 0.01
    late = base.clone()
    late[1, 20:40, :18] = 0.01

    def position_term(action):
        return g1_spatial_async_overlap_consistency_losses(
            action,
            torch.zeros(2, 62),
            torch.ones(2, 62),
            OrderedDict(V2_ACTION_GROUPS),
            mask,
            anchors,
            origins,
            1,
            reference_step_s=0.02,
            activation_step=20,
            pre_activation_weight=0.25,
        )["position_normalized_huber"]

    assert position_term(late) > 3.0 * position_term(early)


def test_rotation_velocity_consistency_uses_finite_so3_increment_error():
    action = torch.zeros(2, 60, 62)
    action[..., 21:42:4] = 1.0
    mask = torch.zeros_like(action)
    # Integer time gathering still requires the bracket's right endpoint to
    # be valid, even though its interpolation weight is zero.
    mask[0, 20:23, 18:42] = 1.0
    mask[1, 0:2, 18:42] = 1.0

    base = so3_exp_quat_xyzw(torch.tensor([0.2, -0.3, 0.4]))
    old_increment = so3_exp_quat_xyzw(torch.tensor([0.3, 0.0, 0.0]))
    new_increment = so3_exp_quat_xyzw(torch.tensor([0.0, 0.25, 0.0]))
    old_next = so3_right_compose_quat_xyzw(base, old_increment)
    new_next = so3_right_compose_quat_xyzw(base, new_increment)
    for keypoint in range(6):
        start = 18 + 4 * keypoint
        action[0, 20, start : start + 4] = base
        action[0, 21, start : start + 4] = old_next
        action[1, 0, start : start + 4] = base
        action[1, 1, start : start + 4] = new_next

    terms = g1_spatial_async_overlap_consistency_losses(
        action,
        torch.zeros(2, 62),
        torch.ones(2, 62),
        OrderedDict(V2_ACTION_GROUPS),
        mask,
        torch.zeros(2, 3),
        torch.tensor([0.0, 0.4]),
        1,
        reference_step_s=0.02,
        activation_step=20,
        pre_activation_weight=1.0,
    )
    expected = (
        so3_relative_log_xyzw(
            so3_right_relative_quat_xyzw(base, old_next),
            so3_right_relative_quat_xyzw(base, new_next),
        ).norm()
        / 0.02
    )
    torch.testing.assert_close(
        terms["rotation_velocity_rmse_rad_s"], expected, atol=1e-5, rtol=1e-5
    )
