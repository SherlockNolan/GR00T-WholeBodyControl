from collections import OrderedDict

import pytest
import torch

from gr00t.model.modules.g1_spatial_receding_v2_head import (
    G1SpatialRecedingV2ActionDecoder,
    V2_ACTION_GROUPS,
    g1_spatial_receding_v2_physics_losses,
    parse_receding_v2_action_groups,
)
from gr00t.model.modules.g1_spatial_ref_head import (
    g1_spatial_async_overlap_consistency_losses,
)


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
    baseline = g1_spatial_receding_v2_physics_losses(
        action, OrderedDict(V2_ACTION_GROUPS), mask
    )
    corrupted = action.clone()
    corrupted[:, 50:, 0] = 1e5
    compared = g1_spatial_receding_v2_physics_losses(
        corrupted, OrderedDict(V2_ACTION_GROUPS), mask
    )
    assert baseline["temporal_accel"] > 0
    torch.testing.assert_close(baseline["temporal_accel"], compared["temporal_accel"])
    torch.testing.assert_close(baseline["quat_unit"], torch.zeros(()))


def test_v2_overlap_aligns_40_rows_by_world_time_and_query_frame():
    action = torch.zeros(2, 60, 62)
    mask = torch.ones_like(action)
    anchors = torch.tensor([[0.0, 0.0, 0.0], [0.7, -0.2, 0.4]])
    origins = torch.tensor([0.0, 0.4])
    points = torch.tensor(
        [[0.0, 0.0, 0.8], [0.1, 0.1, 0.9], [0.1, -0.1, 0.9],
         [-0.1, 0.1, 0.1], [-0.1, -0.1, 0.1], [0.0, 0.0, 1.1]]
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
