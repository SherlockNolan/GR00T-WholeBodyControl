"""No-RTC previous40 conditioning, mutually-exclusive mixture and shared budget."""

import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
package = types.ModuleType("gr00t.model")
package.__path__ = [str(ROOT / "gr00t/model")]
sys.modules.setdefault("gr00t.model", package)


def fixture():
    spec = importlib.util.spec_from_file_location(
        "old_rtc_fixture", ROOT / "workspace_ops/realdeploy_rtc20_20261021/test_rtc20.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    old, inp, backbone = module.tiny_head(rtc=False)
    cfg = old.config
    cfg.g1_spatial_condition_dim = cfg.g1_spatial_condition_state_end = cfg.max_state_dim = 85
    cfg.state_history_length = 3
    cfg.g1_spatial_state_measured_sixpoint_pose = cfg.g1_spatial_state_body_joint_angles = True
    cfg.g1_spatial_rtc_action_prior = cfg.g1_spatial_rtc_soft_overlap = False
    cfg.g1_spatial_unified_temporal_consistency = cfg.g1_spatial_unified_temporal_cross_query = True
    cfg.g1_spatial_unified_temporal_loss_weight = 0.00504118762977
    cfg.g1_spatial_unified_temporal_max_total_fraction = 0.2
    cfg.g1_spatial_unified_temporal_derivatives_only = True
    cfg.g1_spatial_physics_loss_weight = 0
    cfg.g1_spatial_previous_noise_anchor = True
    cfg.g1_spatial_consistency_position_loss_weight = 0.01
    cfg.g1_spatial_consistency_rotation_loss_weight = 0.01
    cfg.g1_spatial_consistency_wrist_loss_weight = 0.01
    cfg.g1_spatial_consistency_hand_joint_loss_weight = 0.005
    cfg.g1_spatial_previous_chunk_dropout_prob = 1 / 9
    cfg.g1_spatial_previous_chunk_noise_probability = 3 / 9
    cfg.g1_spatial_previous_chunk_clean_prob = 5 / 9
    cfg.g1_spatial_previous_position_noise_std_m = 0.03
    cfg.g1_spatial_previous_position_noise_clip_m = 0.09
    cfg.g1_spatial_previous_rotation_noise_std_rad = 0.075
    cfg.g1_spatial_previous_rotation_noise_clip_rad = 0.225
    cfg.state_dropout_prob = 0
    head = type(old)(cfg)
    head._g1_spatial_trainer_global_step = 50000
    inp["state"] = torch.randn(2, 3, 85)
    q = inp.state[..., 38:62].reshape(2, 3, 6, 4)
    inp["state"][..., 38:62] = (q / q.norm(dim=-1, keepdim=True)).flatten(-2)
    inp["g1_spatial_state_offset"] = torch.zeros(2, 85)
    inp["g1_spatial_state_scale"] = torch.ones(2, 85)
    inp["g1_spatial_state_width"] = torch.full((2,), 85, dtype=torch.long)
    inp["g1_spatial_v2_query_root_xyz"] = torch.tensor([[1.0, 2.0, 0.0], [0.9, 2.1, 0.0]])
    inp["g1_spatial_v2_query_root_heading_yaw"] = torch.tensor([0.3, -0.2])
    inp["g1_spatial_consistency_pair_count"] = torch.tensor(1)
    inp["g1_spatial_query_anchor_xy_yaw"] = torch.tensor([[1.0, 2.0, 0.3], [0.9, 2.1, -0.2]])
    inp["g1_spatial_trajectory_origin_time_s"] = torch.tensor([0.0, 0.4])
    return head, inp, backbone


def test_previous40_tokens_full60_supervision_and_real_gradients():
    torch.manual_seed(23)
    head, inp, backbone = fixture()
    clean_action = inp.action.clone()
    clean_target = inp.g1_spatial_action_target.clone()
    clean_previous = inp.g1_spatial_previous_chunk_aligned_action.clone()
    inp["g1_spatial_predicted_previous"] = torch.ones(2)
    head.train()
    prepared = head._prepare_g1_previous_chunk_condition(inp, inp.state)
    features = head._encode_g1_previous_chunk_condition(prepared, inp.embodiment_id)
    assert features.shape[:2] == (2, 40)
    assert not prepared["noisy_samples"].any() and not prepared["dropped_samples"].any()
    result = head(backbone, inp)
    m = result["loss_metrics"]
    assert not any(k.startswith("diagnostic/temporal/") and k.endswith("order0") for k in m)
    assert m["loss/consistency/position_weighted"] > 0
    assert m["loss/consistency/rotation_weighted"] > 0
    assert m["loss/consistency/wrist_weighted"] > 0
    assert m["loss/consistency/hand_joint_weighted"] > 0
    assert "metric/rtc/prefix_steps_mean" not in m
    assert m["metric/previous/condition_token_count"] == 40
    assert m["metric/temporal/actual_total_fraction"] <= 0.2
    assert (
        m["loss/temporal/cross_query_weighted"] > 0 and m["loss/temporal/within_query_weighted"] > 0
    )
    torch.testing.assert_close(
        m["loss/temporal_consistency_weighted"],
        m["loss/temporal/cross_query_weighted"] + m["loss/temporal/within_query_weighted"],
    )
    result["loss"].backward()
    assert head.g1_spatial_previous_chunk_segment_embedding.grad.abs().sum() > 0
    assert torch.isfinite(head.g1_spatial_conditioner.frame_projector[1].weight.grad).all()
    torch.testing.assert_close(inp.action, clean_action, rtol=0, atol=0)
    torch.testing.assert_close(inp.g1_spatial_action_target, clean_target, rtol=0, atol=0)
    torch.testing.assert_close(
        inp.g1_spatial_previous_chunk_aligned_action, clean_previous, rtol=0, atol=0
    )
    head.eval()
    del inp["action"]
    pred = head.get_action(backbone, inp).action_pred
    assert torch.isfinite(pred).all()
    assert not torch.equal(pred[:, :20, :18], clean_previous[:, :20, :18])
    torch.testing.assert_close(
        pred[..., 18:42].reshape(2, 60, 6, 4).norm(dim=-1),
        torch.ones(2, 60, 6),
        atol=2e-5,
        rtol=2e-5,
    )


def test_requested_mixture_is_pairwise_disjoint_and_quaternion_safe():
    torch.manual_seed(11)
    head, inp, _ = fixture()
    n = 5000
    for key, value in list(inp.items()):
        if torch.is_tensor(value) and value.ndim and value.shape[0] == 2:
            inp[key] = value[:1].repeat(n * 2, *([1] * (value.ndim - 1)))
    inp["g1_spatial_consistency_pair_count"] = torch.tensor(n)
    flags = torch.zeros(n)
    flags[: n // 10] = 1
    inp["g1_spatial_predicted_previous"] = flags.repeat(2)
    previous = inp.g1_spatial_previous_chunk_aligned_action.clone()
    head.train()
    p = head._prepare_g1_previous_chunk_condition(inp, inp.state)
    noisy = p["noisy_samples"]
    drop = p["dropped_samples"]
    pred = flags.repeat(2).bool()
    clean = ~(noisy | drop | pred)
    assert not (noisy & drop).any() and not (pred & (noisy | drop)).any()
    assert torch.equal(noisy[:n], noisy[n:]) and torch.equal(drop[:n], drop[n:])
    for mask, target in [(pred, 0.1), (drop, 0.1), (noisy, 0.3), (clean, 0.5)]:
        assert abs(float(mask.float().mean()) - target) < 0.02
    torch.testing.assert_close(
        p["previous"][pred | clean], previous[pred | clean], atol=2e-7, rtol=2e-7
    )
    assert not p["valid"][drop].any() and not p["available"][drop].any()
    quats = p["previous"][noisy, :, 18:42].reshape(-1, 6, 4)
    torch.testing.assert_close(
        quats.norm(dim=-1), torch.ones(quats.shape[:-1]), atol=2e-5, rtol=2e-5
    )
    assert (p["previous"][noisy, :, :18] - previous[noisy, :, :18]).abs().max() <= 0.090001


@pytest.mark.parametrize("nontrivial_affine", [False, True])
def test_noisy_previous_sets_its_own_query_anchor_preserving_world_teacher_and_history(
    nontrivial_affine,
):
    from gr00t.data.self_forcing_anchor import prepare_noisy_previous_anchor, reexpress_action
    import numpy as np

    torch.manual_seed(731)
    head, inp, _ = fixture()
    if nontrivial_affine:
        action_offset = torch.linspace(-0.2, 0.2, 62).repeat(2, 1)
        action_scale = torch.linspace(0.1, 1.3, 62).repeat(2, 1)
        action_offset[:, 18:42] = 0
        action_scale[:, 18:42] = 1
        inp["action"] = (inp["action"] - action_offset[:, None]) / action_scale[:, None]
        inp["g1_spatial_previous_chunk_aligned_action"] = (
            inp["g1_spatial_previous_chunk_aligned_action"] - action_offset[:, None]
        ) / action_scale[:, None]
        inp["g1_spatial_action_offset"] = action_offset
        inp["g1_spatial_action_scale"] = action_scale
        state_offset = torch.linspace(-0.3, 0.3, 85).repeat(2, 1)
        state_scale = torch.linspace(0.2, 1.4, 85).repeat(2, 1)
        state_offset[:, 38:62] = 0
        state_scale[:, 38:62] = 1
        inp["state"] = (inp["state"] - state_offset[:, None]) / state_scale[:, None]
        inp["g1_spatial_state_offset"] = state_offset
        inp["g1_spatial_state_scale"] = state_scale
    head.config.g1_spatial_previous_chunk_dropout_prob = 0
    head.config.g1_spatial_previous_chunk_noise_probability = 1
    head.config.g1_spatial_previous_chunk_clean_prob = 0
    head.train()
    original = {k: v.clone() for k, v in inp.items() if torch.is_tensor(v)}
    p = head._prepare_g1_previous_chunk_condition(inp, inp.state)
    result = prepare_noisy_previous_anchor(inp, p)
    assert result["g1_spatial_previous_anchor_source"].tolist() == [1, 1]
    assert not torch.equal(
        result["g1_spatial_query_anchor_xy_yaw"], inp["g1_spatial_query_anchor_xy_yaw"]
    )
    # Aligned previous[0] is the current query clock, not the far tail of previous40.
    first = (
        result["g1_spatial_previous_chunk_aligned_action"][:, 0] * inp["g1_spatial_action_scale"]
        + inp["g1_spatial_action_offset"]
    )
    torch.testing.assert_close(first[:, :2], torch.zeros(2, 2), atol=2e-6, rtol=0)
    x, y, z, w = first[:, 18:22].unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    torch.testing.assert_close(yaw, torch.zeros_like(yaw), atol=2e-6, rtol=0)
    assert not result["g1_spatial_v2_query_root_xyz"][:, 2].any()
    for i in range(2):
        old_root = inp["g1_spatial_v2_query_root_xyz"][i].numpy()
        old_yaw = float(inp["g1_spatial_v2_query_root_heading_yaw"][i])
        new_root = result["g1_spatial_v2_query_root_xyz"][i].numpy()
        new_yaw = float(result["g1_spatial_v2_query_root_heading_yaw"][i])
        for before, after in [
            (inp["g1_spatial_action_target"][i], result["g1_spatial_action_target"][i]),
            (
                p["previous"][i] * inp["g1_spatial_action_scale"][i]
                + inp["g1_spatial_action_offset"][i],
                result["g1_spatial_previous_chunk_aligned_action"][i]
                * inp["g1_spatial_action_scale"][i]
                + inp["g1_spatial_action_offset"][i],
            ),
        ]:
            old_world = reexpress_action(before.detach().numpy(), old_root, old_yaw, np.zeros(3), 0)
            new_world = reexpress_action(after.detach().numpy(), new_root, new_yaw, np.zeros(3), 0)
            np.testing.assert_allclose(old_world[:, :18], new_world[:, :18], atol=2e-6)
            dots = (
                old_world[:, 18:42].reshape(-1, 6, 4) * new_world[:, 18:42].reshape(-1, 6, 4)
            ).sum(-1)
            np.testing.assert_allclose(abs(dots), 1, atol=2e-6)
        before_state = (
            inp.state[i] * inp["g1_spatial_state_scale"][i] + inp["g1_spatial_state_offset"][i]
        )
        before = np.concatenate((before_state[:, 20:62].numpy(), np.zeros((3, 20))), -1)
        after_state = (
            result["state"][i] * inp["g1_spatial_state_scale"][i]
            + inp["g1_spatial_state_offset"][i]
        )
        after = np.concatenate((after_state[:, 20:62].numpy(), np.zeros((3, 20))), -1)
        old_world = reexpress_action(before, old_root, old_yaw, np.zeros(3), 0)
        new_world = reexpress_action(after, new_root, new_yaw, np.zeros(3), 0)
        np.testing.assert_allclose(old_world[:, :18], new_world[:, :18], atol=2e-6)
        np.testing.assert_allclose(
            abs(
                (old_world[:, 18:42].reshape(-1, 6, 4) * new_world[:, 18:42].reshape(-1, 6, 4)).sum(
                    -1
                )
            ),
            1,
            atol=2e-6,
        )
    torch.testing.assert_close(result["state"][..., :20], inp.state[..., :20], atol=0, rtol=0)
    torch.testing.assert_close(result["state"][..., 62:85], inp.state[..., 62:85], atol=0, rtol=0)
    for key, value in original.items():
        torch.testing.assert_close(inp[key], value, atol=0, rtol=0)


def test_dropout_uses_gt_anchor_and_model_branch_is_not_reanchored_or_augmented():
    head, inp, _ = fixture()
    head.train()
    head.config.g1_spatial_previous_chunk_dropout_prob = 1
    head.config.g1_spatial_previous_chunk_noise_probability = 0
    head.config.g1_spatial_previous_chunk_clean_prob = 0
    original = {k: v.clone() for k, v in inp.items() if torch.is_tensor(v)}
    dropped = head.prepare_previous_training_anchors(inp)
    assert dropped["g1_spatial_previous_anchor_source"].tolist() == [0, 0]
    assert not dropped["g1_spatial_previous_chunk_valid_mask"].any()
    for key in [
        "state",
        "action",
        "g1_spatial_action_target",
        "g1_spatial_v2_query_root_xyz",
        "g1_spatial_v2_query_root_heading_yaw",
        "g1_spatial_query_anchor_xy_yaw",
    ]:
        torch.testing.assert_close(dropped[key], original[key], atol=0, rtol=0)
    inp["g1_spatial_predicted_previous"] = torch.ones(2)
    model = head.prepare_previous_training_anchors(inp)
    assert model["g1_spatial_previous_anchor_source"].tolist() == [2, 2]
    assert model["g1_spatial_previous_chunk_valid_mask"].all()
    assert not model["g1_spatial_previous_noisy_samples"].any()
    assert not model["g1_spatial_previous_dropped_samples"].any()
    for key in ["state", "action", "g1_spatial_action_target", "g1_spatial_query_anchor_xy_yaw"]:
        torch.testing.assert_close(model[key], original[key], atol=0, rtol=0)


def test_real_head_noise_anchor_path_preserves_inputs_and_does_not_redraw_augmentation():
    head, inp, backbone = fixture()
    head.train()
    head.config.g1_spatial_previous_chunk_dropout_prob = 0
    head.config.g1_spatial_previous_chunk_noise_probability = 1
    head.config.g1_spatial_previous_chunk_clean_prob = 0
    original = {k: v.clone() for k, v in inp.items() if torch.is_tensor(v)}
    prepared = head.prepare_previous_training_anchors(inp)
    again = head.prepare_previous_training_anchors(prepared)
    assert again is prepared
    out = head(backbone, prepared)
    assert torch.isfinite(out["loss"])
    assert out["loss_metrics"]["metric/previous/noisy_reference_anchor_fraction"] == 1
    assert out["loss_metrics"]["metric/previous/dropout_non_gt_anchor_fraction"] == 0
    assert out["loss_metrics"]["metric/temporal/actual_total_fraction"] <= 0.2
    assert out["loss_metrics"]["loss/consistency/position_weighted"] > 0
    out["loss"].backward()
    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    for key, value in original.items():
        torch.testing.assert_close(inp[key], value, atol=0, rtol=0)
