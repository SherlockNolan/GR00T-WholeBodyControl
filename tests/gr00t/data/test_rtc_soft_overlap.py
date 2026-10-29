"""Fixed20/editable20/free20 and shared previous-plan corruption."""

from collections import OrderedDict
import importlib.util
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
package = types.ModuleType("gr00t.model")
package.__path__ = [str(ROOT / "gr00t/model")]
sys.modules.setdefault("gr00t.model", package)
from gr00t.model.modules.g1_spatial_rtc import (  # noqa: E402
    clamp_rtc_prefix,
    prepare_rtc_prefix,
    rtc_plan_continuity_terms,
)


GROUPS = OrderedDict(
    future_heading_xy_world_z_key_pos=18, future_heading_key_rot=24, extra_control_target=20
)


def fixture():
    a = torch.zeros(2, 60, 62)
    a[..., :18] = torch.arange(60)[None, :, None] * 0.002
    a[..., 21:42:4] = 1
    return a, dict(previous=a[:, :40].clone().requires_grad_(), valid=torch.ones(2, 40))


def terms(estimate, prepared, mask=None):
    return rtc_plan_continuity_terms(
        estimate,
        prepared,
        torch.ones_like(estimate) if mask is None else mask,
        torch.zeros(2, 62),
        torch.ones(2, 62),
        GROUPS,
        reference_step_s=0.02,
    )


def total(soft, seam):
    return sum(
        soft[k]
        for k in [
            "position_normalized_huber",
            "rotation_normalized_huber",
            "wrist_normalized_huber",
            "hand_joint_normalized_huber",
        ]
    ) + sum(
        seam[k]
        for k in [
            "position_velocity_normalized_huber",
            "position_acceleration_normalized_huber",
            "rotation_velocity_normalized_huber",
        ]
    )


def test_matching_moving_plan_does_not_force_stationarity():
    a, p = fixture()
    assert total(*terms(a, p)).abs() < 1e-5
    assert (a[:, 20, :18] - a[:, 19, :18]).abs().min() > 0


def test_jump_penalized_reference_and_fixed_prefix_detached_editable_not_clamped():
    a, p = fixture()
    a[:, 20:, :18] += 0.05
    a.requires_grad_()
    prefix, mask = prepare_rtc_prefix(p)
    estimate = clamp_rtc_prefix(a, prefix, mask)
    soft, seam = terms(estimate, p)
    assert seam["position_velocity_normalized_huber"] > 0
    assert seam["position_acceleration_normalized_huber"] > 0
    total(soft, seam).backward()
    assert torch.isfinite(a.grad).all()
    assert not a.grad[:, :20].count_nonzero()
    assert a.grad[:, 20:22].count_nonzero() > 0
    assert a.grad[:, 20:40].count_nonzero() > 0
    assert not a.grad[:, 40:].count_nonzero()
    assert p["previous"].grad is None
    assert torch.equal(estimate[:, 20:], a[:, 20:])


def test_rotation_switch_so3_gradient_finite():
    a, p = fixture()
    a[:, 20:, 20] = 0.1
    a[:, 20:, 21] = (1 - 0.1**2) ** 0.5
    a.requires_grad_()
    prefix, mask = prepare_rtc_prefix(p)
    soft, seam = terms(clamp_rtc_prefix(a, prefix, mask), p)
    assert seam["rotation_velocity_normalized_huber"] > 0
    total(soft, seam).backward()
    assert torch.isfinite(a.grad).all()
    assert a.grad[:, 20:, 18:42].count_nonzero() > 0
    assert not a.grad[:, :20].count_nonzero()


def test_bootstrap_and_tail_masks():
    a, p = fixture()
    a[:, 20:, :18] += 0.1
    p["valid"].zero_()
    assert total(*terms(a, p)) == 0
    p["valid"][:, :30] = 1
    mask = torch.ones_like(a)
    mask[:, 25:] = 0
    before = mask.clone()
    a.requires_grad_()
    total(*terms(a, p, mask)).backward()
    assert torch.equal(mask, before)
    assert not a.grad[:, 25:].count_nonzero()


def load_fixture(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_full40_prediction_injection_targets_unchanged():
    m = load_fixture("tests/gr00t/data/test_rtc_predicted_prefix.py", "rtc_cache_fixture")
    case = m.RTCPrefixTests()
    case.setUp()
    try:
        with patch.dict(
            os.environ, G1_SPATIAL_RTC_SOFT_OVERLAP="1", G1_SPATIAL_FEEDBACK_FRACTION="1"
        ):
            b = case.batch(1)
            before = {k: v.clone() for k, v in b.items()}
            m.LateFeedback(case.dataset, rtc_prefix_only=True).apply(b, 50000)
        expected = (torch.from_numpy(case.raw[1]) - b["g1_spatial_action_offset"][0, :62]) / b[
            "g1_spatial_action_scale"
        ][0, :62]
        torch.testing.assert_close(
            b["g1_spatial_previous_chunk_aligned_action"][0, :, :62], expected
        )
        for k in ["action", "g1_spatial_action_target", "state", "g1_spatial_v2_query_root_xyz"]:
            torch.testing.assert_close(b[k], before[k], rtol=0, atol=0)
    finally:
        case.doCleanups()


def head_fixture():
    m = load_fixture("workspace_ops/realdeploy_rtc20_20261021/test_rtc20.py", "rtc_head_fixture")
    head, inp, back = m.tiny_head(prefix_source="mixed_predicted")
    head.config.g1_spatial_rtc_soft_overlap = True
    for name, value in dict(
        position_tolerance_m=0.01,
        rotation_tolerance_rad=0.0349,
        wrist_tolerance_rad=0.03,
        hand_joint_tolerance_rad=0.10,
        position_velocity_tolerance_m_s=0.1,
        position_acceleration_tolerance_m_s2=1.0,
        rotation_velocity_tolerance_rad_s=0.35,
    ).items():
        setattr(head.config, "g1_spatial_consistency_" + name, value)
    return head, inp, back


def test_real_head81_tokens_original_parameters_losses_and_gradients():
    head, inp, back = head_fixture()
    keys = set(head.state_dict())
    head._g1_spatial_trainer_global_step = 50000
    inp["g1_spatial_consistency_pair_count"] = torch.tensor(1)
    inp["g1_spatial_query_anchor_xy_yaw"] = torch.zeros(2, 3)
    inp["g1_spatial_trajectory_origin_time_s"] = torch.tensor([0.0, 0.4])
    inp["g1_spatial_predicted_previous"] = torch.ones(2)
    captured = []
    handle = head.model.register_forward_pre_hook(
        lambda _, a, kw: captured.append(kw), with_kwargs=True
    )
    result = head(back, inp)
    handle.remove()
    result["loss"].backward()
    assert torch.isfinite(result["loss"])
    assert captured[0]["hidden_states"].shape[1] == 81
    assert set(head.state_dict()) == keys
    assert "loss/rtc/switch_weighted" in result["loss_metrics"]
    assert "loss/rtc/soft_overlap_weighted" in result["loss_metrics"]
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)


def test_corrupt_full40_once_then_split_same_plan_for_prefix_and_tokens():
    head, inp, _ = head_fixture()
    head.config.g1_spatial_previous_chunk_noise_probability = 1.0
    head.config.g1_spatial_previous_chunk_clean_prob = 0.0
    head.config.g1_spatial_previous_chunk_dropout_prob = 0.0
    head.config.g1_spatial_previous_position_noise_std_m = 0.03
    head.config.g1_spatial_previous_position_noise_clip_m = 0.09
    original = inp.g1_spatial_previous_chunk_aligned_action.clone()
    prepared = head._prepare_g1_previous_chunk_condition(inp, inp.state)
    assert prepared["noisy_samples"].all()
    assert not torch.equal(prepared["previous"][:, :20, :18], original[:, :20, :18])
    assert not torch.equal(prepared["previous"][:, 20:, :18], original[:, 20:, :18])
    prefix, _ = prepare_rtc_prefix(prepared)
    torch.testing.assert_close(prefix[:, :20], prepared["previous"][:, :20])
    captured = []
    handle = head.action_encoder.register_forward_pre_hook(
        lambda _, args: captured.append(args[0].clone())
    )
    tokens = head._encode_g1_previous_chunk_condition(prepared, inp.embodiment_id)
    handle.remove()
    assert tokens.shape[1] == 20
    torch.testing.assert_close(captured[0], prepared["previous"][:, 20:40])
    torch.testing.assert_close(inp.g1_spatial_previous_chunk_aligned_action, original)
    inp["g1_spatial_predicted_previous"] = torch.ones(2)
    predicted = head._prepare_g1_previous_chunk_condition(inp, inp.state)
    assert not predicted["noisy_samples"].any()
    torch.testing.assert_close(predicted["previous"], original)


def test_eval_no_synthetic_noise():
    head, inp, _ = head_fixture()
    head.eval()
    head.config.g1_spatial_previous_chunk_noise_probability = 1.0
    head.config.g1_spatial_previous_chunk_clean_prob = 0.0
    head.config.g1_spatial_previous_chunk_dropout_prob = 0.0
    p = head._prepare_g1_previous_chunk_condition(inp, inp.state)
    assert not p["noisy_samples"].any()
    torch.testing.assert_close(p["previous"], inp.g1_spatial_previous_chunk_aligned_action)


def test_condition_dropout_keeps_committed_rtc_and_continuity_reference():
    head, inp, back = head_fixture()
    head.config.g1_spatial_previous_chunk_noise_probability = 0.0
    head.config.g1_spatial_previous_chunk_clean_prob = 0.0
    head.config.g1_spatial_previous_chunk_dropout_prob = 1.0
    original = inp.g1_spatial_previous_chunk_aligned_action.clone()
    prepared = head._prepare_g1_previous_chunk_condition(inp, inp.state)
    assert prepared["dropped_samples"].all()
    assert prepared["valid"].all() and prepared["available"].all()
    assert not prepared["condition_valid"].any()
    tokens = head._encode_g1_previous_chunk_condition(prepared, inp.embodiment_id)
    assert tokens.shape[1] == 20 and not tokens.count_nonzero()
    prefix, mask = prepare_rtc_prefix(prepared)
    assert mask[:, :20].all() and not mask[:, 20:].any()
    torch.testing.assert_close(prefix[:, :20], original[:, :20])
    estimate = torch.cat((original, original[:, :20]), dim=1).detach().clone()
    estimate[:, 20:, :18] += 0.05
    estimate.requires_grad_()
    soft, seam = terms(clamp_rtc_prefix(estimate, prefix, mask), prepared)
    assert total(soft, seam) > 0
    total(soft, seam).backward()
    assert not estimate.grad[:, :20].count_nonzero()
    assert estimate.grad[:, 20:40].count_nonzero()
    inp["g1_spatial_predicted_previous"] = torch.zeros(2)
    inp["g1_spatial_predicted_previous_eligible"] = torch.ones(2)
    inp["g1_spatial_feedback_age_steps"] = torch.zeros(2)
    inp["g1_spatial_feedback_target_fraction"] = torch.tensor(0.10)
    result = head(back, inp)
    assert torch.isfinite(result["loss"])
    assert result["loss_metrics"]["metric/rtc/prefix_steps_mean"] == 20
    assert result["loss_metrics"]["metric/rtc/supervised_steps_mean"] == 40


def test_condition_dropout_preserves_real_bootstrap_without_inventing_prefix():
    head, inp, _ = head_fixture()
    head.config.g1_spatial_previous_chunk_noise_probability = 0.0
    head.config.g1_spatial_previous_chunk_clean_prob = 0.0
    head.config.g1_spatial_previous_chunk_dropout_prob = 1.0
    inp.g1_spatial_previous_chunk_valid_mask.zero_()
    inp.g1_spatial_previous_chunk_available.zero_()
    prepared = head._prepare_g1_previous_chunk_condition(inp, inp.state)
    _, mask = prepare_rtc_prefix(prepared)
    assert not mask.any()
    assert not head._encode_g1_previous_chunk_condition(prepared, inp.embodiment_id).count_nonzero()


def test_inference81_tokens_fixed20_and_editable20_remains_free():
    head, inp, back = head_fixture()
    head.eval()
    del inp["action"]
    tokens = []
    conditions = []
    h1 = head.model.register_forward_pre_hook(
        lambda _, a, kw: tokens.append(kw["hidden_states"].shape[1]), with_kwargs=True
    )
    h2 = head.action_encoder.register_forward_pre_hook(lambda _, a: conditions.append(a[0].clone()))
    out = head.get_action(back, inp)
    h1.remove()
    h2.remove()
    assert tokens == [81] * 3
    torch.testing.assert_close(
        conditions[0], inp.g1_spatial_previous_chunk_aligned_action[:, 20:40]
    )
    for x in conditions[1:]:
        torch.testing.assert_close(x[:, :20], inp.g1_spatial_previous_chunk_aligned_action[:, :20])
    torch.testing.assert_close(
        out.action_pred[:, :20, :18], inp.g1_spatial_previous_chunk_aligned_action[:, :20, :18]
    )
    assert not torch.equal(
        out.action_pred[:, 20:40], inp.g1_spatial_previous_chunk_aligned_action[:, 20:40]
    )
