"""Temporal objective invariants: moving targets, SO(3), causality and masks."""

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
from gr00t.model.modules.g1_spatial_rtc import clamp_rtc_prefix, prepare_rtc_prefix  # noqa: E402
from gr00t.model.modules.g1_spatial_temporal import (  # noqa: E402
    blend_prior,
    budget_temporal_loss,
    prior_weights,
    unified_temporal_loss,
)


def fixture():
    a = torch.zeros(2, 60, 62)
    t = torch.arange(60).float()[None, :, None]
    a[..., :18] = 0.002 * t + 0.00003 * t.square()
    a[..., 42:] = 0.005 * t
    a[..., 21:42:4] = 1
    p = dict(previous=a[:, :40].clone().requires_grad_(), valid=torch.ones(2, 40))
    return a, p


def objective(x, a, p, mask=None):
    prefix, fixed = prepare_rtc_prefix(p)
    return unified_temporal_loss(
        clamp_rtc_prefix(x, prefix, fixed),
        a,
        torch.ones_like(a) if mask is None else mask,
        fixed,
        torch.zeros(2, 62),
        torch.ones(2, 62),
    )[0]


def test_accelerating_motion_is_a_zero_loss_solution():
    a, p = fixture()
    assert objective(a, a, p) < 1e-8
    assert (a[:, 2:, :18] - 2 * a[:, 1:-1, :18] + a[:, :-2, :18]).abs().mean() > 0


def test_jitter_and_seam_have_editable_gradients_only():
    a, p = fixture()
    x = a.clone()
    x[:, 20:, :18] += torch.arange(40)[None, :, None].remainder(2) * 0.02
    x.requires_grad_()
    value = objective(x, a, p)
    assert value > 0
    value.backward()
    assert torch.isfinite(x.grad).all()
    assert not x.grad[:, :20].count_nonzero()
    assert x.grad[:, 20:22].count_nonzero() and x.grad[:, 40:].count_nonzero()
    assert p["previous"].grad is None


def test_tail_invalid_rows_and_stencils_do_not_leak():
    a, p = fixture()
    x = a.clone()
    x[:, 45:] += 10
    mask = torch.ones_like(a)
    mask[:, 45:] = 0
    assert objective(x, a, p, mask) < 1e-8


def test_antipodal_quaternions_are_equivalent_and_identity_gradient_finite():
    a, p = fixture()
    x = a.clone()
    x[..., 18:42] *= -1
    x.requires_grad_()
    value = objective(x, a, p)
    assert value < 1e-8
    value.backward()
    assert torch.isfinite(x.grad).all()


def test_bootstrap_and_soft_prior_are_not_a_hard_clamp():
    a, p = fixture()
    p["valid"].zero_()
    assert torch.equal(blend_prior(a, p, source=True), a)
    p["valid"].fill_(1)
    base = a.clone()
    base[..., :18] += 1
    bridge = blend_prior(base, p, source=True)
    assert torch.equal(bridge[:, :20], a[:, :20])
    assert torch.equal(bridge[:, 40:], base[:, 40:])
    assert not torch.equal(bridge[:, 20:39], a[:, 20:39])
    assert prior_weights(p, source=True)[:, 20:].max() == 0.5
    # Both train and inference invoke the same source bridge, with no GT input.
    assert torch.equal(blend_prior(base, p, source=True), bridge)


def test_noisy_editable_previous_never_changes_clean_supervision():
    a, p = fixture()
    p["previous"] = p["previous"].detach()
    p["previous"][:, 20:, :18] += 0.09 * torch.sin(torch.arange(20).float())[None, :, None]
    # Prefix is unchanged; with GT editable outputs there is no objective to
    # reproduce augmentation or cached prediction errors at ticks20..39.
    assert objective(a, a, p) < 1e-8
    x = a.clone()
    x[:, 25:35, :18] += 0.01
    clean_p = dict(previous=a[:, :40].clone(), valid=p["valid"])
    torch.testing.assert_close(objective(x, a, p), objective(x, a, clean_p), rtol=0, atol=0)


def test_committed_prefix_is_a_boundary_not_a_supervision_target():
    a, p = fixture()
    p["previous"] = p["previous"].detach()
    # Noise far from a boundary has no editable stencil and cannot leak into
    # the loss. Only the last two committed ticks can affect order1/2 seams.
    p["previous"][:, :18, :18] += 0.05
    assert objective(a, a, p) < 1e-8
    p["previous"][:, 19, :18] += 0.05
    assert objective(a, a, p) > 0


def test_temporal_budget_is_twenty_percent_of_total_and_keeps_gradients():
    primary = torch.tensor(0.026, requires_grad=True)
    temporal = torch.tensor(7.0, requires_grad=True)
    weighted, factor = budget_temporal_loss(primary, temporal, 0.005)
    assert float(weighted.detach() / (primary + weighted).detach()) <= 0.20000001
    torch.testing.assert_close(weighted.detach(), primary.detach() * 0.25)
    assert not factor.requires_grad
    (primary + weighted).backward()
    torch.testing.assert_close(primary.grad, torch.ones_like(primary))
    assert temporal.grad > 0


def test_temporal_budget_inactive_zero_and_uneven_ddp_reductions():
    primary = torch.tensor([0.0, 0.001, 0.01, 1.0])
    temporal = torch.tensor([1.0, 0.0, 0.01, 1.0])
    weighted, _ = budget_temporal_loss(primary, temporal, 0.005)
    assert (weighted <= 0.25 * primary + 1e-10).all()
    assert weighted[0] == 0 and weighted[1] == 0
    assert weighted[2] == temporal[2] * 0.005
    sizes = torch.tensor([27.0, 27.0, 26.0, 26.0, 26.0])
    p = torch.tensor([0.001, 0.1, 0.00001, 0.03, 0.0])
    t = torch.tensor([9.0, 0.1, 30.0, 2.0, 8.0])
    w, _ = budget_temporal_loss(p, t, 0.005)
    assert ((w * sizes).sum() / (sizes * (p + w)).sum()) <= 0.20000001


def test_temporal_budget_bound_across_loss_scales():
    generator = torch.Generator().manual_seed(527)
    primary = 10 ** torch.empty(1000).uniform_(-12, 4, generator=generator)
    temporal = 10 ** torch.empty(1000).uniform_(-12, 4, generator=generator)
    w, _ = budget_temporal_loss(primary, temporal, 0.005)
    assert torch.isfinite(w).all()
    assert (w / (primary + w) <= 0.20).all()


def test_clean_target_and_previous_are_detached_but_seam_can_recover():
    a, p = fixture()
    p["previous"] = p["previous"].detach().clone().requires_grad_()
    with torch.no_grad():
        p["previous"][:, 19, :18] += 0.05
    target = a.clone().requires_grad_()
    x = a.clone().requires_grad_()
    objective(x, target, p).backward()
    assert target.grad is None and p["previous"].grad is None
    assert not x.grad[:, :20].count_nonzero()
    assert x.grad[:, 20:22].count_nonzero()
    assert not x.grad[:, 22:].count_nonzero()


def test_state69_zero_extension_preserves_pretrained_conditioner():
    from gr00t.model.modules.g1_spatial_receding_v2_head import G1SpatialRecedingV2Conditioner

    old = G1SpatialRecedingV2Conditioner(27, 32, 16, max_history_length=1)
    new = G1SpatialRecedingV2Conditioner(69, 32, 16, max_history_length=1)
    weights = old.state_dict()
    weights["frame_projector.1.weight"] = torch.nn.functional.pad(
        weights["frame_projector.1.weight"], (0, 42)
    )
    new.load_state_dict(weights)
    base = torch.randn(3, 1, 27)
    extended = torch.cat((base, torch.randn(3, 1, 42) * 100), -1)
    torch.testing.assert_close(old(base), new(extended), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("cross_query", [False, True])
@pytest.mark.parametrize("temporal_weight", [0.01, 1e6])
@pytest.mark.parametrize("previous_mode", ["clean", "noisy", "dropout", "predicted"])
@pytest.mark.parametrize("state_history", [1, 3])
@pytest.mark.parametrize("state_width", [69, 85])
def test_real_head_unified_forward_backward_and_inference(
    temporal_weight, previous_mode, state_history, state_width, cross_query
):
    import importlib.util

    torch.manual_seed(527)
    spec = importlib.util.spec_from_file_location(
        "rtc_fixture", ROOT / "workspace_ops/realdeploy_rtc20_20261021/test_rtc20.py"
    )
    fixture_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture_module)
    old, inp, backbone = fixture_module.tiny_head()
    cfg = old.config
    cfg.g1_spatial_state_measured_sixpoint_pose = True
    cfg.g1_spatial_condition_dim = cfg.g1_spatial_condition_state_end = state_width
    cfg.g1_spatial_state_body_joint_angles = state_width == 85
    cfg.max_state_dim = max(cfg.max_state_dim, state_width)
    cfg.state_history_length = state_history
    cfg.g1_spatial_rtc_soft_overlap = True
    cfg.g1_spatial_rtc_action_prior = True
    cfg.g1_spatial_unified_temporal_consistency = True
    cfg.g1_spatial_unified_temporal_cross_query = cross_query
    cfg.g1_spatial_unified_temporal_loss_weight = temporal_weight
    cfg.g1_spatial_physics_loss_weight = 0
    # This assertion checks the state69 gradient path. Randomly dropping both
    # state rows would legitimately make that path's gradient zero.
    cfg.state_dropout_prob = 0.0
    cfg.g1_spatial_rtc_training_prefix_source = "mixed_predicted"
    cfg.g1_spatial_previous_chunk_noise_probability = float(previous_mode in ["noisy", "predicted"])
    cfg.g1_spatial_previous_chunk_clean_prob = float(previous_mode == "clean")
    cfg.g1_spatial_previous_chunk_dropout_prob = float(previous_mode == "dropout")
    cfg.g1_spatial_previous_position_noise_std_m = 0.03
    cfg.g1_spatial_previous_position_noise_clip_m = 0.09
    head = type(old)(cfg)
    head._g1_spatial_trainer_global_step = 50000
    if cross_query:
        inp["g1_spatial_consistency_pair_count"] = torch.tensor(1)
        inp["g1_spatial_query_anchor_xy_yaw"] = torch.tensor([[1.0, 2.0, 0.3], [0.9, 2.1, -0.2]])
        inp["g1_spatial_trajectory_origin_time_s"] = torch.tensor([0.0, 0.4])
    inp.state = torch.cat((inp.state, torch.randn(2, 1, 42)), -1)
    if state_width == 85:
        inp.state = torch.cat((inp.state[..., :20], inp.state[..., 27:], torch.randn(2, 1, 23)), -1)
    inp.state = inp.state.repeat(1, state_history, 1)
    inp["g1_spatial_predicted_previous"] = torch.full((2,), float(previous_mode == "predicted"))
    inp["g1_spatial_predicted_previous_eligible"] = torch.ones(2)
    inp["g1_spatial_feedback_age_steps"] = torch.zeros(2)
    inp["g1_spatial_feedback_target_fraction"] = torch.tensor(0.10)
    original_action = inp.action.clone()
    original_target = inp.g1_spatial_action_target.clone()
    original_previous = inp.g1_spatial_previous_chunk_aligned_action.clone()
    head.train()
    out = head(backbone, inp)
    assert torch.isfinite(out["loss"])
    assert "loss/temporal_consistency" in out["loss_metrics"]
    assert out["loss_metrics"]["metric/temporal/actual_total_fraction"] <= 0.20000001
    if temporal_weight == 1e6:
        assert out["loss_metrics"]["metric/temporal/budget_scale"] < 1
        assert (
            out["loss_metrics"]["loss/temporal_consistency_raw_weighted"]
            > out["loss_metrics"]["loss/temporal_consistency_weighted"]
        )
    assert out["loss_metrics"]["metric/previous/noisy_fraction"] == float(previous_mode == "noisy")
    assert out["loss_metrics"]["metric/previous/dropout_fraction"] == float(
        previous_mode == "dropout"
    )
    torch.testing.assert_close(inp.action, original_action, rtol=0, atol=0)
    torch.testing.assert_close(inp.g1_spatial_action_target, original_target, rtol=0, atol=0)
    torch.testing.assert_close(
        inp.g1_spatial_previous_chunk_aligned_action, original_previous, rtol=0, atol=0
    )
    metrics = out["loss_metrics"]
    if cross_query:
        assert metrics["loss/temporal/cross_query_weighted"] > 0
        assert metrics["loss/temporal/within_query_weighted"] > 0
        torch.testing.assert_close(
            metrics["loss/temporal/cross_query_weighted"]
            + metrics["loss/temporal/within_query_weighted"],
            metrics["loss/temporal_consistency_weighted"],
        )
        assert metrics["loss/consistency/raw_weighted"] >= metrics["loss/consistency/weighted"]
        torch.testing.assert_close(
            metrics["loss/consistency/weighted"], metrics["loss/temporal/cross_query_weighted"]
        )
        torch.testing.assert_close(
            out["loss"].detach(),
            metrics["diagnostic/primary_before_temporal"]
            + metrics["loss/temporal_consistency_weighted"],
        )
    else:
        assert not any(k.startswith("loss/consistency/") for k in metrics)
    out["loss"].backward()
    grad = head.g1_spatial_conditioner.frame_projector[1].weight.grad
    assert torch.isfinite(grad).all() and grad[:, 27:].count_nonzero() > 0
    head.eval()
    del inp["action"]
    result = head.get_action(backbone, inp).action_pred
    assert torch.isfinite(result).all()
    expected = inp.g1_spatial_previous_chunk_aligned_action[:, :20]
    torch.testing.assert_close(result[:, :20, :18], expected[..., :18], atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(result[:, :20, 42:], expected[..., 42:], atol=2e-6, rtol=2e-6)
    dot = (
        (result[:, :20, 18:42].reshape(2, 20, 6, 4) * expected[..., 18:42].reshape(2, 20, 6, 4))
        .sum(-1)
        .abs()
    )
    torch.testing.assert_close(dot, torch.ones_like(dot), atol=2e-6, rtol=2e-6)


def test_measured_pose_reanchor_preserves_world_and_noisy_pelvis_geometry():
    from gr00t.data.state_action.g1_measured_sixpoint import (
        measured_sixpoint_in_anchor,
        reanchor_sixpoint,
    )
    from gr00t.data.state_action.g1_state_noise import DEFAULTS, augment_ground_state27
    import numpy as np
    from scipy.spatial.transform import Rotation

    world = np.arange(18).reshape(1, 6, 3).astype(float) / 10
    root = Rotation.from_euler("z", [0.8]).as_quat().reshape(1, 4)
    local = np.tile([0, 0, 0, 1], (1, 6, 1))
    anchor = np.array([[2.0, -1.0, 0.0]])
    p, q = measured_sixpoint_in_anchor(world, local, root, anchor, np.array([-0.4]))
    pp, qq = reanchor_sixpoint(p, q, anchor, np.array([-0.4]), np.zeros(3), 0.8)
    expected, eq = measured_sixpoint_in_anchor(
        world, local, root, np.zeros((1, 3)), np.array([0.8])
    )
    np.testing.assert_allclose(pp, expected, atol=2e-6)
    np.testing.assert_allclose(qq, eq, atol=2e-6)
    state = dict(
        wrist_pos=np.zeros((1, 6), np.float32),
        hand_joint_pos=np.zeros((1, 14), np.float32),
        pelvis_heading_xy_world_z_pos=p[:, :3],
        pelvis_heading_rot=q[:, :4],
        measured_key_pos=p,
        measured_key_rot=q,
    )
    noisy = augment_ground_state27(
        state, {**DEFAULTS, "probability": 1}, training=True, rng=np.random.default_rng(42)
    )
    np.testing.assert_allclose(
        noisy["measured_key_pos"][:, :3], noisy["pelvis_heading_xy_world_z_pos"], atol=1e-6
    )
    np.testing.assert_allclose(
        noisy["measured_key_rot"][:, :4], noisy["pelvis_heading_rot"], atol=1e-6
    )


def test_derivative_only_ignores_constant_pose_bias_and_keeps_finite_gradients():
    target = torch.zeros(1, 60, 62)
    target[..., 21:42:4] = 1
    estimate = target.clone()
    estimate[..., :18] += 0.07
    estimate[..., 42:] += 0.12
    estimate[..., 18:42] = torch.tensor([0.0, 0.0, 0.1, (1 - 0.1**2) ** 0.5] * 6)
    estimate.requires_grad_()
    args = (
        estimate,
        target,
        torch.ones_like(target),
        torch.zeros(1, 60, dtype=torch.bool),
        torch.zeros(1, 62),
        torch.ones(1, 62),
    )
    original, _ = unified_temporal_loss(*args)
    derivative, diagnostics = unified_temporal_loss(*args, orders=(1, 2))
    assert original > 0 and derivative < 1e-8
    assert len(diagnostics) == 8 and not any(k.endswith("order0") for k in diagnostics)
    derivative.backward()
    assert torch.isfinite(estimate.grad).all()


def test_derivative_only_tracks_teacher_motion_and_preserves_retained_weights():
    target = torch.zeros(1, 60, 62)
    target[..., 21:42:4] = 1
    t = torch.arange(60) * 0.02
    target[..., :18] = 0.2 * t[None, :, None].square()
    target.requires_grad_()
    estimate = target.detach().clone()
    estimate[..., :18] = 0
    estimate.requires_grad_()
    args = (
        estimate,
        target,
        torch.ones_like(target),
        torch.zeros(1, 60, dtype=torch.bool),
        torch.zeros(1, 62),
        torch.ones(1, 62),
    )
    _, old_diagnostics = unified_temporal_loss(*args)
    value, diagnostics = unified_temporal_loss(*args, orders=(1, 2))
    expected = sum(v for k, v in old_diagnostics.items() if not k.endswith("order0")) / 12
    torch.testing.assert_close(value.detach(), expected)
    assert diagnostics["diagnostic/temporal/position_order1"] > 0
    assert diagnostics["diagnostic/temporal/position_order2"] > 0
    value.backward()
    assert target.grad is None
    assert estimate.grad[:, :20, :18].abs().sum() > 0
    assert torch.isfinite(estimate.grad).all()
