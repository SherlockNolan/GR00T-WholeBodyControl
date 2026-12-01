"""Boundary gradients, detached targets, SO3 invariance and unified loss budget."""

from importlib.resources import files
import json
from types import SimpleNamespace

import pytest
import torch

from g1_reference_spatial.so3 import so3_exp_quat_xyzw
from g1_reference_spatial.trajectory_supervision import (
    reference_derivative_losses,
    temporal_supervision_loss,
)


def config(**overrides):
    values = json.loads(files("g1_reference_spatial").joinpath("rtc_native_config.json").read_text())
    values.update(overrides)
    return SimpleNamespace(**values)


def trajectory():
    value = torch.zeros(1, 45, 62)
    t = torch.arange(45) * 0.02
    value[..., :18] = (t.square()[:, None] * torch.arange(1, 19)[None] * 0.01)[None]
    q = so3_exp_quat_xyzw(torch.stack((t * 0.1, t.square() * 0.05, torch.sin(t) * 0.2), -1))
    value[..., 18:42] = q[:, None].expand(-1, 6, -1).reshape(1, 45, 24)
    return value


def masks():
    action = torch.ones(1, 45, 62)
    action[:, :15] = 0
    rtc = torch.zeros(1, 45, dtype=torch.bool)
    rtc[:, :15] = True
    return action, rtc


def test_matching_moving_reference_has_zero_derivative_error_including_seam():
    reference = trajectory()
    action, rtc = masks()
    terms, metrics = reference_derivative_losses(reference, reference, action, rtc, config=config())
    for name in (
        "position_velocity",
        "position_acceleration",
        "rotation_velocity",
        "rotation_acceleration",
    ):
        assert terms[name].abs() < 1e-8
    assert terms["self_acceleration"] > 0
    assert metrics["velocity_scored_ticks"] == 30
    assert metrics["acceleration_scored_ticks"] == 30
    assert metrics["seam_velocity_valid"] == 1
    assert metrics["seam_acceleration_valid"] == 1
    assert metrics["second_generated_acceleration_valid"] == 1


def test_generated_tick15_gets_velocity_and_acceleration_gradients_with_fixed_rtc():
    reference = trajectory().requires_grad_()
    estimate = reference.detach().clone()
    estimate[0, 15, 0] += 0.02
    estimate.requires_grad_()
    action, rtc = masks()
    terms, _ = reference_derivative_losses(estimate, reference, action, rtc, config=config())
    # One point is perturbed. There are30scored ticks ×6points, including
    # velocity14→15 and accelerations13/14→15,14/15→16,15/16→17.
    torch.testing.assert_close(terms["position_velocity"], torch.tensor(19 / 180))
    torch.testing.assert_close(
        terms["position_acceleration"], torch.tensor(198.5 / 180), atol=2e-5, rtol=1e-5
    )
    (terms["position_velocity"] + terms["position_acceleration"]).backward()
    assert estimate.grad[0, 15, 0].abs() > 0
    assert estimate.grad[:, :15].count_nonzero() == 0
    assert reference.grad is None


def test_rotation_seam_gradients_and_quaternion_sign_equivalence():
    reference = trajectory()
    estimate = reference.clone()
    estimate[0, 15, 18:22] = so3_exp_quat_xyzw(torch.tensor([0.1, 0.02, -0.03]))
    estimate.requires_grad_()
    action, rtc = masks()
    terms, _ = reference_derivative_losses(estimate, reference, action, rtc, config=config())
    (terms["rotation_velocity"] + terms["rotation_acceleration"]).backward()
    assert torch.isfinite(estimate.grad).all()
    assert estimate.grad[0, 15, 18:22].abs().sum() > 0
    assert estimate.grad[:, :15].count_nonzero() == 0
    flipped = reference.clone()
    flipped[:, ::2, 18:42] *= -1
    same, _ = reference_derivative_losses(flipped, reference, action, rtc, config=config())
    assert same["rotation_velocity"] < 1e-5
    assert same["rotation_acceleration"] < 1e-4


def test_cold_start_or_missing_prefix_does_not_invent_boundary_context():
    reference = trajectory()
    action, rtc = masks()
    rtc.zero_()
    _, metrics = reference_derivative_losses(reference, reference, action, rtc, config=config())
    assert metrics["velocity_scored_ticks"] == 29
    assert metrics["acceleration_scored_ticks"] == 28
    assert metrics["seam_velocity_valid"] == 0
    assert metrics["seam_acceleration_valid"] == 0


def test_holes_and_zero_loss_rank_fillers_are_not_bridged():
    reference = trajectory()
    action, rtc = masks()
    action[:, 20] = 0
    _, metrics = reference_derivative_losses(reference, reference, action, rtc, config=config())
    assert metrics["velocity_scored_ticks"] == 28
    assert metrics["acceleration_scored_ticks"] == 27
    terms, _ = reference_derivative_losses(
        reference, reference, torch.zeros_like(action), rtc, config=config()
    )
    assert all(value == 0 for value in terms.values())


def test_all_temporal_terms_share_final_total_cap_without_cancelling_gradients():
    reference = trajectory().requires_grad_()
    estimate = reference.detach().clone()
    estimate[:, 15:, :18] += torch.randn_like(estimate[:, 15:, :18]) * 0.2
    estimate.requires_grad_()
    primary = torch.tensor(0.01, requires_grad=True)
    action, rtc = masks()
    loss, metrics = temporal_supervision_loss(
        primary, estimate, reference, action, rtc, config(), 10000
    )
    assert loss / (primary + loss) <= 0.2
    assert metrics["metric/temporal/budget_scale"] < 1
    loss.backward()
    assert estimate.grad[:, 15:].abs().sum() > 0
    assert estimate.grad[:, :15].count_nonzero() == 0
    assert primary.grad is None and reference.grad is None


@pytest.mark.parametrize("step,expected", [(0, 0), (2000, 0), (6000, 0.5), (10000, 1)])
def test_one_temporal_schedule(step, expected):
    reference = trajectory()
    action, rtc = masks()
    _, metrics = temporal_supervision_loss(
        torch.tensor(100.0), reference, reference, action, rtc, config(), step
    )
    assert metrics["metric/temporal/schedule_scale"] == expected
