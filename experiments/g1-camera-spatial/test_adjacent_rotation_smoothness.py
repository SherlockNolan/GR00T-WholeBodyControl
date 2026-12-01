"""Legacy adjacent-quaternion loss: real flips, sign symmetry, masks and budget."""

import pytest
import torch

from g1_camera_spatial.so3 import so3_exp_quat_xyzw
from g1_camera_spatial.temporal import adjacent_rotation_smoothness, budget_temporal_loss


def identity(batch=1, ticks=45):
    q = torch.zeros(batch, ticks, 6, 4)
    q[..., 3] = 1
    return q


def test_sign_flips_are_not_physical_jumps_and_stationary_gradients_are_finite():
    q = identity()
    q[:, 1::2] *= -1
    q.requires_grad_()
    loss = adjacent_rotation_smoothness(q, torch.ones(1, 45, dtype=torch.bool))
    assert loss == 0
    loss.backward()
    assert torch.isfinite(q.grad).all() and not q.grad.any()


@pytest.mark.parametrize("degrees", [30.0, 90.0, 162.0, 179.99])
def test_one_physical_jump_matches_historical_chordal_penalty_and_has_gradient(degrees):
    # Two ticks/all six points: known SO3 distance, no dilution by other links.
    delta = torch.zeros(1, 2, 6, 3)
    delta[:, 1, :, 2] = torch.deg2rad(torch.tensor(degrees))
    q = so3_exp_quat_xyzw(delta).requires_grad_()
    loss = adjacent_rotation_smoothness(q, torch.ones(1, 2, dtype=torch.bool))
    expected = (1 - torch.cos(torch.deg2rad(torch.tensor(degrees)) / 2)).square()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0
    with torch.no_grad():
        moved = q - 0.1 * q.grad
    assert adjacent_rotation_smoothness(moved, torch.ones(1, 2, dtype=torch.bool)) < loss


def test_invalid_gap_is_not_bridged_and_zero_weight_fillers_have_zero_gradient():
    delta = torch.zeros(2, 3, 6, 3)
    delta[:, 1, :, 2] = 2.8
    q = so3_exp_quat_xyzw(delta).requires_grad_()
    mask = torch.tensor([[1, 0, 1], [1, 1, 1]], dtype=torch.bool)
    loss = adjacent_rotation_smoothness(q, mask, sample_weight=torch.tensor([1.0, 0.0]))
    assert loss == 0
    loss.backward()
    assert torch.isfinite(q.grad).all() and not q.grad.any()


def test_fixed_batch_reduction_preserves_original_ddp_padding_correction():
    delta = torch.zeros(1, 2, 6, 3)
    delta[:, 1, :, 2] = 2.8
    q = so3_exp_quat_xyzw(delta)
    one = adjacent_rotation_smoothness(q, torch.ones(1, 2, dtype=torch.bool))
    padded = adjacent_rotation_smoothness(
        q.repeat(2, 1, 1, 1),
        torch.ones(2, 2, dtype=torch.bool),
        sample_weight=torch.tensor([2.0, 0.0]),
    )
    torch.testing.assert_close(one, padded)


def test_all_invalid_and_single_tick_return_finite_differentiable_zero():
    for ticks in [1, 45]:
        q = identity(ticks=ticks).requires_grad_()
        loss = adjacent_rotation_smoothness(q, torch.zeros(1, ticks, dtype=torch.bool))
        assert loss == 0
        loss.backward()
        assert torch.isfinite(q.grad).all() and not q.grad.any()


def test_shared_twenty_percent_budget_keeps_both_temporal_gradients():
    primary = torch.tensor(1.0, requires_grad=True)
    within = torch.tensor(10.0, requires_grad=True)
    smooth = torch.tensor(20.0, requires_grad=True)
    raw = within + 0.25 * smooth
    temporal, factor = budget_temporal_loss(primary, raw, 1, max_total_fraction=0.20)
    assert 0.19999 < temporal / (primary + temporal) <= 0.20
    torch.testing.assert_close(temporal, within * factor + 0.25 * smooth * factor)
    temporal.backward()
    assert within.grad > 0 and smooth.grad > 0
    assert primary.grad is None
