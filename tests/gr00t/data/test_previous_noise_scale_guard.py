"""Synthetic teacher noise must not explode on exporter variance floors."""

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
from gr00t.model.modules.g1_spatial_receding_v2_head import (  # noqa: E402
    add_calibrated_receding_v2_previous_noise,
)


def inputs(dtype=torch.float32):
    previous = torch.zeros(3, 40, 62, dtype=dtype)
    previous[..., 21:42:4] = 1
    scale = torch.full((3, 62), 0.1, dtype=dtype)
    scale[:, 18:42] = 1
    # Cross-group coverage; constant dimensions are detected from metadata,
    # never from a task name, hand label or a hardcoded channel list.
    inactive = [0, 42, 48, 60]
    scale[:, inactive] = 1e-6
    valid = torch.ones(3, 40, dtype=dtype)
    valid[:, 34:] = 0
    selected = torch.tensor([True, False, True])
    return previous, scale, valid, selected, inactive


def corrupt(previous, scale, valid, selected, minimum):
    torch.manual_seed(20261028)
    return add_calibrated_receding_v2_previous_noise(
        previous,
        valid,
        scale,
        selected,
        position_std_m=0.03,
        position_clip_m=0.09,
        rotation_std_rad=0.075,
        rotation_clip_rad=0.225,
        wrist_std_rad=0.03,
        wrist_clip_rad=0.09,
        hand_joint_std_rad=0.045,
        hand_joint_clip_rad=0.15,
        temporal_kernel=7,
        minimum_action_scale=minimum,
    )


def test_lowvariance_noise_removed_and_other_noise_bit_identical():
    previous, scale, valid, selected, inactive = inputs()
    before, stats = previous.clone(), scale.clone()
    legacy = corrupt(previous, scale, valid, selected, 0)
    guarded = corrupt(previous, scale, valid, selected, 1e-5)
    active = [i for i in range(62) if i not in inactive]
    assert torch.equal(guarded[..., inactive], previous[..., inactive])
    assert torch.equal(guarded[..., active], legacy[..., active])
    assert legacy[..., inactive].abs().max() > 10000
    assert torch.equal(previous, before) and torch.equal(scale, stats)
    assert torch.equal(guarded[1], previous[1])  # Real prediction/non-selected branch.
    assert torch.equal(guarded[:, 34:], previous[:, 34:])
    assert not torch.equal(guarded[0, :20, 1:18], previous[0, :20, 1:18])
    assert not torch.equal(guarded[0, 20:34, 1:18], previous[0, 20:34, 1:18])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_lowvariance_division_never_creates_inf_or_nan(dtype):
    previous, scale, valid, selected, inactive = inputs(dtype)
    result = corrupt(previous, scale, valid, selected, 1e-5)
    assert torch.isfinite(result).all()
    assert torch.equal(result[..., inactive], previous[..., inactive])


@pytest.mark.parametrize("threshold", [-1.0, float("inf"), float("nan")])
def test_invalid_threshold_rejected(threshold):
    previous, scale, valid, selected, _ = inputs()
    with pytest.raises(ValueError, match="minimum action scale"):
        corrupt(previous, scale, valid, selected, threshold)


def test_actual_head_passes_guard_and_preserves_targets_and_cached_predictions():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "noiseguard_head_fixture", ROOT / "tests/gr00t/data/test_rtc_soft_overlap.py"
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    head, batch, _ = fixture.head_fixture()
    head.config.g1_spatial_previous_chunk_noise_probability = 1.0
    head.config.g1_spatial_previous_chunk_clean_prob = 0.0
    head.config.g1_spatial_previous_chunk_dropout_prob = 0.0
    head.config.g1_spatial_previous_hand_joint_noise_std_rad = 0.045
    head.config.g1_spatial_previous_hand_joint_noise_clip_rad = 0.15
    head.config.g1_spatial_previous_noise_min_action_scale = 1e-5
    batch["g1_spatial_action_scale"][:, 48] = 1e-6
    original = {k: v.clone() for k, v in batch.items() if torch.is_tensor(v)}
    prepared = head._prepare_g1_previous_chunk_condition(batch, batch.state)
    assert torch.equal(
        prepared["previous"][..., 48], original["g1_spatial_previous_chunk_aligned_action"][..., 48]
    )
    assert not torch.equal(
        prepared["previous"][..., 49:],
        original["g1_spatial_previous_chunk_aligned_action"][..., 49:],
    )
    for key, value in original.items():
        assert torch.equal(batch[key], value), key
    batch["g1_spatial_predicted_previous"] = torch.ones(2)
    cached = head._prepare_g1_previous_chunk_condition(batch, batch.state)
    assert not cached["noisy_samples"].any()
    assert torch.equal(cached["previous"], original["g1_spatial_previous_chunk_aligned_action"])
