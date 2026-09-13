#!/usr/bin/env python3
"""Small dependency-light checks for Spatial paired-training invariants."""

import numpy as np
import pandas as pd
import torch

from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import (
    _g1_spatial_consistency_schedule_scale,
    sample_g1_spatial_training_noise,
)
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import (
    mean_std_physical_decode_params,
)


def main() -> None:
    actions = torch.zeros((6, 15, 50), dtype=torch.float32)

    def fixed_time(batch_size: int, *, device, dtype):
        return torch.linspace(0.2, 0.8, batch_size, device=device, dtype=dtype)

    torch.manual_seed(7)
    noise, time = sample_g1_spatial_training_noise(actions, 3, fixed_time)
    assert noise.shape == actions.shape
    assert time.shape == (6, 1, 1)
    assert torch.allclose(time[:3], time[3:])
    assert not torch.equal(noise[:3], noise[3:])

    offset, scale = mean_std_physical_decode_params(
        np.asarray([0.0, 0.5, 1.0], dtype=np.float32),
        np.asarray([0.0, 0.25, 0.0], dtype=np.float32),
    )
    np.testing.assert_allclose(offset.numpy(), [0.0, 0.5, 0.0])
    np.testing.assert_allclose(scale.numpy(), [1.0, 0.25, 1.0])

    controls = []
    for step in range(12):
        value = np.zeros((15, 8), dtype=np.float32)
        if step >= 8:
            value[:, -1] = 1.0
        controls.append(value)
    dataset = ShardedSingleStepDataset.__new__(ShardedSingleStepDataset)
    dataset.episode_loader = [pd.DataFrame({"action.extra_control_target": controls})]
    dataset.paired_step_offset = 1
    dataset.paired_focus_action_key = "extra_control_target"
    dataset.paired_focus_channel = -1
    dataset.paired_focus_threshold = 0.5
    dataset.paired_focus_pre_steps = 4
    dataset.paired_focus_post_steps = 0
    dataset.paired_focus_repeat = 3
    selected = dataset._focused_pair_step_indices(0, effective_length=11)
    np.testing.assert_array_equal(selected, np.arange(4, 9))

    motion_controls = [np.zeros((60, 20), dtype=np.float32) for _ in range(8)]
    motion_controls[3][:, 2] = np.linspace(0.0, np.deg2rad(7.0), 60)
    motion_controls[6][:, 5] = np.linspace(0.0, np.deg2rad(4.9), 60)
    dataset.episode_loader = [
        pd.DataFrame({"action.extra_control_target": motion_controls})
    ]
    dataset.paired_focus_pre_steps = 1
    dataset.paired_focus_post_steps = 1
    dataset.paired_focus_motion_width = 6
    dataset.paired_focus_motion_threshold = np.deg2rad(5.0)
    motion_selected = dataset._focused_pair_step_indices(0, effective_length=7)
    np.testing.assert_array_equal(motion_selected, np.asarray([2, 3, 4]))

    schedule = [
        _g1_spatial_consistency_schedule_scale(step, 5_000, 5_000)
        for step in (0, 4_999, 5_000, 7_500, 10_000, 20_000)
    ]
    np.testing.assert_allclose(schedule, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0])

    print(
        {
            "paired_noise_independent": True,
            "paired_time_shared": True,
            "zero_variance_decode": "identity",
            "focused_pair_steps": selected.tolist(),
            "wrist_motion_focused_pair_steps": motion_selected.tolist(),
            "consistency_schedule": schedule,
        }
    )


if __name__ == "__main__":
    main()
