from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7DataCollator
import numpy as np
import torch


class _PassThroughInputAdapter:
    def prepare_input(self, inputs):
        return dict(inputs)


class _FakeModel:
    backbone = _PassThroughInputAdapter()
    action_head = _PassThroughInputAdapter()
    device = torch.device("cpu")
    dtype = torch.bfloat16


def test_prepare_input_preserves_spatial_timing_metadata_in_fp32():
    current = torch.tensor([64.8], dtype=torch.float32)
    following = torch.tensor([65.2], dtype=torch.float32)
    inputs = {
        "activation": torch.tensor([64.8, 65.2], dtype=torch.float32),
        "g1_spatial_trajectory_origin_time_s": torch.cat((current, following)),
        "g1_spatial_query_anchor_xy_yaw": torch.tensor(
            [[64.8, 0.0, 0.0], [65.2, 0.0, 0.0]], dtype=torch.float32
        ),
    }

    _backbone_inputs, action_inputs = Gr00tN1d7.prepare_input(_FakeModel(), inputs)

    assert action_inputs["activation"].dtype == torch.bfloat16
    origin = action_inputs["g1_spatial_trajectory_origin_time_s"]
    assert origin.dtype == torch.float32
    assert torch.allclose(origin, torch.tensor([64.8, 65.2]), atol=1e-6)
    assert float(origin[1] - origin[0]) > 0.39
    assert action_inputs["g1_spatial_query_anchor_xy_yaw"].dtype == torch.float32


def test_paired_collator_rebases_large_absolute_times_before_bf16_cast():
    collator = object.__new__(Gr00tN1d7DataCollator)
    current = {"g1_spatial_trajectory_origin_time_s": np.asarray(64.8, dtype=np.float32)}
    following = {"g1_spatial_trajectory_origin_time_s": np.asarray(65.2, dtype=np.float32)}

    batch = collator([{"g1_spatial_consistency_pair": (current, following)}])

    origin = batch["inputs"]["g1_spatial_trajectory_origin_time_s"]
    assert origin.dtype == torch.float32
    assert torch.allclose(origin, torch.tensor([0.0, 0.4]), atol=1e-5)
    # The rebased interval remains distinct after DeepSpeed's input cast.
    bf16_origin = origin.to(torch.bfloat16)
    assert float(bf16_origin[1] - bf16_origin[0]) > 0.39


def test_prepare_input_preserves_feedback_ages_and12_percent_in_fp32():
    inputs = {
        "g1_spatial_feedback_age_steps": torch.tensor([4990.0, 4991.0]),
        "g1_spatial_feedback_target_fraction": torch.tensor(0.12),
    }
    _, actual = Gr00tN1d7.prepare_input(_FakeModel(), inputs)
    assert actual["g1_spatial_feedback_age_steps"].dtype == torch.float32
    torch.testing.assert_close(
        actual["g1_spatial_feedback_age_steps"], torch.tensor([4990.0, 4991.0]), atol=0, rtol=0
    )
    assert actual["g1_spatial_feedback_target_fraction"].dtype == torch.float32
    torch.testing.assert_close(
        actual["g1_spatial_feedback_target_fraction"], torch.tensor(0.12), atol=0, rtol=0
    )
