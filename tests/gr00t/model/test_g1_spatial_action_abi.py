"""Regression tests for the persisted G1 spatial action layout."""

from collections import OrderedDict

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.modules.g1_spatial_ref_head import parse_action_groups
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import (
    mean_std_physical_decode_params,
)
import numpy as np


CANONICAL = [
    "future_heading_xy_world_z_key_pos",
    "future_heading_key_rot",
    "extra_control_target",
]


def test_sorted_checkpoint_groups_use_heading_xy_world_z_layout():
    """HF config.json files sort mapping keys during serialization."""
    sorted_json_groups = OrderedDict(
        [
            ("extra_control_target", 20),
            ("future_heading_xy_world_z_key_pos", 18),
            ("future_heading_key_rot", 24),
        ]
    )

    assert list(parse_action_groups(sorted_json_groups, action_dim=62)) == CANONICAL


def test_explicit_group_order_is_serialized_and_honored():
    config = Gr00tN1d7Config(
        g1_spatial_action_groups={
            "future_heading_xy_world_z_key_pos": 18,
            "future_heading_key_rot": 24,
            "extra_control_target": 20,
        }
    )


def test_zero_variance_physical_decode_matches_passthrough_normalization():
    offset, scale = mean_std_physical_decode_params(
        np.asarray([0.0, 0.5, 1.0], dtype=np.float32),
        np.asarray([0.0, 0.25, 0.0], dtype=np.float32),
    )

    np.testing.assert_allclose(offset.numpy(), [0.0, 0.5, 0.0])
    np.testing.assert_allclose(scale.numpy(), [1.0, 0.25, 1.0])
    serialized = config.to_dict()

    assert serialized["g1_spatial_action_group_order"] == CANONICAL
    assert (
        list(
            parse_action_groups(
                serialized["g1_spatial_action_groups"],
                action_dim=62,
                order=serialized["g1_spatial_action_group_order"],
            )
        )
        == CANONICAL
    )
