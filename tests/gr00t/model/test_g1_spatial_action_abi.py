"""Regression tests for the persisted G1 spatial action layout."""

from collections import OrderedDict

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.modules.g1_spatial_ref_head import parse_action_groups


CANONICAL = [
    "future_local_key_pos",
    "future_local_key_rot",
    "extra_control_target",
]


def test_legacy_sorted_checkpoint_groups_use_original_g1_layout():
    """Old HF config.json files sorted mapping keys during serialization."""
    sorted_json_groups = OrderedDict(
        [
            ("extra_control_target", 8),
            ("future_local_key_pos", 18),
            ("future_local_key_rot", 24),
        ]
    )

    assert list(parse_action_groups(sorted_json_groups, action_dim=50)) == CANONICAL


def test_explicit_group_order_is_serialized_and_honored():
    config = Gr00tN1d7Config(
        g1_spatial_action_groups={
            "future_local_key_pos": 18,
            "future_local_key_rot": 24,
            "extra_control_target": 8,
        }
    )
    serialized = config.to_dict()

    assert serialized["g1_spatial_action_group_order"] == CANONICAL
    assert (
        list(
            parse_action_groups(
                serialized["g1_spatial_action_groups"],
                action_dim=50,
                order=serialized["g1_spatial_action_group_order"],
            )
        )
        == CANONICAL
    )
