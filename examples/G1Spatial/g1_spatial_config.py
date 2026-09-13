# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


def _env_int_list(name: str, default: list[int]) -> list[int]:
    value = os.environ.get(name)
    if not value:
        return default
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "y"}


G1_STATE_DELTA_INDICES = _env_int_list("G1_SPATIAL_STATE_DELTA_INDICES", [-4, -3, -2, -1, 0])
G1_ASYNC_CONSISTENCY_ENABLED = _env_bool("G1_SPATIAL_ASYNC_CONSISTENCY_ENABLED", True)
G1_GRASP_PAIR_REPEAT = int(os.environ.get("G1_SPATIAL_GRASP_PAIR_REPEAT", "3"))
G1_GRASP_PAIR_PRE_STEPS = int(os.environ.get("G1_SPATIAL_GRASP_PAIR_PRE_STEPS", "4"))
G1_GRASP_PAIR_POST_STEPS = int(os.environ.get("G1_SPATIAL_GRASP_PAIR_POST_STEPS", "0"))


g1_spatial_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["ego_view"],
    ),
    "state": ModalityConfig(
        delta_indices=G1_STATE_DELTA_INDICES,
        modality_keys=[
            "proprio",
            "heading_xy_world_z_key_pos",
            "heading_key_rot",
            "wrist_pos",
            "gripper_state",
        ],
        mean_std_embedding_keys=[
            "proprio",
            "heading_xy_world_z_key_pos",
            "wrist_pos",
            "gripper_state",
        ],
        identity_embedding_keys=[
            "heading_key_rot",
        ],
    ),
    # Each dataset row is one 3-4Hz VLA decision. Its action cell stores the
    # complete 15-step low-level spatial-ref chunk as [15, 62]. The
    # pelvis-base-relative keypoint position is derived at deployment.
    "action": ModalityConfig(
        delta_indices=[0],
        action_chunk_horizon=15,
        paired_step_offset=1 if G1_ASYNC_CONSISTENCY_ENABLED else None,
        paired_validity_key=(
            "g1_spatial_consistency_valid_with_next"
            if G1_ASYNC_CONSISTENCY_ENABLED
            else None
        ),
        paired_focus_action_key=(
            "extra_control_target" if G1_ASYNC_CONSISTENCY_ENABLED else None
        ),
        paired_focus_channel=-1,
        paired_focus_threshold=0.5,
        paired_focus_pre_steps=G1_GRASP_PAIR_PRE_STEPS,
        paired_focus_post_steps=G1_GRASP_PAIR_POST_STEPS,
        paired_focus_repeat=G1_GRASP_PAIR_REPEAT,
        metadata_keys=(
            [
                "g1_spatial_query_anchor_xy_yaw",
                "g1_spatial_trajectory_origin_time_s",
            ]
            if G1_ASYNC_CONSISTENCY_ENABLED
            else None
        ),
        modality_keys=[
            "future_heading_xy_world_z_key_pos",
            "future_heading_key_rot",
            "extra_control_target",
        ],
        mean_std_embedding_keys=[
            "future_heading_xy_world_z_key_pos",
            "extra_control_target",
        ],
        identity_embedding_keys=[
            "future_heading_key_rot",
        ],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["task"],
    ),
}


register_modality_config(g1_spatial_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
