# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent 60x62 Spatial VLA v2 modality.

One 2.5 Hz dataset row contains the image/state captured at query step ``i``
and a dense 50 Hz trajectory whose row zero is anchored at that same step.
The prediction is activated at the next 20-tick boundary and deployment starts
from row 20; labels must not be shifted to ``i+20`` during training.  The five
state indices refer only to the current and four preceding VLA queries, while
the action remains a single [60, 62] tensor stored in the current row.
"""

import math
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


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in {"1", "true", "yes", "on"}


G1_V2_OVERLAP_ENABLED = _env_bool("G1_SPATIAL_V2_OVERLAP_ENABLED", False)
G1_STATE_GRAVITY_HANDS_ONLY = _env_bool("G1_SPATIAL_STATE_GRAVITY_HANDS_ONLY", False)
G1_STATE_PELVIS_ANCHOR_POSE = _env_bool("G1_SPATIAL_STATE_PELVIS_ANCHOR_POSE", False)
if G1_STATE_PELVIS_ANCHOR_POSE and not G1_STATE_GRAVITY_HANDS_ONLY:
    raise ValueError("Ground-anchor state27 requires the reduced measured-hands profile selector")
G1_PREVIOUS_CHUNK_CONDITIONING = _env_bool("G1_SPATIAL_PREVIOUS_CHUNK_CONDITIONING", False)
G1_RESIDUAL_PREVIOUS40 = _env_bool("G1_SPATIAL_RESIDUAL_PREVIOUS40", False)
G1_ABSOLUTE_PREVIOUS40 = _env_bool("G1_SPATIAL_ABSOLUTE_PREVIOUS40", False)
if G1_RESIDUAL_PREVIOUS40 and G1_ABSOLUTE_PREVIOUS40:
    raise ValueError("Residual and absolute previous40 modes are mutually exclusive")
G1_OVERLAP40_CONDITION = G1_RESIDUAL_PREVIOUS40 or G1_ABSOLUTE_PREVIOUS40
G1_VISUAL_HISTORY_FRAMES = int(os.environ.get("G1_SPATIAL_VISUAL_HISTORY_FRAMES", "1"))
G1_TRACKER_WINDOW_HORIZON = int(os.environ.get("G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON", "10"))
if G1_TRACKER_WINDOW_HORIZON not in (10, 20, 30):
    raise ValueError(
        "G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON must be 10, 20 or 30; "
        f"got {G1_TRACKER_WINDOW_HORIZON}"
    )
G1_ACTION_HORIZON = 60 + G1_TRACKER_WINDOW_HORIZON - 10
if G1_VISUAL_HISTORY_FRAMES not in (1, 3):
    raise ValueError(
        f"G1_SPATIAL_VISUAL_HISTORY_FRAMES must be 1 or 3; got {G1_VISUAL_HISTORY_FRAMES}"
    )
# Visual history is an observation choice, not a previous-action ABI.  The
# no-previous model keeps three images while omitting previous trajectory data.
if G1_OVERLAP40_CONDITION:
    if not G1_PREVIOUS_CHUNK_CONDITIONING:
        raise ValueError("The previous40 ABI requires previous-chunk conditioning")
    if G1_TRACKER_WINDOW_HORIZON != 10 or G1_ACTION_HORIZON != 60:
        raise ValueError("Previous40 is an H60/tracker10-only ABI")
G1_PREVIOUS_METADATA_KEYS = (
    [
        "g1_spatial_residual_previous_chunk_aligned_action",
        "g1_spatial_residual_previous_chunk_valid_mask",
        "g1_spatial_residual_previous_chunk_available",
    ]
    # Only the legacy residual ABI uses residual-prefixed storage columns.
    # Direct-absolute previous40 keeps the previous plan as conditioning but
    # stores it under the generic previous-chunk keys.  Branching on the
    # union (G1_OVERLAP40_CONDITION) made absolute training request columns
    # that the matching exporter intentionally does not write.
    if G1_RESIDUAL_PREVIOUS40
    else [
        "g1_spatial_previous_chunk_aligned_action",
        "g1_spatial_previous_chunk_valid_mask",
        "g1_spatial_previous_chunk_available",
    ]
)
G1_GRASP_PAIR_REPEAT = int(os.environ.get("G1_SPATIAL_GRASP_PAIR_REPEAT", "3"))
G1_GRASP_PAIR_PRE_STEPS = int(os.environ.get("G1_SPATIAL_GRASP_PAIR_PRE_STEPS", "4"))
G1_GRASP_PAIR_POST_STEPS = int(os.environ.get("G1_SPATIAL_GRASP_PAIR_POST_STEPS", "0"))
G1_WRIST_MOTION_THRESHOLD_RAD = math.radians(
    float(os.environ.get("G1_SPATIAL_WRIST_MOTION_THRESHOLD_DEG", "5.0"))
)


g1_spatial_receding_v2_config = {
    # Dataset rows are fixed 2.5 Hz query anchors.  Temporal-3 therefore means
    # the current query image plus the two preceding query images, spanning
    # 0.8 s.  It never changes the action label anchor at the current row.
    "video": ModalityConfig(
        delta_indices=list(range(1 - G1_VISUAL_HISTORY_FRAMES, 1)),
        modality_keys=[
            v.strip() for v in os.environ.get("G1_SPATIAL_VIDEO_KEYS", "ego_view").split(",")
        ],
    ),
    "state": ModalityConfig(
        delta_indices=[
            int(v)
            for v in os.environ.get("G1_SPATIAL_STATE_DELTA_INDICES", "-4,-3,-2,-1,0").split(",")
        ],
        modality_keys=["proprio", "wrist_pos", "hand_joint_pos"]
        if G1_STATE_GRAVITY_HANDS_ONLY
        else [
            "proprio",
            "heading_xy_world_z_key_pos",
            "heading_key_rot",
            "wrist_pos",
            "gripper_state",
        ],
        mean_std_embedding_keys=["proprio", "wrist_pos", "hand_joint_pos"]
        if G1_STATE_GRAVITY_HANDS_ONLY
        else [
            "proprio",
            "heading_xy_world_z_key_pos",
            "wrist_pos",
            "gripper_state",
        ],
        identity_embedding_keys=[] if G1_STATE_GRAVITY_HANDS_ONLY else ["heading_key_rot"],
    ),
    "action": ModalityConfig(
        delta_indices=[0],
        action_chunk_horizon=G1_ACTION_HORIZON,
        paired_step_offset=1 if G1_V2_OVERLAP_ENABLED else None,
        paired_validity_key=(
            "g1_spatial_consistency_valid_with_next" if G1_V2_OVERLAP_ENABLED else None
        ),
        # Most long-horizon rows keep the wrist at its walking/carry pose.  A
        # plain average loss can therefore look excellent while the decoder
        # misses the short wrist-orientation transition that makes contact
        # possible.  Preserve the legacy close-event focus and additionally
        # repeat every chunk whose first six extra-control channels move by at
        # least the configured physical angle.
        paired_focus_action_key=(
            "extra_control_target" if G1_V2_OVERLAP_ENABLED and G1_GRASP_PAIR_REPEAT > 1 else None
        ),
        paired_focus_channel=-1,
        paired_focus_threshold=0.5,
        paired_focus_pre_steps=G1_GRASP_PAIR_PRE_STEPS,
        paired_focus_post_steps=G1_GRASP_PAIR_POST_STEPS,
        paired_focus_repeat=G1_GRASP_PAIR_REPEAT,
        paired_focus_motion_width=6,
        paired_focus_motion_threshold=G1_WRIST_MOTION_THRESHOLD_RAD,
        metadata_keys=[
            "g1_spatial_v2_query_control_step",
            "g1_spatial_v2_query_time_s",
            "g1_spatial_v2_row_time_s",
            "g1_spatial_v2_action_valid_mask",
            "g1_spatial_v2_query_root_xyz",
            "g1_spatial_v2_query_root_heading_yaw",
            "g1_spatial_query_anchor_xy_yaw",
            "g1_spatial_trajectory_origin_time_s",
        ]
        + (G1_PREVIOUS_METADATA_KEYS if G1_PREVIOUS_CHUNK_CONDITIONING else []),
        modality_keys=[
            "future_heading_xy_world_z_key_pos",
            "future_heading_key_rot",
            "extra_control_target",
        ],
        mean_std_embedding_keys=[
            "future_heading_xy_world_z_key_pos",
            "extra_control_target",
        ],
        identity_embedding_keys=["future_heading_key_rot"],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            )
            for _ in range(3)
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["task"]),
}


if G1_STATE_PELVIS_ANCHOR_POSE:
    state_config = g1_spatial_receding_v2_config["state"]
    if state_config.delta_indices != [0] and not (
        _env_bool("G1_SPATIAL_STATE_MEASURED_SIXPOINT_POSE", False)
        and state_config.delta_indices == [-2, -1, 0]
    ):
        raise ValueError("Ground-anchor state requires current-only or measured state69/history3")
    if g1_spatial_receding_v2_config["video"].delta_indices != [-2, -1, 0]:
        raise ValueError("Ground-anchor state27 retains temporal-3 images")
    state_config.modality_keys = [
        "wrist_pos",
        "hand_joint_pos",
        "pelvis_heading_xy_world_z_pos",
        "pelvis_heading_rot",
    ]
    state_config.mean_std_embedding_keys = [
        "wrist_pos",
        "hand_joint_pos",
        "pelvis_heading_xy_world_z_pos",
    ]
    state_config.identity_embedding_keys = ["pelvis_heading_rot"]

if os.environ.get("G1_SPATIAL_STATE_MEASURED_SIXPOINT_POSE", "0") == "1":
    if not G1_STATE_PELVIS_ANCHOR_POSE:
        raise ValueError("Measured six-point state requires the current state27 base")
    state_config = g1_spatial_receding_v2_config["state"]
    state_config.modality_keys += ["measured_key_pos", "measured_key_rot"]
    state_config.mean_std_embedding_keys += ["measured_key_pos"]
    state_config.identity_embedding_keys += ["measured_key_rot"]

if _env_bool("G1_SPATIAL_STATE_BODY_JOINT_ANGLES", False):
    if not _env_bool("G1_SPATIAL_STATE_MEASURED_SIXPOINT_POSE", False):
        raise ValueError("Body-joint state85 requires measured six-point poses")
    state_config = g1_spatial_receding_v2_config["state"]
    state_config.modality_keys = [
        "wrist_pos",
        "hand_joint_pos",
        "measured_key_pos",
        "measured_key_rot",
        "body_joint_pos",
    ]
    state_config.mean_std_embedding_keys = [
        "wrist_pos",
        "hand_joint_pos",
        "measured_key_pos",
        "body_joint_pos",
    ]
    state_config.identity_embedding_keys = ["measured_key_rot"]

register_modality_config(
    g1_spatial_receding_v2_config,
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
)
