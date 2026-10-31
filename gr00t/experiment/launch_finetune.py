# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Launch finetuning for N1.7 on "single node".
# This script tries to provide a similar user experience as current OSS.

import json
import math
import os
from pathlib import Path


if os.environ.get("GROOT_RANK_STARTUP_STAGGER_SECONDS"):
    import time

    time.sleep(
        int(os.environ.get("LOCAL_RANK", "0"))
        * float(os.environ["GROOT_RANK_STARTUP_STAGGER_SECONDS"])
    )

import tyro

from gr00t.configs.base_config import get_default_config
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.experiment.experiment import run


# Make sure the user provided modality config is registered.
def load_modality_config(modality_config_path: str):
    import importlib
    import sys

    path = Path(modality_config_path)
    if path.exists() and path.suffix == ".py":
        sys.path.append(str(path.parent))
        importlib.import_module(path.stem)
        print(f"Loaded modality config: {path}")
    else:
        raise FileNotFoundError(f"Modality config path does not exist: {modality_config_path}")


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "y"}


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def env_int_list_len(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return len([item for item in value.split(",") if item.strip()])


def parse_slice(value: str | None, default_end: int) -> tuple[int, int]:
    if not value:
        return 0, int(default_end)
    if ":" not in value:
        end = int(value)
        return 0, end
    start, end = value.split(":", 1)
    return int(start or 0), int(end or default_end)


if __name__ == "__main__":
    # Set LOGURU_LEVEL environment variable if not already set (default: INFO)
    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"
    # Use tyro for clean CLI
    ft_config = tyro.cli(FinetuneConfig, description=__doc__)
    from gr00t.data.embodiment_tags import EmbodimentTag

    ft_config.embodiment_tag = EmbodimentTag.resolve(ft_config.embodiment_tag)
    embodiment_tag = ft_config.embodiment_tag.value

    # all rank workers should register for the modality config
    if ft_config.modality_config_path is not None:
        load_modality_config(ft_config.modality_config_path)

    dataset_paths = [path for path in ft_config.dataset_path.split(os.pathsep) if path]

    config = get_default_config()
    if ft_config.base_model_path is not None:
        # Preserve the checkpoint's architecture (for example, selected backbone
        # and action-DiT depth) before applying task-specific shape overrides.
        config.model = Gr00tN1d7Config.from_pretrained(ft_config.base_model_path)

    config.load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": [
                    {
                        "dataset_paths": dataset_paths,
                        "mix_ratio": 1.0,
                        "embodiment_tag": embodiment_tag,
                    }
                ],
            }
        }
    )
    config.load_config_path = None

    # overwrite with finetune config supplied by the user
    config.model.tune_llm = ft_config.tune_llm
    config.model.tune_visual = ft_config.tune_visual
    config.model.tune_projector = ft_config.tune_projector
    config.model.tune_diffusion_model = ft_config.tune_diffusion_model
    config.model.state_dropout_prob = ft_config.state_dropout_prob
    config.model.random_rotation_angle = ft_config.random_rotation_angle
    config.model.color_jitter_params = ft_config.color_jitter_params
    config.model.use_percentiles = ft_config.use_percentiles
    if (ft_config.shortest_image_edge is None) != (ft_config.crop_fraction is None):
        raise ValueError("shortest_image_edge and crop_fraction must be set together")
    if ft_config.shortest_image_edge is not None:
        config.model.shortest_image_edge = ft_config.shortest_image_edge
        config.model.crop_fraction = ft_config.crop_fraction
        config.model.image_crop_size = None
        config.model.image_target_size = None
    elif config.model.shortest_image_edge is not None:
        # Some released checkpoints retain both the current preprocessing
        # fields and their deprecated equivalents. Prefer the current pair.
        config.model.image_crop_size = None
        config.model.image_target_size = None
    if ft_config.extra_augmentation_config:
        config.model.extra_augmentation_config = json.loads(ft_config.extra_augmentation_config)
    else:
        config.model.extra_augmentation_config = None

    config.model.load_bf16 = False
    config.model.reproject_vision = False
    config.model.model_name = "nvidia/Cosmos-Reason2-2B"
    config.model.backbone_trainable_params_fp32 = True
    config.model.use_relative_action = True

    use_g1_spatial_receding_v2 = env_bool("G1_SPATIAL_RECEDING_V2_HEAD", False)
    g1_spatial_tracker_window_horizon = env_int("G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON", 10)
    if g1_spatial_tracker_window_horizon not in (10, 20, 30):
        raise ValueError("G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON must be 10, 20 or 30")
    g1_spatial_expected_action_horizon = 60 + g1_spatial_tracker_window_horizon - 10
    use_g1_spatial_previous_chunk = env_bool("G1_SPATIAL_PREVIOUS_CHUNK_CONDITIONING", False)
    use_g1_spatial_residual_previous40 = env_bool("G1_SPATIAL_RESIDUAL_PREVIOUS40", False)
    use_g1_spatial_absolute_previous40 = env_bool("G1_SPATIAL_ABSOLUTE_PREVIOUS40", False)
    use_g1_spatial_rtc = env_bool("G1_SPATIAL_RTC_ENABLED", False)
    if use_g1_spatial_rtc:
        if not use_g1_spatial_absolute_previous40 or use_g1_spatial_residual_previous40:
            raise ValueError("RTC requires direct absolute previous40 transport")
        if env_int("G1_SPATIAL_RTC_PREFIX_STEPS", 20) != 20:
            raise ValueError("This RTC contract fixes prefix length at20 ticks")
        rtc_prefix_feedback = env_bool("G1_SPATIAL_RTC_PREDICTED_PREFIX", False)
        rtc_feedback_fraction = env_float("G1_SPATIAL_FEEDBACK_FRACTION", 0)
        if not 0 <= rtc_feedback_fraction <= 1:
            raise ValueError("RTC predicted-prefix fraction must be between0 and1")
        if env_float("G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY", 0) != 0 or (
            rtc_feedback_fraction != 0 and not rtc_prefix_feedback
        ):
            raise ValueError("RTC must not run with legacy/eager predicted-previous injection")
    if use_g1_spatial_residual_previous40 and use_g1_spatial_absolute_previous40:
        raise ValueError(
            "G1_SPATIAL_RESIDUAL_PREVIOUS40 and G1_SPATIAL_ABSOLUTE_PREVIOUS40 "
            "are mutually exclusive"
        )
    use_g1_spatial_overlap40_condition = (
        use_g1_spatial_residual_previous40 or use_g1_spatial_absolute_previous40
    )
    g1_spatial_visual_history_frames = env_int("G1_SPATIAL_VISUAL_HISTORY_FRAMES", 1)
    if g1_spatial_visual_history_frames not in (1, 3):
        raise ValueError(
            "G1_SPATIAL_VISUAL_HISTORY_FRAMES must be 1 or 3; "
            f"got {g1_spatial_visual_history_frames}"
        )
    # Temporal visual observations and previous-action conditioning are
    # independent inputs.  In particular, the no-previous ABI deliberately
    # keeps three image frames while removing the previous trajectory tokens.
    if use_g1_spatial_previous_chunk and not use_g1_spatial_receding_v2:
        raise ValueError("G1_SPATIAL_PREVIOUS_CHUNK_CONDITIONING requires the receding-v2 head")
    if use_g1_spatial_overlap40_condition:
        if not use_g1_spatial_previous_chunk or not use_g1_spatial_receding_v2:
            raise ValueError("The previous40 ABI requires receding-v2 previous-chunk conditioning")
        if g1_spatial_tracker_window_horizon != 10:
            raise ValueError(
                "Previous40 is an H60/tracker10-only ABI; "
                f"got tracker horizon {g1_spatial_tracker_window_horizon}"
            )
    if env_bool("G1_SPATIAL_REF_HEAD", False) or use_g1_spatial_receding_v2:
        config.model.use_g1_spatial_ref_head = True
        config.model.use_g1_spatial_receding_v2_head = use_g1_spatial_receding_v2
        config.model.g1_spatial_previous_chunk_conditioning = use_g1_spatial_previous_chunk
        config.model.g1_spatial_previous_chunk_dropout_prob = env_float(
            "G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB", 0.10
        )
        config.model.g1_spatial_residual_previous40 = use_g1_spatial_residual_previous40
        config.model.g1_spatial_absolute_previous40 = use_g1_spatial_absolute_previous40
        config.model.g1_spatial_rtc_enabled = use_g1_spatial_rtc
        config.model.g1_spatial_rtc_soft_overlap = env_bool("G1_SPATIAL_RTC_SOFT_OVERLAP", False)
        if config.model.g1_spatial_rtc_soft_overlap and not use_g1_spatial_rtc:
            raise ValueError("Soft overlap requires RTC20")
        config.model.g1_spatial_rtc_prefix_steps = 20
        rtc_predicted_prefix = env_bool("G1_SPATIAL_RTC_PREDICTED_PREFIX", False)
        if rtc_predicted_prefix and (
            not use_g1_spatial_rtc
            or not os.environ.get("G1_SPATIAL_FEEDBACK_REQUESTS")
            or not os.environ.get("G1_SPATIAL_PREDICTED_PREVIOUS_CACHE")
        ):
            raise ValueError("Predicted RTC prefixes require RTC and explicit demand/cache paths")
        config.model.g1_spatial_rtc_training_prefix_source = (
            "mixed_predicted" if rtc_predicted_prefix else "demonstration"
        )
        config.model.g1_spatial_rtc_predicted_prefix_fraction = (
            env_float("G1_SPATIAL_FEEDBACK_FRACTION", 0.12) if rtc_predicted_prefix else 0.0
        )
        config.model.g1_spatial_previous_chunk_horizon = env_int(
            "G1_SPATIAL_PREVIOUS_CHUNK_HORIZON",
            40 if use_g1_spatial_overlap40_condition else 0,
        )
        config.model.g1_spatial_previous_chunk_abi = (
            "aligned_overlap40_right_trivialized_so3_residual_v2"
            if use_g1_spatial_residual_previous40
            else (
                "aligned_overlap40_absolute_output_v1" if use_g1_spatial_absolute_previous40 else ""
            )
        )
        config.model.g1_spatial_rotation_residual_convention = (
            "right_trivialized_xyzw" if use_g1_spatial_residual_previous40 else ""
        )
        config.model.g1_spatial_absolute_action_output = bool(use_g1_spatial_overlap40_condition)
        if use_g1_spatial_overlap40_condition and (
            config.model.g1_spatial_previous_chunk_horizon != 40
        ):
            raise ValueError("Previous40 requires G1_SPATIAL_PREVIOUS_CHUNK_HORIZON=40")
        config.model.g1_spatial_previous_chunk_noise_probability = env_float(
            "G1_SPATIAL_PREVIOUS_CHUNK_NOISE_PROBABILITY",
            0.70 if use_g1_spatial_overlap40_condition else 0.0,
        )
        config.model.g1_spatial_previous_chunk_clean_prob = env_float(
            "G1_SPATIAL_PREVIOUS_CHUNK_CLEAN_PROB",
            0.20 if use_g1_spatial_overlap40_condition else 1.0,
        )
        mode_probability_sum = (
            config.model.g1_spatial_previous_chunk_noise_probability
            + config.model.g1_spatial_previous_chunk_clean_prob
            + config.model.g1_spatial_previous_chunk_dropout_prob
        )
        if use_g1_spatial_overlap40_condition:
            for probability_name, probability in (
                (
                    "G1_SPATIAL_PREVIOUS_CHUNK_NOISE_PROBABILITY",
                    config.model.g1_spatial_previous_chunk_noise_probability,
                ),
                (
                    "G1_SPATIAL_PREVIOUS_CHUNK_CLEAN_PROB",
                    config.model.g1_spatial_previous_chunk_clean_prob,
                ),
                (
                    "G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB",
                    config.model.g1_spatial_previous_chunk_dropout_prob,
                ),
            ):
                if not 0.0 <= probability <= 1.0:
                    raise ValueError(f"{probability_name} must be in [0,1], got {probability}")
            if abs(mode_probability_sum - 1.0) > 1e-6:
                raise ValueError(
                    "Previous40 noisy/clean/dropout probabilities must sum to 1; "
                    f"got {mode_probability_sum}"
                )
        config.model.g1_spatial_previous_noise_temporal_kernel = env_int(
            "G1_SPATIAL_PREVIOUS_NOISE_TEMPORAL_KERNEL", 7
        )
        if config.model.g1_spatial_previous_noise_temporal_kernel <= 0:
            raise ValueError("G1_SPATIAL_PREVIOUS_NOISE_TEMPORAL_KERNEL must be positive")
        config.model.g1_spatial_previous_noise_relative_std = env_float(
            "G1_SPATIAL_PREVIOUS_NOISE_RELATIVE_STD", 0.0
        )
        if not 0 <= config.model.g1_spatial_previous_noise_relative_std < float("inf"):
            raise ValueError("Previous relative noise std must be finite and nonnegative")
        config.model.g1_spatial_previous_noise_min_action_scale = env_float(
            "G1_SPATIAL_PREVIOUS_NOISE_MIN_ACTION_SCALE", 1e-5
        )
        if not 0 <= config.model.g1_spatial_previous_noise_min_action_scale < float("inf"):
            raise ValueError(
                "G1_SPATIAL_PREVIOUS_NOISE_MIN_ACTION_SCALE must be finite and non-negative"
            )
        for field_name, env_name, default in (
            (
                "g1_spatial_previous_position_noise_std_m",
                "G1_SPATIAL_PREVIOUS_POSITION_NOISE_STD_M",
                0.0,
            ),
            (
                "g1_spatial_previous_position_noise_clip_m",
                "G1_SPATIAL_PREVIOUS_POSITION_NOISE_CLIP_M",
                0.0,
            ),
            (
                "g1_spatial_previous_rotation_noise_std_rad",
                "G1_SPATIAL_PREVIOUS_ROTATION_NOISE_STD_RAD",
                0.0,
            ),
            (
                "g1_spatial_previous_rotation_noise_clip_rad",
                "G1_SPATIAL_PREVIOUS_ROTATION_NOISE_CLIP_RAD",
                0.0,
            ),
            (
                "g1_spatial_previous_wrist_noise_std_rad",
                "G1_SPATIAL_PREVIOUS_WRIST_NOISE_STD_RAD",
                0.0,
            ),
            (
                "g1_spatial_previous_wrist_noise_clip_rad",
                "G1_SPATIAL_PREVIOUS_WRIST_NOISE_CLIP_RAD",
                0.0,
            ),
            (
                "g1_spatial_previous_hand_joint_noise_std_rad",
                "G1_SPATIAL_PREVIOUS_HAND_JOINT_NOISE_STD_RAD",
                0.0,
            ),
            (
                "g1_spatial_previous_hand_joint_noise_clip_rad",
                "G1_SPATIAL_PREVIOUS_HAND_JOINT_NOISE_CLIP_RAD",
                0.0,
            ),
        ):
            value = env_float(env_name, default)
            if value < 0.0:
                raise ValueError(f"{env_name} must be non-negative, got {value}")
            setattr(config.model, field_name, value)
        if (
            use_g1_spatial_overlap40_condition
            and config.model.g1_spatial_previous_chunk_noise_probability > 0.0
        ):
            for quantity_name, std, clip in (
                (
                    "position",
                    config.model.g1_spatial_previous_position_noise_std_m,
                    config.model.g1_spatial_previous_position_noise_clip_m,
                ),
                (
                    "rotation",
                    config.model.g1_spatial_previous_rotation_noise_std_rad,
                    config.model.g1_spatial_previous_rotation_noise_clip_rad,
                ),
                (
                    "wrist",
                    config.model.g1_spatial_previous_wrist_noise_std_rad,
                    config.model.g1_spatial_previous_wrist_noise_clip_rad,
                ),
                (
                    "hand_joint",
                    config.model.g1_spatial_previous_hand_joint_noise_std_rad,
                    config.model.g1_spatial_previous_hand_joint_noise_clip_rad,
                ),
            ):
                if std <= 0.0 or clip <= 0.0:
                    raise ValueError(
                        f"Previous40 {quantity_name} noise std/clip must be positive "
                        "when noisy conditioning is enabled"
                    )
                if clip < std:
                    raise ValueError(
                        f"Previous40 {quantity_name} noise clip ({clip}) must be "
                        f"at least its std ({std})"
                    )
        config.model.g1_spatial_visual_history_frames = g1_spatial_visual_history_frames
        temporal_dropout_text = os.environ.get(
            "G1_SPATIAL_TEMPORAL_IMAGE_DROPOUT_PROBS",
            "" if g1_spatial_visual_history_frames == 1 else "0.15,0.10,0.0",
        )
        temporal_dropout = (
            [float(item.strip()) for item in temporal_dropout_text.split(",")]
            if temporal_dropout_text.strip()
            else []
        )
        if temporal_dropout and len(temporal_dropout) != g1_spatial_visual_history_frames:
            raise ValueError(
                "G1_SPATIAL_TEMPORAL_IMAGE_DROPOUT_PROBS must have one value "
                f"per visual frame; got {temporal_dropout}"
            )
        if any(value < 0.0 or value >= 1.0 for value in temporal_dropout):
            raise ValueError("Temporal image dropout probabilities must be in [0, 1)")
        if temporal_dropout and temporal_dropout[-1] != 0.0:
            raise ValueError("The current query image must never be dropped")
        config.model.g1_spatial_temporal_image_dropout_probs = temporal_dropout
        config.model.max_state_dim = env_int(
            "G1_SPATIAL_MAX_STATE_DIM",
            80 if use_g1_spatial_receding_v2 else config.model.max_state_dim,
        )
        config.model.max_action_dim = env_int("G1_SPATIAL_MAX_ACTION_DIM", 62)
        config.model.action_horizon = env_int(
            "G1_SPATIAL_ACTION_HORIZON",
            g1_spatial_expected_action_horizon if use_g1_spatial_receding_v2 else 15,
        )
        default_state_history_length = env_int_list_len("G1_SPATIAL_STATE_DELTA_INDICES", 5)
        config.model.state_history_length = env_int(
            "G1_SPATIAL_STATE_HISTORY_LENGTH",
            default_state_history_length,
        )
        config.data.allow_padding = env_bool("G1_SPATIAL_ALLOW_HISTORY_PADDING", True)
        config.model.g1_spatial_condition_dim = env_int(
            "G1_SPATIAL_CONDITION_DIM",
            79 if use_g1_spatial_receding_v2 else config.model.max_state_dim,
        )
        start, end = parse_slice(
            os.environ.get("G1_SPATIAL_CONDITION_SLICE"),
            config.model.g1_spatial_condition_dim,
        )
        config.model.g1_spatial_condition_state_start = start
        config.model.g1_spatial_condition_state_end = end
        config.model.g1_spatial_zero_init_conditioner = env_bool(
            "G1_SPATIAL_ZERO_INIT_CONDITIONER",
            True,
        )
        default_groups = {
            "future_heading_xy_world_z_key_pos": 18,
            "future_heading_key_rot": 24,
            "extra_control_target": 20,
        }
        config.model.g1_spatial_action_groups = json.loads(
            os.environ.get("G1_SPATIAL_ACTION_GROUPS_JSON", json.dumps(default_groups))
        )
        # The group mapping describes contiguous action slices. Keep its
        # intended insertion order as a separate list because HF config JSON
        # serialization sorts mapping keys before a checkpoint is reloaded.
        config.model.g1_spatial_action_group_order = list(config.model.g1_spatial_action_groups)
        config.model.g1_spatial_action_loss_weights = json.loads(
            os.environ.get(
                "G1_SPATIAL_ACTION_LOSS_WEIGHTS_JSON",
                json.dumps(
                    {
                        "future_heading_xy_world_z_key_pos": 1.0,
                        "future_heading_key_rot": 0.5,
                        "extra_control_target": 1.0,
                    }
                ),
            )
        )
        config.model.g1_spatial_require_full_horizon_supervision = env_bool(
            "G1_SPATIAL_REQUIRE_FULL_HORIZON_SUPERVISION",
            not use_g1_spatial_receding_v2,
        )
        config.model.g1_spatial_flow_loss_weight = env_float(
            "G1_SPATIAL_FLOW_LOSS_WEIGHT",
            0.0,
        )
        config.model.g1_spatial_quat_group = os.environ.get(
            "G1_SPATIAL_QUAT_GROUP",
            "future_heading_key_rot",
        )
        config.model.g1_spatial_quat_width = env_int("G1_SPATIAL_QUAT_WIDTH", 4)
        config.model.g1_spatial_state_rotation_start = env_int(
            "G1_SPATIAL_STATE_ROTATION_START", 47
        )
        config.model.g1_spatial_state_rotation_end = env_int("G1_SPATIAL_STATE_ROTATION_END", 71)
        config.model.g1_spatial_state_gravity_hands_only = env_bool(
            "G1_SPATIAL_STATE_GRAVITY_HANDS_ONLY"
        )
        config.model.g1_spatial_state_pelvis_anchor_pose = env_bool(
            "G1_SPATIAL_STATE_PELVIS_ANCHOR_POSE"
        )
        config.model.g1_spatial_state_measured_sixpoint_pose = env_bool(
            "G1_SPATIAL_STATE_MEASURED_SIXPOINT_POSE"
        )
        config.model.g1_spatial_state_body_joint_angles = env_bool(
            "G1_SPATIAL_STATE_BODY_JOINT_ANGLES"
        )
        if config.model.g1_spatial_state_body_joint_angles and (
            not config.model.g1_spatial_state_measured_sixpoint_pose
            or config.model.g1_spatial_condition_dim != 85
            or config.model.max_state_dim < 85
        ):
            raise ValueError(
                "Deduplicated state85 requires measured six points and max_state_dim>=85"
            )
        config.model.g1_spatial_rtc_action_prior = env_bool("G1_SPATIAL_RTC_ACTION_PRIOR")
        config.model.g1_spatial_self_forcing_anchor = env_bool("G1_SPATIAL_SELF_FORCING_ANCHOR")
        config.model.g1_spatial_previous_noise_anchor = env_bool("G1_SPATIAL_PREVIOUS_NOISE_ANCHOR")
        config.model.g1_spatial_previous_noise_require_data_std = env_bool(
            "G1_SPATIAL_PREVIOUS_NOISE_REQUIRE_DATA_STD"
        )
        config.model.g1_spatial_unified_temporal_consistency = env_bool(
            "G1_SPATIAL_UNIFIED_TEMPORAL_CONSISTENCY"
        )
        config.model.g1_spatial_unified_temporal_loss_weight = env_float(
            "G1_SPATIAL_UNIFIED_TEMPORAL_LOSS_WEIGHT", 0.01
        )
        config.model.g1_spatial_unified_temporal_max_total_fraction = 0.20
        config.model.g1_spatial_unified_temporal_derivatives_only = env_bool(
            "G1_SPATIAL_UNIFIED_TEMPORAL_DERIVATIVES_ONLY"
        )
        config.model.g1_spatial_unified_temporal_cross_query = env_bool(
            "G1_SPATIAL_UNIFIED_TEMPORAL_CROSS_QUERY"
        )
        if (
            config.model.g1_spatial_unified_temporal_cross_query
            and not config.model.g1_spatial_unified_temporal_consistency
        ):
            raise ValueError("Cross-query temporal budget requires unified temporal loss")
        if (
            config.model.g1_spatial_state_measured_sixpoint_pose
            and not config.model.g1_spatial_state_pelvis_anchor_pose
        ):
            raise ValueError("Measured six-point state requires current ground-anchor state27")
        if (
            config.model.g1_spatial_unified_temporal_consistency
            and config.model.g1_spatial_rtc_enabled
            and not config.model.g1_spatial_rtc_action_prior
        ):
            raise ValueError("Unified temporal profile requires the matching action-prior bridge")
        from gr00t.data.state_action.g1_state_noise import validate_state_noise

        config.model.g1_spatial_state_noise = validate_state_noise(
            __import__("json").loads(os.environ.get("G1_SPATIAL_STATE_NOISE_JSON", "{}"))
        )
        if (
            config.model.g1_spatial_state_noise
            and not config.model.g1_spatial_state_pelvis_anchor_pose
        ):
            raise ValueError("Physical state noise requires current ground-anchor state27")
        if (
            config.model.g1_spatial_state_pelvis_anchor_pose
            and not config.model.g1_spatial_state_gravity_hands_only
        ):
            raise ValueError("Ground-anchor state30 requires measured gravity/hands")
        config.model.g1_spatial_rotation_flow_reference = (
            "identity"
            if config.model.g1_spatial_state_gravity_hands_only
            else "measured_key_rotations"
        )
        config.model.g1_spatial_query_anchor_source = os.environ.get(
            "G1_SPATIAL_QUERY_ANCHOR_SOURCE", "measured_pelvis"
        )
        if config.model.g1_spatial_query_anchor_source not in (
            "measured_pelvis",
            "reference_pelvis",
        ):
            raise ValueError("Unknown G1_SPATIAL_QUERY_ANCHOR_SOURCE")
        config.model.g1_spatial_state_gripper_start = env_int("G1_SPATIAL_STATE_GRIPPER_START", 77)
        config.model.g1_spatial_state_gripper_end = env_int("G1_SPATIAL_STATE_GRIPPER_END", 79)
        config.model.g1_spatial_rotation_base_noise_std_rad = env_float(
            "G1_SPATIAL_ROTATION_BASE_NOISE_STD_RAD", 0.5
        )
        config.model.g1_spatial_project_quat_actions = env_bool(
            "G1_SPATIAL_PROJECT_QUAT_ACTIONS",
            True,
        )
        config.model.g1_spatial_physics_loss_weight = env_float(
            "G1_SPATIAL_PHYSICS_LOSS_WEIGHT",
            0.05,
        )
        config.model.g1_spatial_quat_unit_loss_weight = env_float(
            "G1_SPATIAL_QUAT_UNIT_LOSS_WEIGHT",
            0.0,
        )
        config.model.g1_spatial_quat_smooth_loss_weight = env_float(
            "G1_SPATIAL_QUAT_SMOOTH_LOSS_WEIGHT",
            0.0,
        )
        config.model.g1_spatial_temporal_accel_loss_weight = env_float(
            "G1_SPATIAL_TEMPORAL_ACCEL_LOSS_WEIGHT",
            1e-6 if use_g1_spatial_receding_v2 else 0.01,
        )
        config.model.g1_spatial_keypoint_position_loss_weight = env_float(
            "G1_SPATIAL_KEYPOINT_POSITION_LOSS_WEIGHT",
            8.5,
        )
        config.model.g1_spatial_keypoint_pair_loss_weight = env_float(
            "G1_SPATIAL_KEYPOINT_PAIR_LOSS_WEIGHT",
            0.25,
        )
        config.model.g1_spatial_rotation_geodesic_loss_weight = env_float(
            "G1_SPATIAL_ROTATION_GEODESIC_LOSS_WEIGHT",
            0.10,
        )
        config.model.g1_spatial_rotation_flow_loss_weight = env_float(
            "G1_SPATIAL_ROTATION_FLOW_LOSS_WEIGHT",
            0.0 if use_g1_spatial_residual_previous40 else 1.0,
        )
        if (
            use_g1_spatial_residual_previous40
            and config.model.g1_spatial_rotation_flow_loss_weight != 0.0
        ):
            raise ValueError(
                "Residual Spatial v2 uses physical-space SO(3) supervision; "
                "G1_SPATIAL_ROTATION_FLOW_LOSS_WEIGHT must be 0"
            )
        config.model.g1_spatial_rotation_relative_loss_weight = env_float(
            "G1_SPATIAL_ROTATION_RELATIVE_LOSS_WEIGHT",
            0.05,
        )
        config.model.g1_spatial_rotation_quat_norm_loss_weight = env_float(
            "G1_SPATIAL_ROTATION_QUAT_NORM_LOSS_WEIGHT",
            0.0,
        )
        config.model.g1_spatial_extra_control_loss_weight = env_float(
            "G1_SPATIAL_EXTRA_CONTROL_LOSS_WEIGHT",
            1.0,
        )
        config.model.g1_spatial_extra_control_wrist_dim = env_int(
            "G1_SPATIAL_EXTRA_CONTROL_WRIST_DIM",
            6,
        )
        config.model.g1_spatial_extra_control_wrist_loss_weight = env_float(
            "G1_SPATIAL_EXTRA_CONTROL_WRIST_LOSS_WEIGHT",
            1.0,
        )
        config.model.g1_spatial_hand_joint_loss_weight = env_float(
            "G1_SPATIAL_HAND_JOINT_LOSS_WEIGHT",
            1.0,
        )
        config.model.g1_spatial_reference_step_s = env_float(
            "G1_SPATIAL_REFERENCE_STEP_S",
            0.02 if use_g1_spatial_receding_v2 else 0.1,
        )
        config.model.g1_spatial_consistency_position_tolerance_m = env_float(
            "G1_SPATIAL_CONSISTENCY_POSITION_TOLERANCE_M",
            0.01,
        )
        config.model.g1_spatial_consistency_rotation_tolerance_rad = math.radians(
            env_float("G1_SPATIAL_CONSISTENCY_ROTATION_TOLERANCE_DEG", 2.0)
        )
        config.model.g1_spatial_consistency_wrist_tolerance_rad = env_float(
            "G1_SPATIAL_CONSISTENCY_WRIST_TOLERANCE_RAD",
            0.03,
        )
        config.model.g1_spatial_consistency_hand_joint_tolerance_rad = env_float(
            "G1_SPATIAL_CONSISTENCY_HAND_JOINT_TOLERANCE_RAD",
            0.10,
        )
        config.model.g1_spatial_consistency_decay_s = env_float(
            "G1_SPATIAL_CONSISTENCY_DECAY_S",
            0.5,
        )
        config.model.g1_spatial_consistency_activation_step = env_int(
            "G1_SPATIAL_CONSISTENCY_ACTIVATION_STEP",
            20 if use_g1_spatial_residual_previous40 else -1,
        )
        config.model.g1_spatial_consistency_pre_activation_weight = env_float(
            "G1_SPATIAL_CONSISTENCY_PRE_ACTIVATION_WEIGHT",
            0.25 if use_g1_spatial_residual_previous40 else 1.0,
        )
        if not 0.0 <= config.model.g1_spatial_consistency_pre_activation_weight <= 1.0:
            raise ValueError("G1_SPATIAL_CONSISTENCY_PRE_ACTIVATION_WEIGHT must be in [0,1]")
        if (
            use_g1_spatial_residual_previous40
            and config.model.g1_spatial_consistency_activation_step != 20
        ):
            raise ValueError(
                "Residual previous40 uses rows old[20:60] <-> current[0:40], so "
                "G1_SPATIAL_CONSISTENCY_ACTIVATION_STEP must be 20"
            )
        derivative_consistency_fields = (
            (
                "g1_spatial_consistency_position_velocity_tolerance_m_s",
                "G1_SPATIAL_CONSISTENCY_POSITION_VELOCITY_TOLERANCE_M_S",
                0.10,
            ),
            (
                "g1_spatial_consistency_position_acceleration_tolerance_m_s2",
                "G1_SPATIAL_CONSISTENCY_POSITION_ACCELERATION_TOLERANCE_M_S2",
                1.0,
            ),
            (
                "g1_spatial_consistency_rotation_velocity_tolerance_rad_s",
                "G1_SPATIAL_CONSISTENCY_ROTATION_VELOCITY_TOLERANCE_RAD_S",
                0.35,
            ),
            (
                "g1_spatial_consistency_position_velocity_loss_weight",
                "G1_SPATIAL_CONSISTENCY_POSITION_VELOCITY_LOSS_WEIGHT",
                0.002 if use_g1_spatial_residual_previous40 else 0.0,
            ),
            (
                "g1_spatial_consistency_position_acceleration_loss_weight",
                "G1_SPATIAL_CONSISTENCY_POSITION_ACCELERATION_LOSS_WEIGHT",
                0.001 if use_g1_spatial_residual_previous40 else 0.0,
            ),
            (
                "g1_spatial_consistency_rotation_velocity_loss_weight",
                "G1_SPATIAL_CONSISTENCY_ROTATION_VELOCITY_LOSS_WEIGHT",
                0.002 if use_g1_spatial_residual_previous40 else 0.0,
            ),
        )
        for field_name, env_name, default in derivative_consistency_fields:
            value = env_float(env_name, default)
            if value < 0.0:
                raise ValueError(f"{env_name} must be non-negative, got {value}")
            setattr(config.model, field_name, value)
        config.model.g1_spatial_consistency_position_loss_weight = env_float(
            "G1_SPATIAL_CONSISTENCY_POSITION_LOSS_WEIGHT",
            0.05,
        )
        config.model.g1_spatial_consistency_rotation_loss_weight = env_float(
            "G1_SPATIAL_CONSISTENCY_ROTATION_LOSS_WEIGHT",
            0.05,
        )
        config.model.g1_spatial_consistency_wrist_loss_weight = env_float(
            "G1_SPATIAL_CONSISTENCY_WRIST_LOSS_WEIGHT",
            0.05,
        )
        config.model.g1_spatial_consistency_hand_joint_loss_weight = env_float(
            "G1_SPATIAL_CONSISTENCY_HAND_JOINT_LOSS_WEIGHT",
            0.02,
        )
        config.model.g1_spatial_consistency_warmup_steps = env_int(
            "G1_SPATIAL_CONSISTENCY_WARMUP_STEPS",
            0,
        )
        config.model.g1_spatial_consistency_ramp_steps = env_int(
            "G1_SPATIAL_CONSISTENCY_RAMP_STEPS",
            0,
        )
        config.model.g1_spatial_consistency_max_primary_fraction = env_float(
            "G1_SPATIAL_CONSISTENCY_MAX_PRIMARY_FRACTION",
            0.0,
        )
        config.model.g1_spatial_log_unoptimized_flow_diagnostics = env_bool(
            "G1_SPATIAL_LOG_UNOPTIMIZED_FLOW_DIAGNOSTICS",
            False,
        )
        config.model.use_relative_action = env_bool("G1_SPATIAL_USE_RELATIVE_ACTION", False)
        if use_g1_spatial_receding_v2:
            expected_groups = {
                "future_heading_xy_world_z_key_pos": 18,
                "future_heading_key_rot": 24,
                "extra_control_target": 20,
            }
            expected_history = env_int_list_len("G1_SPATIAL_STATE_DELTA_INDICES", 5)
            if expected_history not in (1, 3, 5):
                raise ValueError("Spatial state supports explicit history1,3or legacy5frames")
            if config.model.g1_spatial_state_pelvis_anchor_pose and expected_history != 1:
                if (
                    not config.model.g1_spatial_state_measured_sixpoint_pose
                    or expected_history != 3
                ):
                    raise ValueError("Ground-anchor history3 requires measured state69")
            checks = {
                "max_action_dim": (config.model.max_action_dim, 62),
                "action_horizon": (
                    config.model.action_horizon,
                    g1_spatial_expected_action_horizon,
                ),
                "state_history_length": (config.model.state_history_length, expected_history),
                "g1_spatial_condition_dim": (
                    config.model.g1_spatial_condition_dim,
                    85
                    if config.model.g1_spatial_state_body_joint_angles
                    else 69
                    if config.model.g1_spatial_state_measured_sixpoint_pose
                    else 27
                    if config.model.g1_spatial_state_pelvis_anchor_pose
                    else 23
                    if env_bool("G1_SPATIAL_STATE_GRAVITY_HANDS_ONLY")
                    else 76
                    if env_bool("G1_SPATIAL_STATE_POSITION_ROTATION_ONLY")
                    else 79,
                ),
                "g1_spatial_reference_step_s": (
                    config.model.g1_spatial_reference_step_s,
                    0.02,
                ),
            }
            invalid = {
                name: {"actual": actual, "expected": expected}
                for name, (actual, expected) in checks.items()
                if actual != expected
            }
            if invalid:
                raise ValueError(f"Spatial receding v2 fixed ABI mismatch: {invalid}")
            if config.model.g1_spatial_action_groups != expected_groups:
                raise ValueError("Spatial receding v2 action groups must be exactly 18+24+20")
            previous_dropout = float(config.model.g1_spatial_previous_chunk_dropout_prob)
            if not 0.0 <= previous_dropout < 1.0:
                raise ValueError("G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB must be in [0,1)")

    config.training.experiment_name = ft_config.experiment_name
    config.training.start_from_checkpoint = ft_config.base_model_path
    config.training.optim = "adamw_torch"
    config.training.global_batch_size = ft_config.global_batch_size
    config.training.dataloader_num_workers = ft_config.dataloader_num_workers
    config.training.learning_rate = ft_config.learning_rate
    config.training.lr_scheduler_type = ft_config.lr_scheduler_type
    config.training.lr_scheduler_min_lr = ft_config.lr_scheduler_min_lr
    config.training.gradient_accumulation_steps = ft_config.gradient_accumulation_steps
    if os.environ.get("GROOT_FULL_MODEL_FINETUNE") == "1":
        assert (
            ft_config.tune_llm
            and ft_config.tune_visual
            and ft_config.tune_projector
            and ft_config.tune_diffusion_model
        )
        assert config.model.state_history_length == 1
        config.training.gradient_checkpointing = True
    config.training.output_dir = ft_config.output_dir
    config.training.logging_steps = env_int(
        "LOGGING_STEPS",
        config.training.logging_steps,
    )
    config.training.save_steps = ft_config.save_steps
    config.training.save_total_limit = ft_config.save_total_limit
    config.training.num_gpus = ft_config.num_gpus
    config.training.use_ddp = ft_config.use_ddp
    config.training.use_wandb = ft_config.use_wandb
    config.training.max_steps = ft_config.max_steps
    config.training.weight_decay = ft_config.weight_decay
    config.training.warmup_ratio = ft_config.warmup_ratio
    config.training.wandb_project = ft_config.wandb_project

    config.data.shard_size = ft_config.shard_size
    config.data.episode_sampling_rate = ft_config.episode_sampling_rate
    config.data.num_shards_per_epoch = ft_config.num_shards_per_epoch
    config.data.ds_weights_alpha = ft_config.ds_weights_alpha

    config.training.save_only_model = ft_config.save_only_model
    config.training.resume_from_checkpoint = ft_config.resume_from_checkpoint
    config.training.skip_weight_loading = ft_config.skip_weight_loading

    run(config)
