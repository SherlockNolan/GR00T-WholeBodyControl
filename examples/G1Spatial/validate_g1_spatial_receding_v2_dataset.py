#!/usr/bin/env python3
"""Fail-closed preflight for the independent G1 Spatial v2 dataset ABI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_GROUPS = {
    "future_heading_xy_world_z_key_pos": 18,
    "future_heading_key_rot": 24,
    "extra_control_target": 20,
}
EXPECTED_STATE_GROUPS = {
    "proprio": 29,
    "heading_xy_world_z_key_pos": 18,
    "heading_key_rot": 24,
    "wrist_pos": 6,
    "gripper_state": 2,
}
POSITION_ROTATION_ONLY = os.environ.get("G1_SPATIAL_STATE_POSITION_ROTATION_ONLY") == "1"
GRAVITY_HANDS_ONLY = os.environ.get("G1_SPATIAL_STATE_GRAVITY_HANDS_ONLY") == "1"
MEASURED_SIXPOINT_POSE = os.environ.get("G1_SPATIAL_STATE_MEASURED_SIXPOINT_POSE") == "1"
PELVIS_ANCHOR_POSE = os.environ.get("G1_SPATIAL_STATE_PELVIS_ANCHOR_POSE") == "1"
BODY_JOINT_ANGLES = os.environ.get("G1_SPATIAL_STATE_BODY_JOINT_ANGLES") == "1"
STATE_HISTORY = int(os.environ.get("G1_SPATIAL_STATE_HISTORY_LENGTH", "1"))
if PELVIS_ANCHOR_POSE and not GRAVITY_HANDS_ONLY:
    raise ValueError("Ground-anchor state27 requires the reduced measured-hands profile selector")
if POSITION_ROTATION_ONLY:
    EXPECTED_STATE_GROUPS["proprio"] = 26
if GRAVITY_HANDS_ONLY:
    EXPECTED_STATE_GROUPS = {"proprio": 3, "wrist_pos": 6, "hand_joint_pos": 14}
    if PELVIS_ANCHOR_POSE:
        EXPECTED_STATE_GROUPS = {"wrist_pos": 6, "hand_joint_pos": 14}
        EXPECTED_STATE_GROUPS.update(pelvis_heading_xy_world_z_pos=3, pelvis_heading_rot=4)
        if MEASURED_SIXPOINT_POSE:
            EXPECTED_STATE_GROUPS.update(measured_key_pos=18, measured_key_rot=24)
        if BODY_JOINT_ANGLES:
            if not MEASURED_SIXPOINT_POSE:
                raise ValueError("State85 requires measured six points")
            EXPECTED_STATE_GROUPS = dict(
                wrist_pos=6,
                hand_joint_pos=14,
                measured_key_pos=18,
                measured_key_rot=24,
                body_joint_pos=23,
            )

TRACKER_WINDOW_HORIZON = int(os.environ.get("G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON", "10"))
if TRACKER_WINDOW_HORIZON not in (10, 20, 30):
    raise ValueError("Spatial v2 tracker horizon must be 10, 20 or 30")
ACTION_HORIZON = 60 + TRACKER_WINDOW_HORIZON - 10
HORIZON_SUFFIX = (
    "" if TRACKER_WINDOW_HORIZON == 10 else f"_{ACTION_HORIZON}x{TRACKER_WINDOW_HORIZON}"
)
EXPECTED = {
    "schema": f"g1_groot_spatial_receding_horizon_v2_hand_joints{HORIZON_SUFFIX}",
    "reference_dt_s": 0.02,
    "vla_prediction_horizon": ACTION_HORIZON,
    "vla_query_interval_steps": 20,
    "action_step_dim": 62,
    "action_shape": [ACTION_HORIZON, 62],
    "quat_order": "xyzw",
    "position_xy_frame": "query_pelvis_heading_relative",
    "position_z_frame": "mujoco_world",
    "tracker_window_horizon": TRACKER_WINDOW_HORIZON,
    "tracker_window_includes_current": True,
}
PREVIOUS_SCHEMA = (
    f"g1_groot_spatial_receding_horizon_v2_hand_joints{HORIZON_SUFFIX}_previous_chunk_v1"
)
PREVIOUS_KEYS = (
    "g1_spatial_previous_chunk_aligned_action",
    "g1_spatial_previous_chunk_valid_mask",
    "g1_spatial_previous_chunk_available",
)
RESIDUAL_PREVIOUS_SCHEMA = (
    "g1_groot_spatial_receding_horizon_v2_hand_joints_previous_chunk_residual_v2"
)
RESIDUAL_PREVIOUS_ABI = "aligned_overlap40_right_trivialized_so3_residual_v2"
ABSOLUTE_PREVIOUS40_SCHEMA = (
    "g1_groot_spatial_receding_horizon_v2_hand_joints_previous40_absolute_v1"
)
ABSOLUTE_PREVIOUS40_ABI = "aligned_overlap40_absolute_output_v1"
RESIDUAL_PREVIOUS_KEYS = (
    "g1_spatial_residual_previous_chunk_aligned_action",
    "g1_spatial_residual_previous_chunk_valid_mask",
    "g1_spatial_residual_previous_chunk_available",
)


def _read_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _dense_array(value, *, dtype) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype == object:
        array = np.stack([_dense_array(item, dtype=dtype) for item in value], axis=0)
    return array.astype(dtype, copy=False)


def _validate_query_anchored_timeline(dataset: Path) -> None:
    """Fail closed if observation rows and dense targets use different clocks.

    Dataset row ``i`` is the observation captured at query step ``q_i``.  Its
    action row zero is also anchored at ``q_i``; deployment waits for the next
    20-tick boundary and starts consuming this same prediction at action row
    20.  The exporter must therefore never pre-shift labels by the nominal
    inference/update delay.
    """

    parquet_paths = sorted((dataset / "data").glob("chunk-*/episode_*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"Spatial v2 dataset has no parquet episodes: {dataset}")
    columns = [
        "frame_index",
        "timestamp",
        "g1_spatial_v2_query_control_step",
        "g1_spatial_v2_query_time_s",
        "g1_spatial_v2_row_time_s",
    ]
    row_offsets = np.arange(ACTION_HORIZON, dtype=np.float64) * 0.02
    for path in parquet_paths:
        frame = pd.read_parquet(path, columns=columns)
        if frame.empty:
            raise ValueError(f"Spatial v2 episode is empty: {path}")
        frame_index = frame["frame_index"].to_numpy(dtype=np.int64)
        if not np.array_equal(frame_index, np.arange(len(frame), dtype=np.int64)):
            raise ValueError(f"non-contiguous 2.5 Hz frame indices in {path}")
        query_step = frame["g1_spatial_v2_query_control_step"].to_numpy(dtype=np.int64)
        if len(query_step) > 1 and not np.all(np.diff(query_step) == 20):
            raise ValueError(f"query cadence is not exactly 20 control ticks in {path}")
        query_time = frame["g1_spatial_v2_query_time_s"].to_numpy(dtype=np.float64)
        expected_query_time = query_step.astype(np.float64) * 0.02
        if not np.allclose(query_time, expected_query_time, rtol=0.0, atol=5e-5):
            raise ValueError(f"query step/time mismatch in {path}")
        video_time = frame["timestamp"].to_numpy(dtype=np.float64)
        if not np.allclose(video_time, frame_index / 2.5, rtol=0.0, atol=5e-5):
            raise ValueError(f"video row timestamp is not on the 2.5 Hz query clock in {path}")
        row_time = np.stack(frame["g1_spatial_v2_row_time_s"].to_numpy()).astype(
            np.float64, copy=False
        )
        expected_row_time = query_time[:, None] + row_offsets[None, :]
        if row_time.shape != expected_row_time.shape or not np.allclose(
            row_time, expected_row_time, rtol=0.0, atol=5e-5
        ):
            raise ValueError(
                f"dense action is not query-anchored at row zero with 20 ms spacing in {path}"
            )


def validate_dataset(
    dataset: Path,
    *,
    previous_chunk_conditioning: bool = False,
    residual_previous40: bool = False,
    absolute_previous40: bool = False,
) -> dict:
    dataset = dataset.expanduser().resolve()
    manifest_path = dataset / "meta" / "g1_spatial_receding_v2_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Spatial v2 dataset manifest is missing: {manifest_path}; refusing a v1 dataset"
        )
    manifest = _read_json(manifest_path)
    expected_anchor = os.environ.get("G1_SPATIAL_QUERY_ANCHOR_SOURCE", "measured_pelvis")
    if expected_anchor not in ("measured_pelvis", "reference_pelvis"):
        raise ValueError("Unknown G1_SPATIAL_QUERY_ANCHOR_SOURCE")
    if manifest.get("query_anchor_source", "measured_pelvis") != expected_anchor:
        raise ValueError("Dataset/training query_anchor_source mismatch")
    expected_contract = dict(EXPECTED)
    allow_unused_previous_superset = os.environ.get(
        "G1_SPATIAL_ALLOW_UNUSED_PREVIOUS_DATASET_FIELDS", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}
    if residual_previous40 and absolute_previous40:
        raise ValueError("residual and absolute previous40 modes are mutually exclusive")
    overlap40_condition = residual_previous40 or absolute_previous40
    legacy_absolute_storage = bool(
        absolute_previous40 and manifest.get("schema") == RESIDUAL_PREVIOUS_SCHEMA
    )
    if overlap40_condition:
        if not previous_chunk_conditioning:
            raise ValueError("previous40 requires previous-chunk conditioning")
        if TRACKER_WINDOW_HORIZON != 10 or ACTION_HORIZON != 60:
            raise ValueError("previous40 is an H60/tracker10-only dataset ABI")
        expected_contract["schema"] = (
            RESIDUAL_PREVIOUS_SCHEMA
            if residual_previous40 or legacy_absolute_storage
            else ABSOLUTE_PREVIOUS40_SCHEMA
        )
    elif previous_chunk_conditioning:
        expected_contract["schema"] = PREVIOUS_SCHEMA
    if (
        allow_unused_previous_superset
        and not previous_chunk_conditioning
        and manifest.get("schema") == ABSOLUTE_PREVIOUS40_SCHEMA
    ):
        # The physical state/action tensors are byte-identical across these
        # dataset ABIs.  A no-previous model may read the existing absolute
        # previous40 dataset as a strict storage superset; its modality config
        # does not request or collate any previous-chunk columns.
        expected_contract.pop("schema")
    for key, expected in expected_contract.items():
        actual = manifest.get(key)
        if isinstance(expected, float):
            valid = actual is not None and abs(float(actual) - expected) <= 1e-9
        else:
            valid = actual == expected
        if not valid:
            raise ValueError(f"dataset {key}={actual!r}; expected {expected!r}")
    if residual_previous40 or legacy_absolute_storage:
        previous_checks = {
            "previous_chunk_conditioning": True,
            "g1_spatial_residual_previous40": True,
            "previous_chunk_abi": RESIDUAL_PREVIOUS_ABI,
            "previous_chunk_alignment": "previous_rows_20_59_to_current_rows_0_39",
            "previous_chunk_frame": "current_query_pelvis_heading_xy_world_z",
            "previous_chunk_shape": [40, 62],
            "previous_chunk_valid_prefix_steps": 40,
            "residual_base_shape": [60, 62],
            "residual_base_extension": "endpoint_hold_last_valid",
            "action_output_semantics": "absolute_after_residual_reconstruction",
            "position_residual_composition": "additive",
            "extra_control_residual_composition": "additive",
            "rotation_residual_composition": (
                "right_trivialized_q_absolute_equals_q_base_times_q_delta_xyzw"
            ),
            "rotation_residual_target": ("q_delta_equals_inverse_q_base_mul_q_target_xyzw"),
        }
        for key, expected in previous_checks.items():
            if manifest.get(key) != expected:
                raise ValueError(f"dataset {key}={manifest.get(key)!r}; expected {expected!r}")
    elif absolute_previous40:
        previous_checks = {
            "previous_chunk_conditioning": True,
            "g1_spatial_residual_previous40": False,
            "g1_spatial_absolute_previous40": True,
            "previous_chunk_abi": ABSOLUTE_PREVIOUS40_ABI,
            "previous_chunk_alignment": "previous_rows_20_59_to_current_rows_0_39",
            "previous_chunk_frame": "current_query_pelvis_heading_xy_world_z",
            "previous_chunk_shape": [40, 62],
            "previous_chunk_valid_prefix_steps": 40,
            "action_output_semantics": "absolute_direct_prediction",
        }
        for key, expected in previous_checks.items():
            if manifest.get(key) != expected:
                raise ValueError(f"dataset {key}={manifest.get(key)!r}; expected {expected!r}")
        residual_only = {
            "residual_base_shape",
            "residual_base_extension",
            "position_residual_composition",
            "extra_control_residual_composition",
            "rotation_residual_composition",
            "rotation_residual_target",
        }
        present = sorted(residual_only.intersection(manifest))
        if present:
            raise ValueError(
                f"absolute previous40 dataset contains residual-only fields: {present}"
            )
    elif previous_chunk_conditioning:
        previous_checks = {
            "previous_chunk_conditioning": True,
            "previous_chunk_alignment": (
                f"previous_rows_20_{ACTION_HORIZON - 1}_to_current_rows_0_{ACTION_HORIZON - 21}"
            ),
            "previous_chunk_frame": "current_query_pelvis_heading_xy_world_z",
            "previous_chunk_shape": [ACTION_HORIZON, 62],
            "previous_chunk_valid_prefix_steps": ACTION_HORIZON - 20,
        }
        for key, expected in previous_checks.items():
            if manifest.get(key) != expected:
                raise ValueError(f"dataset {key}={manifest.get(key)!r}; expected {expected!r}")
    manifest_action_groups = manifest.get("action_groups")
    if (
        not isinstance(manifest_action_groups, dict)
        or manifest_action_groups != EXPECTED_GROUPS
        or list(manifest_action_groups) != list(EXPECTED_GROUPS)
    ):
        raise ValueError(
            f"dataset action_groups={manifest.get('action_groups')!r}; expected {EXPECTED_GROUPS!r}"
        )
    if POSITION_ROTATION_ONLY:
        if (
            manifest.get("state_profile") != "position_rotation_only_v1"
            or manifest.get("effective_state_dim") != 76
            or manifest.get("state_contains_velocity") is not False
            or manifest.get("state_history") != 1
        ):
            raise ValueError("Expected explicit current-only position/rotation76 state manifest")
    if GRAVITY_HANDS_ONLY:
        profile = (
            "hands_measured_sixpoint_body_joint_ground85_v1"
            if BODY_JOINT_ANGLES
            else "hands_pelvis_measured_sixpoint_ground69_v1"
            if MEASURED_SIXPOINT_POSE
            else "hands_pelvis_ground27_v1"
            if PELVIS_ANCHOR_POSE
            else "gravity_hands_joint23_v1"
        )
        width = (
            85
            if BODY_JOINT_ANGLES
            else 69
            if MEASURED_SIXPOINT_POSE
            else 27
            if PELVIS_ANCHOR_POSE
            else 23
        )
        if (
            manifest.get("state_profile") != profile
            or manifest.get("effective_state_dim") != width
            or manifest.get("state_contains_velocity") is not False
            or manifest.get("state_history") != STATE_HISTORY
            or manifest.get("state_contains_keypoint_pose") is not MEASURED_SIXPOINT_POSE
            or manifest.get("state_measured_hand_joint_angles") is not True
            or manifest.get("rotation_flow_reference") != "identity"
        ):
            raise ValueError("Expected explicit measured gravity/wrist/finger23 state manifest")
        if STATE_HISTORY != 1 and not (STATE_HISTORY == 3 and MEASURED_SIXPOINT_POSE):
            raise ValueError(
                "Measured state history requires1 or explicit three-frame six-point profile"
            )
        if BODY_JOINT_ANGLES and (
            manifest.get("state_contains_independent_pelvis_pose") is not False
            or manifest.get("state_contains_body_joint_angles") is not True
        ):
            raise ValueError("State85 must deduplicate pelvis and retain measured body joints")
        if PELVIS_ANCHOR_POSE and (
            manifest.get("state_contains_pelvis_anchor_pose") is not True
            or manifest.get("state_pose_anchor_frame") != "query_ground_xy_yaw_v1"
            or manifest.get("state_pose_anchor_z") != 0.0
            or manifest.get("state_pelvis_quat_order") != "xyzw"
            or manifest.get("state_pose_history_frame") != "current_query_ground_anchor"
            or manifest.get("state_contains_projected_gravity") is not False
        ):
            raise ValueError("State27 must use current-only ground XY/yaw pose without gravity")
    manifest_state_groups = manifest.get("state_groups")
    if (
        not isinstance(manifest_state_groups, dict)
        or manifest_state_groups != EXPECTED_STATE_GROUPS
        or list(manifest_state_groups) != list(EXPECTED_STATE_GROUPS)
    ):
        raise ValueError(
            f"dataset state_groups={manifest_state_groups!r}; expected {EXPECTED_STATE_GROUPS!r}"
        )
    modality = _read_json(dataset / "meta" / "modality.json")
    action = modality.get("action", {})
    if list(action) != list(EXPECTED_GROUPS):
        raise ValueError(f"modality action order={list(action)}; expected {list(EXPECTED_GROUPS)}")
    for name, width in EXPECTED_GROUPS.items():
        entry = action[name]
        if int(entry.get("end", -1)) - int(entry.get("start", -1)) != width:
            raise ValueError(f"modality width for {name!r} is not {width}")
    state = modality.get("state", {})
    if list(state) != list(EXPECTED_STATE_GROUPS):
        raise ValueError(
            f"modality state order={list(state)}; expected {list(EXPECTED_STATE_GROUPS)}"
        )
    for name, width in EXPECTED_STATE_GROUPS.items():
        entry = state[name]
        if int(entry.get("end", -1)) - int(entry.get("start", -1)) != width:
            raise ValueError(f"modality width for state {name!r} is not {width}")
    info = _read_json(dataset / "meta" / "info.json")
    embedded = info.get("g1_spatial_receding_v2")
    if embedded != manifest:
        raise ValueError("info.json and the standalone Spatial v2 manifest disagree")
    stats = _read_json(dataset / "meta" / "stats.json")
    action_stats = stats.get("action")
    if not isinstance(action_stats, dict):
        raise ValueError("Spatial v2 dataset is missing action statistics")
    mask_audit = stats.get("g1_spatial_v2_action_mask_statistics")
    if not isinstance(mask_audit, dict) or mask_audit.get("mask_semantics") != (
        "valid_rows_only_across_samples_and_horizon"
    ):
        raise ValueError(
            "Spatial v2 action stats must exclude padded tails; "
            "do not overwrite them with generic gr00t.data.stats"
        )
    if int(mask_audit.get("valid_row_count", 0)) <= 0:
        raise ValueError("Spatial v2 masked action stats have no valid rows")
    for key in ("min", "max", "mean", "std", "q01", "q99"):
        value = action_stats.get(key)
        if not isinstance(value, list) or len(value) != 62:
            raise ValueError(f"Spatial v2 action stats {key!r} must have width 62")
    _validate_query_anchored_timeline(dataset)
    if previous_chunk_conditioning:
        previous_keys = (
            RESIDUAL_PREVIOUS_KEYS
            if residual_previous40 or legacy_absolute_storage
            else PREVIOUS_KEYS
        )
        previous_horizon = 40 if overlap40_condition else ACTION_HORIZON
        parquet = next(iter(sorted((dataset / "data").glob("chunk-*/episode_*.parquet"))))
        sample = pd.read_parquet(parquet, columns=list(previous_keys))
        for _, row in sample.iterrows():
            previous = _dense_array(row[previous_keys[0]], dtype=np.float32)
            mask = _dense_array(row[previous_keys[1]], dtype=bool).reshape(-1)
            available = bool(np.asarray(row[previous_keys[2]]).reshape(-1)[0])
            if previous.shape != (previous_horizon, 62) or mask.shape != (previous_horizon,):
                raise ValueError(f"invalid previous-chunk tensors in {parquet}")
            if (not overlap40_condition and mask[ACTION_HORIZON - 20 :].any()) or available != bool(
                mask.any()
            ):
                raise ValueError(f"invalid previous-chunk mask/availability in {parquet}")
    return manifest


def validate_base_model(path: Path) -> None:
    config_path = path.expanduser() / "config.json"
    if not config_path.is_file():
        return
    config = _read_json(config_path)
    is_v2 = bool(config.get("use_g1_spatial_receding_v2_head", False))
    is_legacy = bool(config.get("use_g1_spatial_ref_head", False)) and not is_v2
    if is_legacy:
        raise ValueError(
            f"{path} is a legacy Spatial v1 checkpoint; use native GR00T-N1.7 or an explicit v2 checkpoint"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True, type=Path)
    parser.add_argument("--base-model-path", type=Path)
    parser.add_argument(
        "--previous-chunk-conditioning",
        action="store_true",
        default=os.environ.get("G1_SPATIAL_PREVIOUS_CHUNK_CONDITIONING", "0").strip().lower()
        in {"1", "true", "yes", "on"},
    )
    parser.add_argument(
        "--residual-previous40",
        action="store_true",
        default=os.environ.get("G1_SPATIAL_RESIDUAL_PREVIOUS40", "0").strip().lower()
        in {"1", "true", "yes", "on"},
    )
    parser.add_argument(
        "--absolute-previous40",
        action="store_true",
        default=os.environ.get("G1_SPATIAL_ABSOLUTE_PREVIOUS40", "0").strip().lower()
        in {"1", "true", "yes", "on"},
    )
    args = parser.parse_args()
    manifest = validate_dataset(
        args.dataset_path,
        previous_chunk_conditioning=args.previous_chunk_conditioning,
        residual_previous40=args.residual_previous40,
        absolute_previous40=args.absolute_previous40,
    )
    if args.base_model_path is not None:
        validate_base_model(args.base_model_path)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
