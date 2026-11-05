"""Top-level Spatial VLA v2 ABI for receding-horizon trackers.

This contract is deliberately separate from the legacy 15-row fixed-window
controller.  Runtime, dataset exporters and checkpoint manifests import these
values instead of inferring them from a checkpoint or a legacy robot config.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from humanoidverse.utils.g1_receding_horizon_v2_contract import (
    FUTURE_REFERENCE_ROW_DIM,
    REFERENCE_DT_S,
    VLA_QUERY_INTERVAL_STEPS,
    contract_for_tracker_horizon,
)

# Keep 60/10 as the default ABI.  A new launcher may opt into 70/20 (or
# 80/30) before importing this module; no existing checkpoint or script changes
# meaning merely because support for a longer tracker was added.
TRACKER_WINDOW_HORIZON = int(os.environ.get("G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON", "10"))
LOWLEVEL_CONTRACT = contract_for_tracker_horizon(TRACKER_WINDOW_HORIZON)
LOWLEVEL_POLICY_ABI = LOWLEVEL_CONTRACT.lowlevel_policy_abi
VLA_PREDICTION_HORIZON = LOWLEVEL_CONTRACT.vla_prediction_horizon
_HORIZON_ABI_SUFFIX = (
    "" if TRACKER_WINDOW_HORIZON == 10 else f"_{VLA_PREDICTION_HORIZON}x{TRACKER_WINDOW_HORIZON}"
)

VLA_POLICY_ABI = f"g1_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}"
PREVIOUS_CHUNK_VLA_POLICY_ABI = (
    f"g1_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}_previous_chunk_v1"
)
RESIDUAL_PREVIOUS_CHUNK_VLA_POLICY_ABI = (
    f"g1_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}_previous_chunk_residual_v2"
)
ABSOLUTE_PREVIOUS40_VLA_POLICY_ABI = (
    f"g1_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}_previous40_absolute_v1"
)
TEMPORAL3_VLA_POLICY_ABI = (
    f"g1_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}_temporal3_v1"
)
TEMPORAL3_PREVIOUS_CHUNK_VLA_POLICY_ABI = (
    f"g1_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}_temporal3_previous_chunk_v1"
)
TEMPORAL3_RESIDUAL_PREVIOUS_CHUNK_VLA_POLICY_ABI = (
    f"g1_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}_"
    "temporal3_previous_chunk_residual_v2"
)
TEMPORAL3_ABSOLUTE_PREVIOUS40_VLA_POLICY_ABI = (
    f"g1_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}_"
    "temporal3_previous40_absolute_v1"
)
DATASET_SCHEMA = f"g1_groot_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}"
PREVIOUS_CHUNK_DATASET_SCHEMA = (
    f"g1_groot_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}_previous_chunk_v1"
)
RESIDUAL_PREVIOUS_CHUNK_DATASET_SCHEMA = (
    f"g1_groot_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}_"
    "previous_chunk_residual_v2"
)
ABSOLUTE_PREVIOUS40_DATASET_SCHEMA = (
    f"g1_groot_spatial_receding_horizon_v2_hand_joints{_HORIZON_ABI_SUFFIX}_previous40_absolute_v1"
)
PREVIOUS_CHUNK_CONDITION_KEY = "g1_spatial_previous_chunk_aligned_action"
PREVIOUS_CHUNK_VALID_MASK_KEY = "g1_spatial_previous_chunk_valid_mask"
PREVIOUS_CHUNK_AVAILABLE_KEY = "g1_spatial_previous_chunk_available"
RESIDUAL_PREVIOUS_CHUNK_CONDITION_KEY = "g1_spatial_residual_previous_chunk_aligned_action"
RESIDUAL_PREVIOUS_CHUNK_VALID_MASK_KEY = "g1_spatial_residual_previous_chunk_valid_mask"
RESIDUAL_PREVIOUS_CHUNK_AVAILABLE_KEY = "g1_spatial_residual_previous_chunk_available"
RESIDUAL_PREVIOUS_CHUNK_ABI = "aligned_overlap40_right_trivialized_so3_residual_v2"
ABSOLUTE_PREVIOUS40_ABI = "aligned_overlap40_absolute_output_v1"
QUATERNION_ORDER = "xyzw"
POSITION_XY_FRAME = "query_pelvis_heading_relative"
QUERY_ANCHOR_SOURCES = ("measured_pelvis", "reference_pelvis")
POSITION_Z_FRAME = "mujoco_world"
TRACKER_POSITION_FRAME = "live_pelvis_heading_relative"
STATE_HISTORY = 5
STATE_DIM = 79
STATE_GRAVITY_HANDS_ONLY = os.environ.get("G1_SPATIAL_STATE_GRAVITY_HANDS_ONLY") == "1"
STATE_PELVIS_ANCHOR_POSE = os.environ.get("G1_SPATIAL_STATE_PELVIS_ANCHOR_POSE") == "1"
STATE_MEASURED_SIXPOINT_POSE = os.environ.get("G1_SPATIAL_STATE_MEASURED_SIXPOINT_POSE") == "1"
STATE_BODY_JOINT_ANGLES = os.environ.get("G1_SPATIAL_STATE_BODY_JOINT_ANGLES") == "1"
if STATE_BODY_JOINT_ANGLES and not STATE_MEASURED_SIXPOINT_POSE:
    raise ValueError("Deduplicated body-joint state requires measured six points")
if STATE_MEASURED_SIXPOINT_POSE and not STATE_PELVIS_ANCHOR_POSE:
    raise ValueError("Measured six-point state requires the ground-anchor pelvis profile")
GROUND_ANCHOR_FRAME = "query_ground_xy_yaw_v1"
PELVIS_ANCHOR_STATE_GROUPS = {"pelvis_heading_xy_world_z_pos": 3, "pelvis_heading_rot": 4}
if STATE_PELVIS_ANCHOR_POSE and not STATE_GRAVITY_HANDS_ONLY:
    raise ValueError("Pelvis-anchor pose requires the current measured gravity/hands profile")
if STATE_GRAVITY_HANDS_ONLY:
    STATE_HISTORY = int(os.environ.get("G1_SPATIAL_STATE_HISTORY_LENGTH", "1"))
    if STATE_HISTORY != 1 and not (STATE_MEASURED_SIXPOINT_POSE and STATE_HISTORY == 3):
        raise ValueError("Reduced state supports history1 or measured state69/history3")
    STATE_DIM = (
        85
        if STATE_BODY_JOINT_ANGLES
        else 69
        if STATE_MEASURED_SIXPOINT_POSE
        else 27
        if STATE_PELVIS_ANCHOR_POSE
        else 23
    )
ACTION_STEP_DIM = 62
PREVIOUS_CHUNK_OVERLAP_HORIZON = VLA_PREDICTION_HORIZON - VLA_QUERY_INTERVAL_STEPS
SEAM_BLEND_STEPS = 8
TEMPORAL_VISUAL_HISTORY_FRAMES = 3
TEMPORAL_VISUAL_DELTA_QUERY_OFFSETS = [-2, -1, 0]

STATE_GROUPS = {
    "proprio": 29,
    "heading_xy_world_z_key_pos": 18,
    "heading_key_rot": 24,
    "wrist_pos": 6,
    "gripper_state": 2,
}
if STATE_GRAVITY_HANDS_ONLY:
    STATE_GROUPS = {"proprio": 3, "wrist_pos": 6, "hand_joint_pos": 14}
    if STATE_PELVIS_ANCHOR_POSE:
        STATE_GROUPS = {"wrist_pos": 6, "hand_joint_pos": 14}
        STATE_GROUPS.update(PELVIS_ANCHOR_STATE_GROUPS)
        if STATE_MEASURED_SIXPOINT_POSE:
            STATE_GROUPS.update(measured_key_pos=18, measured_key_rot=24)
        if STATE_BODY_JOINT_ANGLES:
            STATE_GROUPS.pop("pelvis_heading_xy_world_z_pos")
            STATE_GROUPS.pop("pelvis_heading_rot")
            STATE_GROUPS["body_joint_pos"] = 23
ACTION_GROUPS = {
    "future_heading_xy_world_z_key_pos": 18,
    "future_heading_key_rot": 24,
    # Six wrist targets followed by seven absolute joint targets per hand.
    "extra_control_target": 20,
}
FORBIDDEN_VLA_STATE_FIELDS = frozenset(
    {
        "control_counter",
        "reasoning_time",
        "ref_motion_phase",
        "motion_advance_buffer",
    }
)


def sha256_artifact(path: str | Path) -> str:
    digest = hashlib.sha256()
    path = Path(path)
    files = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise FileNotFoundError(f"checkpoint path has no files: {path}")
    for item in files:
        if path.is_dir():
            digest.update(item.relative_to(path).as_posix().encode("utf-8"))
            digest.update(b"\0")
        with item.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class G1SpatialVLARecedingV2Contract:
    vla_policy_abi: str = VLA_POLICY_ABI
    lowlevel_policy_abi: str = LOWLEVEL_POLICY_ABI
    dataset_schema: str = DATASET_SCHEMA
    reference_dt_s: float = REFERENCE_DT_S
    vla_prediction_horizon: int = VLA_PREDICTION_HORIZON
    vla_query_interval_steps: int = VLA_QUERY_INTERVAL_STEPS
    tracker_window_horizon: int = TRACKER_WINDOW_HORIZON
    tracker_window_includes_current: bool = True
    state_history: int = STATE_HISTORY
    state_dim: int = STATE_DIM
    action_step_dim: int = ACTION_STEP_DIM
    quaternion_order: str = QUATERNION_ORDER
    position_xy_frame: str = POSITION_XY_FRAME
    position_z_frame: str = POSITION_Z_FRAME
    seam_blend_steps: int = SEAM_BLEND_STEPS

    @property
    def action_shape(self) -> list[int]:
        return [self.vla_prediction_horizon, self.action_step_dim]

    @property
    def tracker_future_shape(self) -> list[int]:
        return [self.tracker_window_horizon, FUTURE_REFERENCE_ROW_DIM]

    @property
    def vla_query_rate_hz(self) -> float:
        return 1.0 / (self.reference_dt_s * self.vla_query_interval_steps)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            {
                "action_shape": self.action_shape,
                "tracker_future_shape": self.tracker_future_shape,
                "vla_query_rate_hz": self.vla_query_rate_hz,
                "action_groups": dict(ACTION_GROUPS),
                "state_groups": dict(STATE_GROUPS),
                "forbidden_vla_state_fields": sorted(FORBIDDEN_VLA_STATE_FIELDS),
            }
        )
        if STATE_GRAVITY_HANDS_ONLY:
            result.update(
                state_profile=(
                    "hands_pelvis_measured_sixpoint_ground69_v1"
                    if STATE_MEASURED_SIXPOINT_POSE
                    else "hands_pelvis_ground27_v1"
                    if STATE_PELVIS_ANCHOR_POSE
                    else "gravity_hands_joint23_v1"
                ),
                state_contains_keypoint_pose=STATE_MEASURED_SIXPOINT_POSE,
                state_measured_hand_joint_angles=True,
                rotation_flow_reference="identity",
            )
        if STATE_PELVIS_ANCHOR_POSE:
            result.update(
                state_contains_pelvis_anchor_pose=True,
                state_pose_anchor_frame=GROUND_ANCHOR_FRAME,
                state_pose_anchor_z=0.0,
                state_pelvis_quat_order="xyzw",
                state_pose_history_frame="current_query_ground_anchor",
                state_contains_projected_gravity=False,
            )
        if STATE_BODY_JOINT_ANGLES:
            result.update(
                state_profile="hands_measured_sixpoint_body_joint_ground85_v1",
                state_contains_independent_pelvis_pose=False,
                state_contains_body_joint_angles=True,
            )
        return result


CONTRACT = G1SpatialVLARecedingV2Contract()


def measured_pelvis_pose_in_ground_anchor(
    actual_xyz: np.ndarray,
    actual_quat_xyzw: np.ndarray,
    query_root_xyz: np.ndarray,
    query_yaw: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Actual pelvis in A=(query_x,query_y,0,query_yaw); stored rootZ is ignored.

    Shared by export and live inference. Unlike a full pelvis-origin frame,
    this ground-heading frame preserves absolute world height and body tilt.
    All arrays use the same leading dimensions; quaternion sign is canonical.
    """
    xyz = np.asarray(actual_xyz, dtype=np.float64)
    quat = np.asarray(actual_quat_xyzw, dtype=np.float64)
    root = np.asarray(query_root_xyz, dtype=np.float64)
    yaw = np.asarray(query_yaw, dtype=np.float64)
    if (
        xyz.shape[-1:] != (3,)
        or root.shape != xyz.shape
        or quat.shape != (*xyz.shape[:-1], 4)
        or yaw.shape != xyz.shape[:-1]
    ):
        raise ValueError("Actual pelvis and query ground anchor shapes must agree")
    if not all(np.isfinite(v).all() for v in (xyz, quat, root, yaw)):
        raise ValueError("Non-finite actual pelvis or query anchor")
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if (norm < 1e-6).any():
        raise ValueError("Degenerate actual pelvis quaternion")
    quat = quat / norm
    c, s = np.cos(yaw), np.sin(yaw)
    dx, dy = xyz[..., 0] - root[..., 0], xyz[..., 1] - root[..., 1]
    pos = np.stack((c * dx + s * dy, -s * dx + c * dy, xyz[..., 2]), axis=-1)
    # q_A_actual = q_heading(-yaw) * q_W_actual, xyzw, LEFT multiplication.
    x, y, z, w = np.moveaxis(quat, -1, 0)
    sh, ch = np.sin(-yaw / 2), np.cos(-yaw / 2)
    relative = np.stack(
        (ch * x - sh * y, ch * y + sh * x, ch * z + sh * w, ch * w - sh * z), axis=-1
    )
    relative = np.where(relative[..., 3:4] < 0, -relative, relative)
    return pos.astype(np.float32), relative.astype(np.float32)


def validate_action_groups(groups: Mapping[str, int]) -> None:
    actual = {str(key): int(value) for key, value in groups.items()}
    if actual != ACTION_GROUPS or list(actual) != list(ACTION_GROUPS):
        raise ValueError(f"v2 action groups are {actual}; expected {ACTION_GROUPS}")
    if sum(actual.values()) != ACTION_STEP_DIM:
        raise ValueError("v2 action width does not equal 62")


def validate_state_groups(groups: Mapping[str, int]) -> None:
    actual = {str(key): int(value) for key, value in groups.items()}
    if actual != STATE_GROUPS or list(actual) != list(STATE_GROUPS):
        raise ValueError(f"v2 state groups are {actual}; expected {STATE_GROUPS}")
    if sum(actual.values()) != STATE_DIM:
        raise ValueError(f"v2 effective state width does not equal {STATE_DIM}")
    forbidden = sorted(FORBIDDEN_VLA_STATE_FIELDS.intersection(actual))
    if forbidden:
        raise ValueError(f"v2 VLA state contains forbidden timing fields: {forbidden}")


def validate_dataset_manifest(manifest: Mapping[str, Any]) -> None:
    validate_query_anchor_source(manifest.get("query_anchor_source", "measured_pelvis"))
    checks = {
        "schema": DATASET_SCHEMA,
        "reference_dt_s": REFERENCE_DT_S,
        "vla_prediction_horizon": VLA_PREDICTION_HORIZON,
        "vla_query_interval_steps": VLA_QUERY_INTERVAL_STEPS,
        "action_step_dim": ACTION_STEP_DIM,
        "action_shape": [VLA_PREDICTION_HORIZON, ACTION_STEP_DIM],
        "quat_order": QUATERNION_ORDER,
        "position_xy_frame": POSITION_XY_FRAME,
        "position_z_frame": POSITION_Z_FRAME,
        "tracker_window_horizon": TRACKER_WINDOW_HORIZON,
        "tracker_window_includes_current": True,
    }
    for key, expected in checks.items():
        if key not in manifest:
            raise ValueError(f"v2 dataset manifest is missing {key!r}")
        actual = manifest[key]
        if isinstance(expected, float):
            if not np.isclose(float(actual), expected, rtol=0.0, atol=1e-9):
                raise ValueError(f"v2 dataset {key}={actual!r}; expected {expected!r}")
        elif actual != expected:
            raise ValueError(f"v2 dataset {key}={actual!r}; expected {expected!r}")
    validate_action_groups(manifest.get("action_groups", {}))
    validate_state_groups(manifest.get("state_groups", {}))


def validate_previous_chunk_dataset_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate the opt-in recurrent v2 dataset without weakening v2 base ABI."""

    conditioned = dict(manifest)
    conditioned["schema"] = DATASET_SCHEMA
    validate_dataset_manifest(conditioned)
    if manifest.get("schema") != PREVIOUS_CHUNK_DATASET_SCHEMA:
        raise ValueError(
            f"previous-chunk dataset schema={manifest.get('schema')!r}; "
            f"expected {PREVIOUS_CHUNK_DATASET_SCHEMA!r}"
        )
    checks = {
        "previous_chunk_conditioning": True,
        "previous_chunk_alignment": (
            f"previous_rows_{VLA_QUERY_INTERVAL_STEPS}_{VLA_PREDICTION_HORIZON - 1}_"
            f"to_current_rows_0_{VLA_PREDICTION_HORIZON - VLA_QUERY_INTERVAL_STEPS - 1}"
        ),
        "previous_chunk_frame": "current_query_pelvis_heading_xy_world_z",
        "previous_chunk_shape": [VLA_PREDICTION_HORIZON, ACTION_STEP_DIM],
        "previous_chunk_valid_prefix_steps": (VLA_PREDICTION_HORIZON - VLA_QUERY_INTERVAL_STEPS),
    }
    for key, expected in checks.items():
        if manifest.get(key) != expected:
            raise ValueError(
                f"previous-chunk dataset {key}={manifest.get(key)!r}; expected {expected!r}"
            )


def _residual_previous_chunk_contract_fields() -> dict[str, Any]:
    return {
        "previous_chunk_conditioning": True,
        "g1_spatial_residual_previous40": True,
        "previous_chunk_abi": RESIDUAL_PREVIOUS_CHUNK_ABI,
        "previous_chunk_alignment": (
            f"previous_rows_{VLA_QUERY_INTERVAL_STEPS}_{VLA_PREDICTION_HORIZON - 1}_"
            f"to_current_rows_0_{PREVIOUS_CHUNK_OVERLAP_HORIZON - 1}"
        ),
        "previous_chunk_frame": "current_query_pelvis_heading_xy_world_z",
        "previous_chunk_shape": [PREVIOUS_CHUNK_OVERLAP_HORIZON, ACTION_STEP_DIM],
        "previous_chunk_valid_prefix_steps": PREVIOUS_CHUNK_OVERLAP_HORIZON,
        "residual_base_shape": [VLA_PREDICTION_HORIZON, ACTION_STEP_DIM],
        "residual_base_extension": "endpoint_hold_last_valid",
        "action_output_semantics": "absolute_after_residual_reconstruction",
        "position_residual_composition": "additive",
        "extra_control_residual_composition": "additive",
        "rotation_residual_composition": (
            "right_trivialized_q_absolute_equals_q_base_times_q_delta_xyzw"
        ),
        "rotation_residual_target": ("q_delta_equals_inverse_q_base_mul_q_target_xyzw"),
    }


def _absolute_previous40_contract_fields() -> dict[str, Any]:
    return {
        "previous_chunk_conditioning": True,
        "g1_spatial_residual_previous40": False,
        "g1_spatial_absolute_previous40": True,
        "previous_chunk_abi": ABSOLUTE_PREVIOUS40_ABI,
        "previous_chunk_alignment": (
            f"previous_rows_{VLA_QUERY_INTERVAL_STEPS}_{VLA_PREDICTION_HORIZON - 1}_"
            f"to_current_rows_0_{PREVIOUS_CHUNK_OVERLAP_HORIZON - 1}"
        ),
        "previous_chunk_frame": "current_query_pelvis_heading_xy_world_z",
        "previous_chunk_shape": [PREVIOUS_CHUNK_OVERLAP_HORIZON, ACTION_STEP_DIM],
        "previous_chunk_valid_prefix_steps": PREVIOUS_CHUNK_OVERLAP_HORIZON,
        "action_output_semantics": "absolute_direct_prediction",
    }


def validate_residual_previous_chunk_dataset_manifest(
    manifest: Mapping[str, Any],
) -> None:
    """Validate the isolated overlap40/residual-v2 dataset ABI."""

    conditioned = dict(manifest)
    conditioned["schema"] = DATASET_SCHEMA
    validate_dataset_manifest(conditioned)
    if manifest.get("schema") != RESIDUAL_PREVIOUS_CHUNK_DATASET_SCHEMA:
        raise ValueError(
            f"residual previous-chunk dataset schema={manifest.get('schema')!r}; "
            f"expected {RESIDUAL_PREVIOUS_CHUNK_DATASET_SCHEMA!r}"
        )
    for key, expected in _residual_previous_chunk_contract_fields().items():
        if manifest.get(key) != expected:
            raise ValueError(
                f"residual previous-chunk dataset {key}={manifest.get(key)!r}; "
                f"expected {expected!r}"
            )


def validate_absolute_previous40_dataset_manifest(
    manifest: Mapping[str, Any],
) -> None:
    """Validate overlap40 conditioning with direct absolute action output."""

    conditioned = dict(manifest)
    conditioned["schema"] = DATASET_SCHEMA
    validate_dataset_manifest(conditioned)
    if manifest.get("schema") != ABSOLUTE_PREVIOUS40_DATASET_SCHEMA:
        raise ValueError(
            f"absolute previous40 dataset schema={manifest.get('schema')!r}; "
            f"expected {ABSOLUTE_PREVIOUS40_DATASET_SCHEMA!r}"
        )
    for key, expected in _absolute_previous40_contract_fields().items():
        if manifest.get(key) != expected:
            raise ValueError(
                f"absolute previous40 dataset {key}={manifest.get(key)!r}; expected {expected!r}"
            )
    residual_only = (
        "residual_base_shape",
        "residual_base_extension",
        "position_residual_composition",
        "extra_control_residual_composition",
        "rotation_residual_composition",
        "rotation_residual_target",
    )
    present = [key for key in residual_only if key in manifest]
    if present:
        raise ValueError(f"absolute previous40 dataset contains residual-only fields: {present}")


def validate_query_anchor_source(source: str) -> str:
    if source not in QUERY_ANCHOR_SOURCES:
        raise ValueError(f"unknown query_anchor_source={source!r}")
    return source


def validate_runtime_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("rtc_enabled", False):
        if (
            manifest.get("rtc_prefix_steps") != 20
            or manifest.get("rtc_prefix_frame") != "current_query_pelvis_heading_xy_world_z"
            or manifest.get("previous_chunk_abi") != ABSOLUTE_PREVIOUS40_ABI
        ):
            raise ValueError(
                "RTC runtime must use prefix20 and query-rebased absolute previous40 transport"
            )
    """Validate every semantic field required before v2 runtime activation."""

    expected = CONTRACT.to_dict()
    source = validate_query_anchor_source(manifest.get("query_anchor_source", "measured_pelvis"))
    if source == "reference_pelvis" and (manifest.get("keypoint_names") or [None])[0] != "pelvis":
        raise ValueError("reference_pelvis anchor requires pelvis as keypoint zero")
    if STATE_GRAVITY_HANDS_ONLY:
        for key in (
            "state_profile",
            "state_contains_keypoint_pose",
            "state_measured_hand_joint_angles",
            "rotation_flow_reference",
        ):
            if manifest.get(key) != expected[key]:
                raise ValueError(f"Explicit state23 runtime profile mismatch: {key}")
    if STATE_PELVIS_ANCHOR_POSE:
        for key in (
            "state_contains_pelvis_anchor_pose",
            "state_pose_anchor_frame",
            "state_pose_anchor_z",
            "state_pelvis_quat_order",
            "state_pose_history_frame",
            "state_contains_projected_gravity",
        ):
            if manifest.get(key) != expected[key]:
                raise ValueError(f"Explicit ground-anchor state27 runtime mismatch: {key}")
    previous_chunk_conditioning = bool(manifest.get("previous_chunk_conditioning", False))
    previous_chunk_abi = manifest.get("previous_chunk_abi")
    residual_previous_chunk = previous_chunk_abi == RESIDUAL_PREVIOUS_CHUNK_ABI
    absolute_previous40 = previous_chunk_abi == ABSOLUTE_PREVIOUS40_ABI
    if previous_chunk_abi not in (
        None,
        RESIDUAL_PREVIOUS_CHUNK_ABI,
        ABSOLUTE_PREVIOUS40_ABI,
    ):
        raise ValueError(f"unknown v2 previous_chunk_abi={previous_chunk_abi!r}")
    if previous_chunk_abi is not None and not previous_chunk_conditioning:
        raise ValueError("previous_chunk_abi requires previous_chunk_conditioning=true")
    visual_history_frames = int(manifest.get("visual_history_frames", 1))
    if visual_history_frames not in (1, TEMPORAL_VISUAL_HISTORY_FRAMES):
        raise ValueError(f"v2 visual_history_frames={visual_history_frames}; expected 1 or 3")
    if residual_previous_chunk:
        expected["vla_policy_abi"] = RESIDUAL_PREVIOUS_CHUNK_VLA_POLICY_ABI
        expected["dataset_schema"] = RESIDUAL_PREVIOUS_CHUNK_DATASET_SCHEMA
    elif absolute_previous40:
        expected["vla_policy_abi"] = ABSOLUTE_PREVIOUS40_VLA_POLICY_ABI
        expected["dataset_schema"] = ABSOLUTE_PREVIOUS40_DATASET_SCHEMA
    elif previous_chunk_conditioning:
        expected["vla_policy_abi"] = PREVIOUS_CHUNK_VLA_POLICY_ABI
        expected["dataset_schema"] = PREVIOUS_CHUNK_DATASET_SCHEMA
    if visual_history_frames == TEMPORAL_VISUAL_HISTORY_FRAMES:
        expected["vla_policy_abi"] = (
            TEMPORAL3_RESIDUAL_PREVIOUS_CHUNK_VLA_POLICY_ABI
            if residual_previous_chunk
            else (
                TEMPORAL3_ABSOLUTE_PREVIOUS40_VLA_POLICY_ABI
                if absolute_previous40
                else (
                    TEMPORAL3_PREVIOUS_CHUNK_VLA_POLICY_ABI
                    if previous_chunk_conditioning
                    else TEMPORAL3_VLA_POLICY_ABI
                )
            )
        )
    for key in (
        "vla_policy_abi",
        "lowlevel_policy_abi",
        "dataset_schema",
        "reference_dt_s",
        "vla_prediction_horizon",
        "vla_query_interval_steps",
        "tracker_window_horizon",
        "tracker_window_includes_current",
        "state_history",
        "state_dim",
        "action_step_dim",
        "action_shape",
        "tracker_future_shape",
        "quaternion_order",
        "position_xy_frame",
        "position_z_frame",
        "seam_blend_steps",
    ):
        actual = manifest.get(key)
        target = expected[key]
        # Older absolute-output checkpoints reused the residual storage schema.
        # Keep them readable while ensuring newly written manifests use the
        # dedicated absolute schema.
        if (
            key == "dataset_schema"
            and absolute_previous40
            and actual == RESIDUAL_PREVIOUS_CHUNK_DATASET_SCHEMA
        ):
            continue
        if isinstance(target, float):
            valid = actual is not None and np.isclose(float(actual), target, rtol=0.0, atol=1e-9)
        else:
            valid = actual == target
        if not valid:
            raise ValueError(f"v2 runtime manifest {key}={actual!r}; expected {target!r}")
    validate_action_groups(manifest.get("action_groups", {}))
    validate_state_groups(manifest.get("state_groups", {}))
    if residual_previous_chunk:
        previous_checks = _residual_previous_chunk_contract_fields()
        for key, target in previous_checks.items():
            if manifest.get(key) != target:
                raise ValueError(
                    f"residual previous-chunk runtime manifest "
                    f"{key}={manifest.get(key)!r}; expected {target!r}"
                )
    elif absolute_previous40:
        for key, target in _absolute_previous40_contract_fields().items():
            if manifest.get(key) != target:
                raise ValueError(
                    f"absolute previous40 runtime manifest "
                    f"{key}={manifest.get(key)!r}; expected {target!r}"
                )
    elif previous_chunk_conditioning:
        previous_checks = {
            "previous_chunk_alignment": (
                f"previous_rows_{VLA_QUERY_INTERVAL_STEPS}_{VLA_PREDICTION_HORIZON - 1}_"
                f"to_current_rows_0_{VLA_PREDICTION_HORIZON - VLA_QUERY_INTERVAL_STEPS - 1}"
            ),
            "previous_chunk_frame": "current_query_pelvis_heading_xy_world_z",
            "previous_chunk_shape": [VLA_PREDICTION_HORIZON, ACTION_STEP_DIM],
            "previous_chunk_valid_prefix_steps": (
                VLA_PREDICTION_HORIZON - VLA_QUERY_INTERVAL_STEPS
            ),
        }
        for key, target in previous_checks.items():
            if manifest.get(key) != target:
                raise ValueError(
                    f"previous-chunk runtime manifest {key}={manifest.get(key)!r}; "
                    f"expected {target!r}"
                )
    if visual_history_frames == TEMPORAL_VISUAL_HISTORY_FRAMES:
        visual_checks = {
            "visual_history_frames": TEMPORAL_VISUAL_HISTORY_FRAMES,
            "visual_delta_query_offsets": TEMPORAL_VISUAL_DELTA_QUERY_OFFSETS,
            "visual_query_interval_steps": VLA_QUERY_INTERVAL_STEPS,
            "visual_history_padding": "repeat_earliest_query_image",
        }
        for key, target in visual_checks.items():
            if manifest.get(key) != target:
                raise ValueError(
                    f"temporal-3 runtime manifest {key}={manifest.get(key)!r}; expected {target!r}"
                )
    keypoints = manifest.get("keypoint_names")
    if not isinstance(keypoints, list) or len(keypoints) != 6 or len(set(keypoints)) != 6:
        raise ValueError("v2 runtime manifest requires six unique ordered keypoint names")
    for key in (
        "vla_checkpoint_sha256",
        "lowlevel_onnx_sha256",
        "lowlevel_manifest_sha256",
        "gripper_template_version",
    ):
        if not str(manifest.get(key, "")).strip():
            raise ValueError(f"v2 runtime manifest is missing {key}")
    lowlevel = manifest.get("lowlevel_manifest")
    if not isinstance(lowlevel, Mapping):
        raise ValueError("v2 runtime manifest is missing embedded lowlevel_manifest")
    validate_lowlevel_manifest(lowlevel)
    actual_lowlevel_manifest_hash = hashlib.sha256(
        json.dumps(lowlevel, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if manifest["lowlevel_manifest_sha256"] != actual_lowlevel_manifest_hash:
        raise ValueError("embedded low-level manifest hash does not match its contents")


def validate_lowlevel_manifest(manifest: Mapping[str, Any]) -> None:
    expected = LOWLEVEL_CONTRACT.to_dict()
    for key in (
        "lowlevel_policy_abi",
        "reference_dt_s",
        "vla_prediction_horizon",
        "tracker_window_horizon",
        "vla_query_interval_steps",
        "tracker_window_includes_current",
    ):
        actual = manifest.get(key)
        target = expected[key]
        if isinstance(target, float):
            valid = actual is not None and np.isclose(float(actual), target, rtol=0.0, atol=1e-9)
        else:
            valid = actual == target
        if not valid:
            raise ValueError(f"low-level v2 manifest {key}={actual!r}; expected {target!r}")

    inputs = manifest.get("onnx_inputs", {})
    expected_inputs = expected["onnx_inputs"]
    if inputs != expected_inputs:
        raise ValueError(f"low-level ONNX inputs are {inputs}; expected {expected_inputs}")


def validate_lowlevel_onnx_session(session: Any) -> None:
    expected = LOWLEVEL_CONTRACT.to_dict()["onnx_inputs"]
    actual: dict[str, list[int]] = {}
    for item in session.get_inputs():
        shape = [int(value) if isinstance(value, int) else -1 for value in item.shape]
        if len(shape) != 3:
            raise ValueError(f"low-level input {item.name!r} has rank {len(shape)}; expected 3")
        actual[item.name] = [1, *shape[1:]]
    if actual != expected:
        raise ValueError(f"low-level v2 ONNX ABI is {actual}; expected {expected}")


def write_runtime_manifest(
    output_path: str | Path,
    *,
    vla_checkpoint: str | Path,
    lowlevel_onnx: str | Path,
    lowlevel_manifest: Mapping[str, Any],
    keypoint_names: Sequence[str],
    gripper_template_version: str,
    previous_chunk_conditioning: bool = False,
    previous_chunk_abi: str | None = None,
    visual_history_frames: int = 1,
    query_anchor_source: str | None = None,
) -> dict[str, Any]:
    validate_lowlevel_manifest(lowlevel_manifest)
    if len(keypoint_names) != 6 or len(set(keypoint_names)) != 6:
        raise ValueError("v2 runtime requires six unique keypoint names in fixed order")
    result = CONTRACT.to_dict()
    config_path = Path(vla_checkpoint) / "config.json"
    if config_path.is_file():
        model_config = json.loads(config_path.read_text())
        if model_config.get("g1_spatial_rtc_enabled", False):
            if (
                model_config.get("g1_spatial_rtc_prefix_steps") != 20
                or not previous_chunk_conditioning
                or previous_chunk_abi != ABSOLUTE_PREVIOUS40_ABI
            ):
                raise ValueError("RTC checkpoint/runtime prefix or previous transport mismatch")
            result.update(
                rtc_enabled=True,
                rtc_prefix_steps=20,
                rtc_prefix_frame="current_query_pelvis_heading_xy_world_z",
                rtc_training_prefix_source="demonstration",
                rtc_inference_prefix_source="previous_prediction_aligned_by_control_step",
            )
        checkpoint_source = validate_query_anchor_source(
            json.loads(config_path.read_text()).get(
                "g1_spatial_query_anchor_source", "measured_pelvis"
            )
        )
        if query_anchor_source is not None and query_anchor_source != checkpoint_source:
            raise ValueError("checkpoint/runtime query_anchor_source mismatch")
        query_anchor_source = checkpoint_source
    result["query_anchor_source"] = validate_query_anchor_source(
        query_anchor_source or "measured_pelvis"
    )
    result.update(
        {
            "vla_checkpoint_sha256": sha256_artifact(vla_checkpoint),
            "lowlevel_onnx_sha256": sha256_artifact(lowlevel_onnx),
            "lowlevel_manifest_sha256": hashlib.sha256(
                json.dumps(lowlevel_manifest, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "lowlevel_manifest": dict(lowlevel_manifest),
            "keypoint_names": list(keypoint_names),
            "gripper_template_version": str(gripper_template_version),
            "previous_chunk_conditioning": bool(previous_chunk_conditioning),
        }
    )
    if previous_chunk_abi not in (
        None,
        RESIDUAL_PREVIOUS_CHUNK_ABI,
        ABSOLUTE_PREVIOUS40_ABI,
    ):
        raise ValueError(f"unknown previous_chunk_abi={previous_chunk_abi!r}")
    if previous_chunk_abi is not None and not previous_chunk_conditioning:
        raise ValueError("previous_chunk_abi requires previous_chunk_conditioning=true")
    residual_previous_chunk = previous_chunk_abi == RESIDUAL_PREVIOUS_CHUNK_ABI
    absolute_previous40 = previous_chunk_abi == ABSOLUTE_PREVIOUS40_ABI
    if residual_previous_chunk:
        result.update(
            {
                "vla_policy_abi": RESIDUAL_PREVIOUS_CHUNK_VLA_POLICY_ABI,
                "dataset_schema": RESIDUAL_PREVIOUS_CHUNK_DATASET_SCHEMA,
                **_residual_previous_chunk_contract_fields(),
            }
        )
    elif absolute_previous40:
        result.update(
            {
                "vla_policy_abi": ABSOLUTE_PREVIOUS40_VLA_POLICY_ABI,
                "dataset_schema": ABSOLUTE_PREVIOUS40_DATASET_SCHEMA,
                **_absolute_previous40_contract_fields(),
            }
        )
    elif previous_chunk_conditioning:
        result.update(
            {
                "vla_policy_abi": PREVIOUS_CHUNK_VLA_POLICY_ABI,
                "dataset_schema": PREVIOUS_CHUNK_DATASET_SCHEMA,
                "previous_chunk_conditioning": True,
                "previous_chunk_alignment": (
                    f"previous_rows_{VLA_QUERY_INTERVAL_STEPS}_{VLA_PREDICTION_HORIZON - 1}_"
                    f"to_current_rows_0_{VLA_PREDICTION_HORIZON - VLA_QUERY_INTERVAL_STEPS - 1}"
                ),
                "previous_chunk_frame": "current_query_pelvis_heading_xy_world_z",
                "previous_chunk_shape": [VLA_PREDICTION_HORIZON, ACTION_STEP_DIM],
                "previous_chunk_valid_prefix_steps": (
                    VLA_PREDICTION_HORIZON - VLA_QUERY_INTERVAL_STEPS
                ),
            }
        )
    if int(visual_history_frames) == TEMPORAL_VISUAL_HISTORY_FRAMES:
        result.update(
            {
                "vla_policy_abi": (
                    TEMPORAL3_RESIDUAL_PREVIOUS_CHUNK_VLA_POLICY_ABI
                    if residual_previous_chunk
                    else (
                        TEMPORAL3_ABSOLUTE_PREVIOUS40_VLA_POLICY_ABI
                        if absolute_previous40
                        else (
                            TEMPORAL3_PREVIOUS_CHUNK_VLA_POLICY_ABI
                            if previous_chunk_conditioning
                            else TEMPORAL3_VLA_POLICY_ABI
                        )
                    )
                ),
                "visual_history_frames": TEMPORAL_VISUAL_HISTORY_FRAMES,
                "visual_delta_query_offsets": TEMPORAL_VISUAL_DELTA_QUERY_OFFSETS,
                "visual_query_interval_steps": VLA_QUERY_INTERVAL_STEPS,
                "visual_history_padding": "repeat_earliest_query_image",
            }
        )
    elif int(visual_history_frames) != 1:
        raise ValueError(f"visual_history_frames must be 1 or 3, got {visual_history_frames}")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    validate_runtime_manifest(result)
    return result
