"""Same physical previous40 alignment used by the deployment diagnostics."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from gr00t.data.utils import parse_observation_gr00t


HORIZON = 60
QUERY_INTERVAL = 20
KEYPOINTS = 6
ACTION_GROUPS = {
    "future_heading_xy_world_z_key_pos": 18,
    "future_heading_key_rot": 24,
    "extra_control_target": 20,
}


def validate_cache_state_contract(
    model_config: Any, modality_configs: dict[str, Any], dataset: Any
) -> None:
    """A producer must not mix state23/27/30 datasets or query-anchor conventions.

    The existing request/cache protocol is unchanged. Dataset fingerprints
    include info/modality metadata, so a state27 export has a distinct identity
    and cannot consume old state23 cache entries, even for the same episodes.
    """
    pose = bool(getattr(model_config, "g1_spatial_state_pelvis_anchor_pose", False))
    if not (pose or bool(getattr(model_config, "g1_spatial_state_gravity_hands_only", False))):
        return  # Unchanged legacy profiles.
    manifest = json.loads((Path(dataset) / "meta/g1_spatial_receding_v2_manifest.json").read_text())
    measured = bool(getattr(model_config, "g1_spatial_state_measured_sixpoint_pose", False))
    body = bool(getattr(model_config, "g1_spatial_state_body_joint_angles", False))
    width, profile = (
        (69, "hands_pelvis_measured_sixpoint_ground69_v1")
        if measured
        else (27, "hands_pelvis_ground27_v1")
        if pose
        else (23, "gravity_hands_joint23_v1")
    )
    keys = ["wrist_pos", "hand_joint_pos"] if pose else ["proprio", "wrist_pos", "hand_joint_pos"]
    if body:
        from gr00t.data.state_action.g1_measured_sixpoint import STATE85_PROFILE

        if not (pose and measured):
            raise ValueError("State85 requires ground-anchor measured six-point poses")
        width, profile = 85, STATE85_PROFILE
    if pose and not body:
        keys += ["pelvis_heading_xy_world_z_pos", "pelvis_heading_rot"]
    if measured:
        keys += ["measured_key_pos", "measured_key_rot"]
    if body:
        keys += ["body_joint_pos"]
    if (
        getattr(model_config, "g1_spatial_condition_dim", None) != width
        or manifest.get("effective_state_dim") != width
        or manifest.get("state_profile") != profile
        or list(modality_configs["state"].modality_keys) != keys
    ):
        raise ValueError("Predicted-previous checkpoint/dataset state profile mismatch")
    if manifest.get("query_anchor_source", "measured_pelvis") != getattr(
        model_config, "g1_spatial_query_anchor_source", "measured_pelvis"
    ):
        raise ValueError("Predicted-previous checkpoint/dataset query anchor mismatch")
    history = getattr(model_config, "state_history_length", None)
    expected_deltas = [0] if history == 1 else [-2, -1, 0] if measured and history == 3 else None
    if pose and (
        manifest.get("state_pose_anchor_frame") != "query_ground_xy_yaw_v1"
        or manifest.get("state_pose_anchor_z") != 0.0
        or manifest.get("state_pelvis_quat_order") != "xyzw"
        or manifest.get("state_history") != history
        or manifest.get("state_contains_projected_gravity") is not False
        or manifest.get("state_pose_history_frame") != "current_query_ground_anchor"
        or expected_deltas is None
        or modality_configs["state"].delta_indices != expected_deltas
    ):
        raise ValueError(
            "Predicted-previous state/history must match the dataset and common query ground anchor"
        )


def reexpress_pelvis_history_in_query_anchor(
    position, rotation, old_roots, old_yaws, query_root, query_yaw
):
    """Each historical pose -> world -> ONE current ground-heading anchor.

    Gravity/joints/images are untouched. Stored rootZ never enters either
    translation. This function is shared by training and cache extraction.
    """
    pos = np.asarray(position, dtype=np.float64)
    quat = np.asarray(rotation, dtype=np.float64)
    roots = np.asarray(old_roots, dtype=np.float64)
    yaws = np.asarray(old_yaws, dtype=np.float64)
    root = np.broadcast_to(np.asarray(query_root, dtype=np.float64), pos.shape)
    yaw = np.broadcast_to(np.asarray(query_yaw, dtype=np.float64), pos.shape[:-1])
    if (
        pos.shape[-1:] != (3,)
        or quat.shape != (*pos.shape[:-1], 4)
        or roots.shape != pos.shape
        or yaws.shape != pos.shape[:-1]
    ):
        raise ValueError("Historical pelvis poses and anchors must have aligned shapes")
    if not all(np.isfinite(v).all() for v in (pos, quat, roots, yaws, root, np.asarray(yaw))):
        raise ValueError("Non-finite historical pelvis pose or anchor")
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if (norm < 1e-6).any():
        raise ValueError("Degenerate historical pelvis quaternion")
    c, s = np.cos(yaws), np.sin(yaws)
    dx = roots[..., 0] + c * pos[..., 0] - s * pos[..., 1] - root[..., 0]
    dy = roots[..., 1] + s * pos[..., 0] + c * pos[..., 1] - root[..., 1]
    result = np.stack(
        (np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy, pos[..., 2]),
        axis=-1,
    )
    delta = np.zeros(quat.shape, dtype=np.float64)
    delta[..., 2] = np.sin((yaws - yaw) / 2)
    delta[..., 3] = np.cos((yaws - yaw) / 2)
    relative = _quat_mul(delta, quat / norm)
    relative = np.where(relative[..., 3:4] < 0, -relative, relative)
    return result.astype(np.float32), relative.astype(np.float32)


def _to_observation(step_data: Any, modality_configs: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in step_data.states.items():
        flat[f"state.{key}"] = np.asarray(value, dtype=np.float32)
    for key, value in step_data.images.items():
        flat[f"video.{key}"] = np.asarray(value, dtype=np.uint8)
    flat[modality_configs["language"].modality_keys[0]] = str(step_data.text)
    observation = parse_observation_gr00t(flat, modality_configs)
    metadata = {}
    for key, value in step_data.metadata.items():
        array = np.asarray(value, dtype=np.float32)
        # Scalar parquet metadata (notably previous_chunk_available) still has
        # a one-wide feature axis in the policy ABI: [B, 1], never [B].
        if array.ndim == 0:
            array = array.reshape(1)
        metadata[key] = array[None, ...]
    observation["metadata"] = metadata
    return observation


def _action_array(action: dict[str, np.ndarray]) -> np.ndarray:
    groups = []
    for key, width in ACTION_GROUPS.items():
        value = np.asarray(action[key][0], dtype=np.float32)
        if value.shape != (HORIZON, width):
            raise ValueError(f"prediction {key} has shape {value.shape}")
        groups.append(value)
    return np.concatenate(groups, axis=-1)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, dtype=np.float64), -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def _yaw_quat(yaw: float, shape: tuple[int, ...]) -> np.ndarray:
    output = np.zeros((*shape, 4), dtype=np.float64)
    output[..., 2] = np.sin(float(yaw) / 2.0)
    output[..., 3] = np.cos(float(yaw) / 2.0)
    return output


def _align_previous_prediction(
    previous: np.ndarray,
    old_root_xyz: np.ndarray,
    old_yaw: float,
    new_root_xyz: np.ndarray,
    new_yaw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Align old prediction rows 20:60 into the new query heading frame."""
    old = np.asarray(previous, dtype=np.float32)[QUERY_INTERVAL:HORIZON]
    count = HORIZON - QUERY_INTERVAL
    old_pos = old[:, :18].reshape(count, KEYPOINTS, 3)
    world_pos = old_pos.astype(np.float64, copy=True)
    cos_old, sin_old = np.cos(old_yaw), np.sin(old_yaw)
    x_old, y_old = old_pos[..., 0], old_pos[..., 1]
    world_pos[..., 0] = old_root_xyz[0] + cos_old * x_old - sin_old * y_old
    world_pos[..., 1] = old_root_xyz[1] + sin_old * x_old + cos_old * y_old

    cos_new, sin_new = np.cos(new_yaw), np.sin(new_yaw)
    dx = world_pos[..., 0] - new_root_xyz[0]
    dy = world_pos[..., 1] - new_root_xyz[1]
    new_pos = world_pos.copy()
    new_pos[..., 0] = cos_new * dx + sin_new * dy
    new_pos[..., 1] = -sin_new * dx + cos_new * dy

    old_rot = old[:, 18:42].reshape(count, KEYPOINTS, 4)
    world_rot = _quat_mul(_yaw_quat(old_yaw, (count, KEYPOINTS)), old_rot)
    new_rot = _quat_mul(_yaw_quat(-new_yaw, (count, KEYPOINTS)), world_rot)
    new_rot /= np.maximum(np.linalg.norm(new_rot, axis=-1, keepdims=True), 1e-8)

    aligned = np.empty((count, 62), dtype=np.float32)
    aligned[:, :18] = new_pos.reshape(count, 18)
    aligned[:, 18:42] = new_rot.reshape(count, 24)
    aligned[:, 42:] = old[:, 42:]
    return aligned, np.ones((count,), dtype=np.float32)
