"""Same physical previous40 alignment used by the deployment diagnostics."""
from typing import Any
import numpy as np
from gr00t.data.utils import parse_observation_gr00t
HORIZON=60
QUERY_INTERVAL=20
KEYPOINTS=6
ACTION_GROUPS={"future_heading_xy_world_z_key_pos":18,"future_heading_key_rot":24,"extra_control_target":20}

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
