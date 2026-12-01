"""Independent 60/10 receding-horizon Spatial VLA controller for G1.

The legacy controller keeps a fixed 15-row chunk and exposes an execution
counter to the tracker.  This module never imports that controller and never
writes a phase/counter observation.  It stores VLA predictions on the integer
simulation-control timeline and rebuilds a current-inclusive 10-row tracker
window on every 50 Hz tick.
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from humanoidverse.deploy_gripper.g1_hand_kinematics import (
    project_g1_hand_targets_to_physical_close_branch,
)
from humanoidverse.utils.g1_receding_horizon_v2_contract import validate_control_dt

from humanoidverse.utils.g1_spatial_vla_receding_v2_contract import (
    ABSOLUTE_PREVIOUS40_ABI,
    ACTION_GROUPS,
    ACTION_STEP_DIM,
    CONTRACT,
    FORBIDDEN_VLA_STATE_FIELDS,
    PREVIOUS_CHUNK_AVAILABLE_KEY,
    PREVIOUS_CHUNK_CONDITION_KEY,
    PREVIOUS_CHUNK_OVERLAP_HORIZON,
    PREVIOUS_CHUNK_VALID_MASK_KEY,
    RESIDUAL_PREVIOUS_CHUNK_ABI,
    RESIDUAL_PREVIOUS_CHUNK_AVAILABLE_KEY,
    RESIDUAL_PREVIOUS_CHUNK_CONDITION_KEY,
    RESIDUAL_PREVIOUS_CHUNK_VALID_MASK_KEY,
    SEAM_BLEND_STEPS,
    STATE_BODY_JOINT_ANGLES,
    STATE_GROUPS,
    STATE_HISTORY,
    STATE_PELVIS_ANCHOR_POSE,
    TRACKER_WINDOW_HORIZON,
    VLA_PREDICTION_HORIZON,
    VLA_QUERY_INTERVAL_STEPS,
    measured_pelvis_pose_in_ground_anchor,
    sha256_artifact,
    validate_runtime_manifest,
)

NUM_KEYPOINTS = 6
WRIST_DIM = 6
HAND_TARGET_DIM = 14
GRIPPER_STATE_DIM = 2


def _rate_limit_wrist_target(
    previous: np.ndarray,
    desired: np.ndarray,
    *,
    max_velocity_rad_s: float,
    dt_s: float = CONTRACT.reference_dt_s,
) -> np.ndarray:
    """Apply the deployment hard slew limit to one six-joint wrist target."""

    previous = np.asarray(previous, dtype=np.float64).reshape(WRIST_DIM)
    desired = np.asarray(desired, dtype=np.float64).reshape(WRIST_DIM)
    max_step = float(max_velocity_rad_s) * float(dt_s)
    if not np.isfinite(max_step) or max_step <= 0.0:
        raise ValueError("v2 wrist target velocity limit must be finite and positive")
    return previous + np.clip(desired - previous, -max_step, max_step)


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _flat(value: Any, *, dtype=np.float32) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype).reshape(-1)


def _rotate_xy(values: np.ndarray, yaw: float) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.shape[-1] != 2:
        raise ValueError(f"planar rotation expects width 2, got {values.shape}")
    c = np.float32(np.cos(yaw))
    s = np.float32(np.sin(yaw))
    return np.stack(
        [c * values[..., 0] - s * values[..., 1], s * values[..., 0] + c * values[..., 1]],
        axis=-1,
    ).astype(np.float32, copy=False)


def _yaw_from_quat_xyzw(quat: Any) -> float:
    x, y, z, w = _flat(quat).reshape(4)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _yaw_quat_xyzw(yaw: float, shape: tuple[int, ...] = ()) -> np.ndarray:
    result = np.zeros((*shape, 4), dtype=np.float32)
    result[..., 2] = np.float32(np.sin(0.5 * yaw))
    result[..., 3] = np.float32(np.cos(0.5 * yaw))
    return result


def _quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    ax, ay, az, aw = np.broadcast_arrays(a[..., 0], a[..., 1], a[..., 2], a[..., 3])
    bx, by, bz, bw = np.broadcast_arrays(b[..., 0], b[..., 1], b[..., 2], b[..., 3])
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    ).astype(np.float32, copy=False)


def _normalize_quat_xyzw(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("v2 quaternion contains non-finite values")
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms < 1e-6):
        raise ValueError("v2 quaternion norm is too small")
    return values / norms


def _canonicalize_quat_sequence(values: np.ndarray) -> np.ndarray:
    result = _normalize_quat_xyzw(values).copy()
    for index in range(1, result.shape[0]):
        flip = np.sum(result[index - 1] * result[index], axis=-1, keepdims=True) < 0.0
        result[index] = np.where(flip, -result[index], result[index])
    return result


def _slerp_xyzw(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    a = _normalize_quat_xyzw(a)
    b = _normalize_quat_xyzw(b)
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0.0, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    angle = np.arccos(dot)
    sin_angle = np.sin(angle)
    linear = (1.0 - alpha) * a + alpha * b
    spherical = (
        np.sin((1.0 - alpha) * angle) / np.maximum(sin_angle, 1e-7) * a
        + np.sin(alpha * angle) / np.maximum(sin_angle, 1e-7) * b
    )
    return _normalize_quat_xyzw(np.where(sin_angle < 1e-5, linear, spherical))


def _smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def normalize_v2_action(action: Mapping[str, Any]) -> dict[str, np.ndarray]:
    if set(action) != set(ACTION_GROUPS):
        raise ValueError(f"v2 response groups are {sorted(action)}; expected {list(ACTION_GROUPS)}")
    result: dict[str, np.ndarray] = {}
    for key, width in ACTION_GROUPS.items():
        value = np.asarray(action[key], dtype=np.float32)
        while value.ndim > 2 and value.shape[0] == 1:
            value = value[0]
        expected = (VLA_PREDICTION_HORIZON, width)
        if value.shape != expected:
            raise ValueError(f"v2 action {key} has shape {value.shape}; expected {expected}")
        if not np.isfinite(value).all():
            raise ValueError(f"v2 action {key} contains non-finite values")
        result[key] = value.copy()
    position = result["future_heading_xy_world_z_key_pos"]
    if float(np.max(np.abs(position))) > 5.0:
        raise ValueError("v2 key position exceeds the 5 m fail-closed bound")
    rotation = result["future_heading_key_rot"].reshape(VLA_PREDICTION_HORIZON, NUM_KEYPOINTS, 4)
    result["future_heading_key_rot"] = _canonicalize_quat_sequence(rotation).reshape(
        VLA_PREDICTION_HORIZON, -1
    )
    return result


@dataclass(frozen=True)
class SpatialChunk60:
    request_id: int
    query_step: int
    query_root_xyz: np.ndarray
    query_root_yaw: float
    world_key_pos: np.ndarray
    world_key_rot_xyzw: np.ndarray
    extra_control: np.ndarray
    valid_mask: np.ndarray

    def __post_init__(self) -> None:
        root = np.asarray(self.query_root_xyz, dtype=np.float32).reshape(3)
        position = np.asarray(self.world_key_pos, dtype=np.float32)
        rotation = _canonicalize_quat_sequence(self.world_key_rot_xyzw)
        extra = np.asarray(self.extra_control, dtype=np.float32)
        valid = np.asarray(self.valid_mask, dtype=bool).reshape(-1)
        if position.shape != (VLA_PREDICTION_HORIZON, NUM_KEYPOINTS, 3):
            raise ValueError(f"world position shape is {position.shape}")
        if rotation.shape != (VLA_PREDICTION_HORIZON, NUM_KEYPOINTS, 4):
            raise ValueError(f"world rotation shape is {rotation.shape}")
        if extra.shape != (VLA_PREDICTION_HORIZON, WRIST_DIM + HAND_TARGET_DIM):
            raise ValueError(f"extra-control shape is {extra.shape}")
        if valid.shape != (VLA_PREDICTION_HORIZON,):
            raise ValueError(f"valid-mask shape is {valid.shape}")
        if (
            not np.isfinite(root).all()
            or not np.isfinite(position).all()
            or not np.isfinite(extra).all()
        ):
            raise ValueError("v2 chunk contains non-finite values")
        if not valid.any():
            raise ValueError("v2 chunk has no valid trajectory rows")
        object.__setattr__(self, "query_root_xyz", root)
        object.__setattr__(self, "world_key_pos", position.copy())
        object.__setattr__(self, "world_key_rot_xyzw", rotation.copy())
        object.__setattr__(self, "extra_control", extra.copy())
        object.__setattr__(self, "valid_mask", valid.copy())

    @property
    def control_steps(self) -> np.ndarray:
        return int(self.query_step) + np.arange(VLA_PREDICTION_HORIZON, dtype=np.int64)


def decode_query_action_to_world(
    action: Mapping[str, Any],
    *,
    request_id: int,
    query_step: int,
    query_root_xyz: np.ndarray,
    query_root_yaw: float,
    valid_mask: np.ndarray | None = None,
) -> SpatialChunk60:
    normalized = normalize_v2_action(action)
    query_root_xyz = np.asarray(query_root_xyz, dtype=np.float32).reshape(3)
    heading_position = normalized["future_heading_xy_world_z_key_pos"].reshape(
        VLA_PREDICTION_HORIZON, NUM_KEYPOINTS, 3
    )
    world_position = heading_position.copy()
    world_position[..., :2] = query_root_xyz[None, None, :2] + _rotate_xy(
        heading_position[..., :2], float(query_root_yaw)
    )
    world_position[..., 2] = heading_position[..., 2]
    heading_rotation = normalized["future_heading_key_rot"].reshape(
        VLA_PREDICTION_HORIZON, NUM_KEYPOINTS, 4
    )
    world_rotation = _quat_mul_xyzw(
        _yaw_quat_xyzw(float(query_root_yaw), (VLA_PREDICTION_HORIZON, NUM_KEYPOINTS)),
        heading_rotation,
    )
    if valid_mask is None:
        valid_mask = np.ones(VLA_PREDICTION_HORIZON, dtype=bool)
    return SpatialChunk60(
        request_id=int(request_id),
        query_step=int(query_step),
        query_root_xyz=query_root_xyz,
        query_root_yaw=float(query_root_yaw),
        world_key_pos=world_position,
        world_key_rot_xyzw=world_rotation,
        extra_control=normalized["extra_control_target"],
        valid_mask=valid_mask,
    )


@dataclass(frozen=True)
class TrajectoryWindow:
    control_steps: np.ndarray
    world_key_pos: np.ndarray
    world_key_rot_xyzw: np.ndarray
    extra_control: np.ndarray
    padded: np.ndarray


class WorldTimeTrajectoryBuffer:
    """Integer-control-time trajectory with future-only, event-aware seams."""

    def __init__(self, *, blend_steps: int = SEAM_BLEND_STEPS) -> None:
        self.blend_steps = int(blend_steps)
        if self.blend_steps < 0:
            raise ValueError("blend_steps must be non-negative")
        self._rows: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.last_request_id = -1
        self.last_query_step = -1
        self.last_activation_step = -1

    def clear(self) -> None:
        self._rows.clear()
        self.last_request_id = -1
        self.last_query_step = -1
        self.last_activation_step = -1

    def stitch(self, chunk: SpatialChunk60, activation_step: int) -> None:
        activation_step = int(activation_step)
        if chunk.request_id <= self.last_request_id:
            raise ValueError("out-of-order v2 response would overwrite a newer trajectory")
        if chunk.query_step < self.last_query_step:
            raise ValueError("v2 query control step moved backwards")
        latency = activation_step - int(chunk.query_step)
        if latency < 0:
            raise ValueError("v2 response activation precedes its query")
        if latency > CONTRACT.vla_prediction_horizon - CONTRACT.tracker_window_horizon:
            raise ValueError(
                "v2 response latency "
                f"{latency} cannot form a complete {TRACKER_WINDOW_HORIZON}-row first window"
            )

        for row, control_step in enumerate(chunk.control_steps):
            step = int(control_step)
            if step < activation_step or not bool(chunk.valid_mask[row]):
                continue
            new_pos = chunk.world_key_pos[row]
            new_rot = chunk.world_key_rot_xyzw[row]
            new_extra = chunk.extra_control[row]
            old = self._rows.get(step)
            blend_offset = step - activation_step
            should_blend = (
                old is not None and self.blend_steps > 0 and blend_offset < self.blend_steps
            )
            if should_blend:
                denominator = max(1, self.blend_steps - 1)
                alpha = _smoothstep(blend_offset / denominator)
                old_pos, old_rot, old_extra = old
                position = (1.0 - alpha) * old_pos + alpha * new_pos
                rotation = _slerp_xyzw(old_rot, new_rot, alpha)
                # Only wrists are seam-blended.  The fourteen absolute hand
                # targets follow the new chunk row exactly, matching native
                # GR00T+SONIC and avoiding a blend that weakens full closure.
                extra = np.asarray(new_extra, dtype=np.float32).copy()
                extra[:WRIST_DIM] = (1.0 - alpha) * old_extra[:WRIST_DIM] + alpha * new_extra[
                    :WRIST_DIM
                ]
            else:
                position = new_pos
                rotation = new_rot
                extra = new_extra
            self._rows[step] = (
                np.asarray(position, dtype=np.float32).copy(),
                _normalize_quat_xyzw(rotation).copy(),
                np.asarray(extra, dtype=np.float32).copy(),
            )

        self.last_request_id = int(chunk.request_id)
        self.last_query_step = int(chunk.query_step)
        self.last_activation_step = activation_step
        oldest = activation_step - 2 * VLA_PREDICTION_HORIZON
        for step in [key for key in self._rows if key < oldest]:
            del self._rows[step]

    def sample(self, control_steps: np.ndarray) -> TrajectoryWindow:
        steps = np.asarray(control_steps, dtype=np.int64).reshape(-1)
        if steps.size == 0:
            raise ValueError("cannot sample an empty v2 control-step window")
        if not self._rows:
            raise RuntimeError("v2 trajectory buffer is empty")
        known = np.asarray(sorted(self._rows), dtype=np.int64)
        positions: list[np.ndarray] = []
        rotations: list[np.ndarray] = []
        controls: list[np.ndarray] = []
        padded: list[bool] = []
        for step in steps:
            exact = int(step) in self._rows
            if exact:
                selected = int(step)
            else:
                earlier = known[known <= step]
                selected = int(earlier[-1] if earlier.size else known[0])
            position, rotation, control = self._rows[selected]
            positions.append(position)
            rotations.append(rotation)
            controls.append(control)
            padded.append(not exact)
        return TrajectoryWindow(
            control_steps=steps.copy(),
            world_key_pos=np.stack(positions),
            world_key_rot_xyzw=_canonicalize_quat_sequence(np.stack(rotations)),
            extra_control=np.stack(controls),
            padded=np.asarray(padded, dtype=bool),
        )

    def query_reference_anchor(self, step: int) -> tuple[np.ndarray, float, bool] | None:
        """Read the committed/blended pelvis at query time, never a future endpoint.

        If execution already holds an expired tail, use that same held reference.
        Only an empty buffer bootstraps from measured state; bad time is an error.
        """
        if not self._rows:
            return None
        if int(step) < min(self._rows):
            raise ValueError("query anchor precedes the committed reference timeline")
        window = self.sample(np.asarray([int(step)], dtype=np.int64))
        root = window.world_key_pos[0, 0].copy()
        quat = window.world_key_rot_xyzw[0, 0]
        if not np.isfinite(root).all() or not np.isfinite(quat).all():
            raise ValueError("non-finite reference pelvis anchor")
        return root, _yaw_from_quat_xyzw(quat), bool(window.padded[0])


class RecedingWindowSampler10:
    def build_lowlevel_obs(
        self,
        *,
        live_root_xyz: np.ndarray,
        live_root_yaw: float,
        live_key_pos_world: np.ndarray,
        window: TrajectoryWindow,
    ) -> dict[str, np.ndarray]:
        root = np.asarray(live_root_xyz, dtype=np.float32).reshape(3)
        live_key = np.asarray(live_key_pos_world, dtype=np.float32).reshape(NUM_KEYPOINTS, 3)
        position = np.asarray(window.world_key_pos, dtype=np.float32)
        rotation = np.asarray(window.world_key_rot_xyzw, dtype=np.float32)
        expected_pos = (TRACKER_WINDOW_HORIZON, NUM_KEYPOINTS, 3)
        expected_rot = (TRACKER_WINDOW_HORIZON, NUM_KEYPOINTS, 4)
        if position.shape != expected_pos or rotation.shape != expected_rot:
            raise ValueError(
                f"v2 tracker window is {position.shape}/{rotation.shape}; expected {expected_pos}/{expected_rot}"
            )
        local = position - root[None, None, :]
        local[..., :2] = _rotate_xy(local[..., :2], -float(live_root_yaw))
        difference = position - live_key[None, :, :]
        difference[..., :2] = _rotate_xy(difference[..., :2], -float(live_root_yaw))
        local_rotation = _quat_mul_xyzw(
            _yaw_quat_xyzw(-float(live_root_yaw), (TRACKER_WINDOW_HORIZON, NUM_KEYPOINTS)),
            rotation,
        )
        local_rotation = _canonicalize_quat_sequence(local_rotation)
        actor_future = np.concatenate(
            [
                difference.reshape(TRACKER_WINDOW_HORIZON, -1),
                local.reshape(TRACKER_WINDOW_HORIZON, -1),
                local_rotation.reshape(TRACKER_WINDOW_HORIZON, -1),
            ],
            axis=-1,
        ).astype(np.float32)
        if actor_future.shape != (TRACKER_WINDOW_HORIZON, 60):
            raise AssertionError(actor_future.shape)
        return {
            "future_dif_local_key_pos": difference.reshape(1, -1).astype(np.float32),
            "future_local_key_pos": local.reshape(1, -1).astype(np.float32),
            "future_local_key_rot": local_rotation.reshape(1, -1).astype(np.float32),
            "actor_obs_future": actor_future[None],
            "padded": window.padded.copy(),
        }


def _gripper_indices(robot: Any, side: str) -> np.ndarray:
    resolver = getattr(robot, "_extra_control_gripper_indices", None)
    if callable(resolver):
        result = np.asarray(resolver(side), dtype=np.int32).reshape(-1)
        if result.size:
            return result
    return np.arange(6, 13, dtype=np.int32) if side == "left" else np.arange(13, 20, dtype=np.int32)


def _measured_extra_control(robot: Any) -> np.ndarray:
    data = getattr(robot, "data", None)
    indices = np.asarray(getattr(robot, "extra_control_qpos_indices", []), dtype=np.int64)
    if data is not None and indices.size == 20:
        result = np.asarray(data.qpos[indices], dtype=np.float32)
    elif hasattr(robot, "extra_control_q"):
        result = _flat(robot.extra_control_q)
    elif hasattr(robot, "measured_extra_control_q"):
        result = _flat(robot.measured_extra_control_q)
    else:
        raise RuntimeError("v2 VLA requires measured 20-D wrist/hand state")
    if result.shape != (20,) or not np.isfinite(result).all():
        raise ValueError(f"measured extra-control state has shape {result.shape}")
    return result


def build_v2_state_frame(
    robot: Any, *, query_root_xyz: np.ndarray | None = None, query_root_yaw: float | None = None
) -> dict[str, np.ndarray]:
    if STATE_PELVIS_ANCHOR_POSE:
        if query_root_xyz is None or query_root_yaw is None:
            raise ValueError("State27 must use the SAME saved query anchor as action/previous")
        measured = _measured_extra_control(robot)
        pos, quat = measured_pelvis_pose_in_ground_anchor(
            _flat(robot.pos), _flat(robot.quat), query_root_xyz, query_root_yaw
        )
        # Do not read gvec/omega/body joints: orientation already represents tilt.
        result = dict(
            wrist_pos=measured[:6].copy(),
            hand_joint_pos=measured[6:20].copy(),
            pelvis_heading_xy_world_z_pos=pos,
            pelvis_heading_rot=quat,
        )
        if STATE_BODY_JOINT_ANGLES:
            result.pop("pelvis_heading_xy_world_z_pos")
            result.pop("pelvis_heading_rot")
        if os.environ.get("G1_SPATIAL_STATE_MEASURED_SIXPOINT_POSE") == "1":
            robot._refresh_actual_heading_body_rotations()
            from humanoidverse.utils.g1_measured_sixpoint import (
                KEY_INDICES,
                measured_sixpoint_in_anchor,
            )

            indices = np.asarray(robot.key_points_index, dtype=np.int64)
            if tuple(indices) != KEY_INDICES:
                raise ValueError("Actual six-point body order differs from the calibrated dataset")
            body = _flat(robot.rigid_body_pos_extend).reshape(-1, 3)[indices]
            positions, rotations = measured_sixpoint_in_anchor(
                body,
                _flat(robot._get_obs_local_key_rot()).reshape(6, 4),
                _flat(robot.quat),
                np.asarray(query_root_xyz),
                np.asarray(query_root_yaw),
            )
            result.update(measured_key_pos=positions, measured_key_rot=rotations)
        if STATE_BODY_JOINT_ANGLES:
            from humanoidverse.utils.g1_measured_sixpoint import BODY_JOINT_NAMES

            joints = _flat(robot.q)
            if (
                tuple(robot.dof_names) != BODY_JOINT_NAMES
                or joints.shape != (23,)
                or not np.isfinite(joints).all()
            ):
                raise ValueError("Measured body-joint order/shape differs from recorded state85")
            result["body_joint_pos"] = joints.copy()
        return result
    if os.environ.get("G1_SPATIAL_STATE_GRAVITY_HANDS_ONLY") == "1":
        # Do not read body q, angular velocity, six-point poses, target angles,
        # or closure projections on the current-only gravity/hands profile.
        gravity = _flat(robot.gvec)
        measured = _measured_extra_control(robot)
        if gravity.shape != (3,) or not np.isfinite(gravity).all():
            raise ValueError("State23 requires measured projected gravity3")
        result = dict(
            proprio=gravity.copy(),
            wrist_pos=measured[:6].copy(),
            hand_joint_pos=measured[6:20].copy(),
        )
        return result
    proprio = np.concatenate([_flat(robot.omega), _flat(robot.gvec), _flat(robot.q)])
    root = _flat(robot.pos)
    yaw = _yaw_from_quat_xyzw(robot.quat)
    indices = np.asarray(robot.key_points_index, dtype=np.int32)
    body = np.asarray(robot.rigid_body_pos_extend, dtype=np.float32).reshape(-1, 3)
    key_pos = body[indices]
    heading_pos = key_pos.copy()
    heading_pos[..., :2] = _rotate_xy(key_pos[..., :2] - root[None, :2], -yaw)
    heading_pos[..., 2] = key_pos[..., 2]
    extra = _measured_extra_control(robot)
    open_q = _flat(robot.extra_control_open_q)
    closed_q = _flat(robot.extra_control_closed_q)
    closure = np.zeros(GRIPPER_STATE_DIM, dtype=np.float32)
    for side_index, side in enumerate(("left", "right")):
        side_indices = _gripper_indices(robot, side)
        direction = closed_q[side_indices] - open_q[side_indices]
        denominator = float(np.dot(direction, direction))
        if denominator < 1e-10:
            raise RuntimeError(f"v2 {side} gripper template is degenerate")
        closure[side_index] = np.clip(
            np.dot(extra[side_indices] - open_q[side_indices], direction) / denominator,
            0.0,
            1.0,
        )
    result = {
        "proprio": proprio.astype(np.float32),
        "heading_xy_world_z_key_pos": heading_pos.reshape(-1).astype(np.float32),
        "heading_key_rot": _flat(robot._get_obs_local_key_rot()),
        "wrist_pos": extra[:WRIST_DIM].copy(),
        "gripper_state": closure,
    }
    for key, width in STATE_GROUPS.items():
        if result[key].shape != (width,) or not np.isfinite(result[key]).all():
            raise ValueError(f"v2 state {key} has invalid shape/value {result[key].shape}")
    return result


def reanchor_state_history(
    history: Sequence[dict[str, np.ndarray]],
    query_root_xyz: np.ndarray,
    query_root_yaw: float,
) -> list[dict[str, np.ndarray]]:
    """Reuse the ground-pose transform for every measured historical frame.

    Stored snapshots are immutable. Joints stay measured; world Z is never
    translated by the anchor. This mirrors training/cache extract_step_data.
    """
    from humanoidverse.utils.g1_measured_sixpoint import reanchor_sixpoint

    frames = []
    for saved in history:
        frame = {key: np.array(saved[key], copy=True) for key in STATE_GROUPS}
        old_root = saved["_state_anchor_xyz"]
        old_yaw = float(saved["_state_anchor_yaw"])
        if "pelvis_heading_xy_world_z_pos" in saved:
            local_pos = saved["pelvis_heading_xy_world_z_pos"]
            world_pos = local_pos.copy()
            world_pos[:2] = old_root[:2] + _rotate_xy(local_pos[:2], old_yaw)
            world_rot = _quat_mul_xyzw(_yaw_quat_xyzw(old_yaw), saved["pelvis_heading_rot"])
            frame["pelvis_heading_xy_world_z_pos"], frame["pelvis_heading_rot"] = (
                measured_pelvis_pose_in_ground_anchor(
                    world_pos, world_rot, query_root_xyz, query_root_yaw
                )
            )
        if "measured_key_pos" in frame:
            pos, rot = reanchor_sixpoint(
                frame["measured_key_pos"][None],
                frame["measured_key_rot"][None],
                old_root[None],
                np.asarray([old_yaw]),
                query_root_xyz,
                query_root_yaw,
            )
            frame["measured_key_pos"], frame["measured_key_rot"] = pos[0], rot[0]
        frames.append(frame)
    return frames


def build_v2_policy_observation(
    history: list[dict[str, np.ndarray]],
    image: np.ndarray,
    task: str,
    *,
    image_history: Sequence[np.ndarray] | None = None,
    visual_history_frames: int = 1,
    previous_chunk_metadata: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    if not history:
        raise ValueError("v2 VLA state history is empty")
    if int(visual_history_frames) not in (1, 3):
        raise ValueError(
            f"v2 visual history must contain 1 or 3 frames, got {visual_history_frames}"
        )
    source_images = list(image_history) if image_history is not None else [image]
    if not source_images:
        raise ValueError("v2 ego image history is empty")
    source_images = source_images[-int(visual_history_frames) :]
    while len(source_images) < int(visual_history_frames):
        source_images.insert(0, source_images[0])
    stereo = isinstance(source_images[-1], Mapping)
    keys = ("ego_left", "ego_right") if stereo else ("ego_view",)
    if stereo and any(not isinstance(v, Mapping) or set(v) != set(keys) for v in source_images):
        raise ValueError("Stereo temporal frames require the same two real eye keys")
    video = {}
    for key in keys:
        image_frames = [np.asarray(v[key] if stereo else v) for v in source_images]
        expected_shape = image_frames[-1].shape
        if any(
            v.dtype != np.uint8 or v.ndim != 3 or v.shape[-1] != 3 or v.shape != expected_shape
            for v in image_frames
        ):
            raise ValueError("v2 image history requires same-shape uint8 RGB per physical eye")
        if stereo and expected_shape != (320, 320, 3):
            raise ValueError("Stereo outer crop must be320square")
        video[key] = np.stack(image_frames, axis=0)[None]
    frames = list(history[-STATE_HISTORY:])
    while len(frames) < STATE_HISTORY:
        frames.insert(0, frames[0])
    observation = {
        "video": video,
        "state": {
            key: np.stack([frame[key] for frame in frames], axis=0)[None] for key in STATE_GROUPS
        },
        "language": {"task": [[str(task).strip()]]},
    }
    if previous_chunk_metadata is not None:
        observation["metadata"] = {
            key: np.asarray(value)[None] for key, value in previous_chunk_metadata.items()
        }
    return observation


def build_previous_chunk_runtime_metadata(
    previous_chunk: SpatialChunk60 | None,
    *,
    query_step: int,
    query_root_xyz: np.ndarray,
    query_root_yaw: float,
) -> dict[str, np.ndarray]:
    """Express the predecessor's remaining world plan in this query frame."""

    aligned = np.zeros((VLA_PREDICTION_HORIZON, ACTION_STEP_DIM), dtype=np.float32)
    valid = np.zeros(VLA_PREDICTION_HORIZON, dtype=np.float32)
    if previous_chunk is None:
        return {
            PREVIOUS_CHUNK_CONDITION_KEY: aligned,
            PREVIOUS_CHUNK_VALID_MASK_KEY: valid,
            PREVIOUS_CHUNK_AVAILABLE_KEY: np.asarray([0.0], dtype=np.float32),
        }
    root = np.asarray(query_root_xyz, dtype=np.float32).reshape(3)
    start = int(query_step) - int(previous_chunk.query_step)
    for current_index in range(VLA_PREDICTION_HORIZON):
        previous_index = start + current_index
        if not 0 <= previous_index < VLA_PREDICTION_HORIZON:
            continue
        if not bool(previous_chunk.valid_mask[previous_index]):
            continue
        world_pos = previous_chunk.world_key_pos[previous_index]
        heading_pos = world_pos.copy()
        heading_pos[:, :2] = _rotate_xy(world_pos[:, :2] - root[None, :2], -float(query_root_yaw))
        heading_pos[:, 2] = world_pos[:, 2]
        inverse_heading = _yaw_quat_xyzw(-float(query_root_yaw), (NUM_KEYPOINTS,))
        heading_rot = _normalize_quat_xyzw(
            _quat_mul_xyzw(inverse_heading, previous_chunk.world_key_rot_xyzw[previous_index])
        )
        aligned[current_index] = np.concatenate(
            [
                heading_pos.reshape(-1),
                heading_rot.reshape(-1),
                previous_chunk.extra_control[previous_index],
            ]
        )
        valid[current_index] = 1.0
    available = float(np.any(valid > 0.5))
    return {
        PREVIOUS_CHUNK_CONDITION_KEY: aligned,
        PREVIOUS_CHUNK_VALID_MASK_KEY: valid,
        PREVIOUS_CHUNK_AVAILABLE_KEY: np.asarray([available], dtype=np.float32),
    }


def build_previous_chunk_residual_runtime_metadata(
    previous_chunk: SpatialChunk60 | None,
    *,
    query_step: int,
    query_root_xyz: np.ndarray,
    query_root_yaw: float,
) -> dict[str, np.ndarray]:
    """Build the isolated overlap40 condition for residual-v2 checkpoints.

    The existing previous_chunk_v1 builder remains authoritative for query
    time and heading-frame alignment.  Only the 40 potentially overlapping
    rows are transmitted.  Residual reconstruction happens inside the model;
    the policy response and trajectory buffer remain absolute 60x62.
    """

    legacy = build_previous_chunk_runtime_metadata(
        previous_chunk,
        query_step=query_step,
        query_root_xyz=query_root_xyz,
        query_root_yaw=query_root_yaw,
    )
    return {
        RESIDUAL_PREVIOUS_CHUNK_CONDITION_KEY: legacy[PREVIOUS_CHUNK_CONDITION_KEY][
            :PREVIOUS_CHUNK_OVERLAP_HORIZON
        ].copy(),
        RESIDUAL_PREVIOUS_CHUNK_VALID_MASK_KEY: legacy[PREVIOUS_CHUNK_VALID_MASK_KEY][
            :PREVIOUS_CHUNK_OVERLAP_HORIZON
        ].copy(),
        RESIDUAL_PREVIOUS_CHUNK_AVAILABLE_KEY: legacy[PREVIOUS_CHUNK_AVAILABLE_KEY].copy(),
    }


def build_previous_chunk_absolute40_runtime_metadata(
    previous_chunk: SpatialChunk60 | None,
    *,
    query_step: int,
    query_root_xyz: np.ndarray,
    query_root_yaw: float,
) -> dict[str, np.ndarray]:
    """Build query-rebased absolute overlap40 under generic keys.

    RTC checkpoints reuse this exact time/anchor conversion as transport:
    prefix=aligned[:20] (nominal old[20:40]). The remaining20 rows are NOT
    frozen or appended as condition tokens by the RTC action head.
    """

    legacy = build_previous_chunk_runtime_metadata(
        previous_chunk,
        query_step=query_step,
        query_root_xyz=query_root_xyz,
        query_root_yaw=query_root_yaw,
    )
    return {
        PREVIOUS_CHUNK_CONDITION_KEY: legacy[PREVIOUS_CHUNK_CONDITION_KEY][
            :PREVIOUS_CHUNK_OVERLAP_HORIZON
        ].copy(),
        PREVIOUS_CHUNK_VALID_MASK_KEY: legacy[PREVIOUS_CHUNK_VALID_MASK_KEY][
            :PREVIOUS_CHUNK_OVERLAP_HORIZON
        ].copy(),
        PREVIOUS_CHUNK_AVAILABLE_KEY: legacy[PREVIOUS_CHUNK_AVAILABLE_KEY].copy(),
    }


@dataclass
class RecedingV2ControllerConfig:
    enabled: bool
    host: str
    port: int
    timeout_ms: int
    task: str
    runtime_manifest: str | None = None
    lowlevel_onnx: str | None = None
    vla_checkpoint: str | None = None
    vla_checkpoint_sha256: str | None = None
    gripper_template_version: str | None = None
    max_consecutive_failures: int = 3
    stand_min_s: float = 2.0
    stand_stable_s: float = 0.5
    stand_timeout_s: float = 10.0
    max_base_linear_speed_m_s: float = 0.10
    max_base_angular_speed_rad_s: float = 0.25
    max_joint_speed_rms_rad_s: float = 0.35
    max_tilt_rad: float = 0.18
    # The six-task 50 Hz command references reach about 1.83 rad/s.  Keep a
    # small safety margin while preserving the reference instead of silently
    # clipping it to the previous 0.6 rad/s default.
    max_wrist_target_velocity_rad_s: float = 2.0
    # Diffusion hand targets fluctuate slightly around mechanical full close.
    # Match collection-time transport force with an explicit close/open
    # hysteresis instead of requiring an exact 0.995 target every tick.
    gripper_hold_engage_closure: float = 0.90
    gripper_hold_release_closure: float = 0.50
    # Offline evaluation may advance MuJoCo faster than wall time.  At each
    # fixed 20-tick activation boundary, wait for the already-submitted query
    # instead of letting a fast simulator defer it to the following boundary.
    wait_for_boundary_response: bool = False

    @classmethod
    def from_env(cls) -> "RecedingV2ControllerConfig":
        return cls(
            enabled=_bool_env("GROOT_SPATIAL_VLA_RECEDING_V2_ENABLED", False),
            host=os.environ.get(
                "GROOT_SPATIAL_V2_POLICY_HOST",
                os.environ.get("GROOT_SPATIAL_POLICY_HOST", "127.0.0.1"),
            ),
            port=int(
                os.environ.get(
                    "GROOT_SPATIAL_V2_POLICY_PORT",
                    os.environ.get("GROOT_SPATIAL_POLICY_PORT", "5555"),
                )
            ),
            timeout_ms=int(os.environ.get("GROOT_SPATIAL_V2_POLICY_TIMEOUT_MS", "15000")),
            task=os.environ.get("GROOT_SPATIAL_V2_TASK", "pick up the bottle").strip(),
            runtime_manifest=os.environ.get("GROOT_SPATIAL_V2_RUNTIME_MANIFEST"),
            lowlevel_onnx=os.environ.get("CHECKPOINT_PATH"),
            vla_checkpoint=os.environ.get("GROOT_SPATIAL_V2_VLA_CHECKPOINT"),
            vla_checkpoint_sha256=os.environ.get("GROOT_SPATIAL_V2_VLA_CHECKPOINT_SHA256"),
            gripper_template_version=os.environ.get("GROOT_SPATIAL_V2_GRIPPER_TEMPLATE_VERSION"),
            max_consecutive_failures=max(
                1, int(os.environ.get("GROOT_SPATIAL_V2_MAX_FAILURES", "3"))
            ),
            stand_min_s=max(0.0, float(os.environ.get("GROOT_SPATIAL_V2_STAND_MIN_S", "2.0"))),
            stand_stable_s=max(
                0.0, float(os.environ.get("GROOT_SPATIAL_V2_STAND_STABLE_S", "0.5"))
            ),
            stand_timeout_s=max(
                0.0, float(os.environ.get("GROOT_SPATIAL_V2_STAND_TIMEOUT_S", "10.0"))
            ),
            max_wrist_target_velocity_rad_s=float(
                os.environ.get("GROOT_SPATIAL_V2_MAX_WRIST_TARGET_VELOCITY_RAD_S", "2.0")
            ),
            gripper_hold_engage_closure=float(
                os.environ.get("GROOT_SPATIAL_V2_GRIPPER_HOLD_ENGAGE_CLOSURE", "0.90")
            ),
            gripper_hold_release_closure=float(
                os.environ.get("GROOT_SPATIAL_V2_GRIPPER_HOLD_RELEASE_CLOSURE", "0.50")
            ),
            wait_for_boundary_response=_bool_env(
                "GROOT_SPATIAL_V2_WAIT_FOR_BOUNDARY_RESPONSE", False
            ),
        )


def default_v2_policy_client_factory(config: RecedingV2ControllerConfig) -> Any:
    import msgpack
    import msgpack_numpy as mnp
    import zmq

    class PolicyClient:
        def __init__(self) -> None:
            self.context = zmq.Context()
            self.socket = self.context.socket(zmq.REQ)
            self.socket.setsockopt(zmq.RCVTIMEO, int(config.timeout_ms))
            self.socket.setsockopt(zmq.SNDTIMEO, int(config.timeout_ms))
            self.socket.connect(f"tcp://{config.host}:{config.port}")

        def _call(
            self, endpoint: str, data: dict | None = None, requires_input: bool = True
        ) -> Any:
            request: dict[str, Any] = {"endpoint": endpoint}
            if requires_input:
                request["data"] = data
            self.socket.send(msgpack.packb(request, default=mnp.encode))
            response = msgpack.unpackb(self.socket.recv(), object_hook=mnp.decode, raw=False)
            if isinstance(response, dict) and "error" in response:
                raise RuntimeError(response["error"])
            return response

        def ping(self) -> bool:
            return bool(self._call("ping", requires_input=False))

        def reset(self) -> Any:
            return self._call("reset", {"options": None})

        def get_action(self, observation: dict[str, Any]) -> Any:
            return tuple(self._call("get_action", {"observation": observation, "options": None}))

        def close(self) -> None:
            self.socket.close(linger=0)
            self.context.term()

    client = PolicyClient()
    if not client.ping():
        client.close()
        raise ConnectionError(f"v2 policy server is unreachable at {config.host}:{config.port}")
    client.reset()
    return client


@dataclass(frozen=True)
class _PendingRequest:
    request_id: int
    query_step: int
    query_root_xyz: np.ndarray
    query_root_yaw: float
    submitted_wall_s: float
    warmup: bool = False


class G1SpatialVLARecedingV2Controller:
    # See the v1 controller contract: the last fourteen action dimensions are
    # physical hand-joint targets, not two scalar closure commands.
    direct_hand_joint_control = True

    def __init__(
        self,
        config: RecedingV2ControllerConfig,
        *,
        client_factory: Callable[
            [RecedingV2ControllerConfig], Any
        ] = default_v2_policy_client_factory,
    ) -> None:
        self.config = config
        if not config.runtime_manifest:
            raise ValueError("GROOT_SPATIAL_V2_RUNTIME_MANIFEST is required for v2")
        manifest = json.loads(Path(config.runtime_manifest).expanduser().read_text())
        validate_runtime_manifest(manifest)
        if not config.lowlevel_onnx:
            raise ValueError("CHECKPOINT_PATH must name the v2 low-level ONNX")
        if sha256_artifact(config.lowlevel_onnx) != manifest["lowlevel_onnx_sha256"]:
            raise ValueError("v2 low-level ONNX hash does not match runtime manifest")
        configured_vla_hash = config.vla_checkpoint_sha256
        if config.vla_checkpoint:
            local_vla_hash = sha256_artifact(config.vla_checkpoint)
            if configured_vla_hash and configured_vla_hash != local_vla_hash:
                raise ValueError("configured VLA path/hash disagree")
            configured_vla_hash = local_vla_hash
        if not configured_vla_hash:
            raise ValueError(
                "set GROOT_SPATIAL_V2_VLA_CHECKPOINT or GROOT_SPATIAL_V2_VLA_CHECKPOINT_SHA256"
            )
        if configured_vla_hash != manifest["vla_checkpoint_sha256"]:
            raise ValueError("v2 VLA checkpoint hash does not match runtime manifest")
        if not config.gripper_template_version:
            raise ValueError("GROOT_SPATIAL_V2_GRIPPER_TEMPLATE_VERSION is required")
        if config.gripper_template_version != manifest["gripper_template_version"]:
            raise ValueError("v2 gripper template version does not match runtime manifest")
        self.runtime_manifest = manifest
        self.client = client_factory(config)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="g1-vla-v2")
        self.history: deque[dict[str, np.ndarray]] = deque(maxlen=STATE_HISTORY)
        self.image_history: deque[tuple[int, np.ndarray]] = deque(maxlen=3)
        self.buffer = WorldTimeTrajectoryBuffer()
        self.sampler = RecedingWindowSampler10()
        self.pending: Future | None = None
        self.pending_request: _PendingRequest | None = None
        self.ready_chunk: SpatialChunk60 | None = None
        self.last_activated_chunk: SpatialChunk60 | None = None
        self.ready_step = -1
        self.ready_wall_latency_s = 0.0
        self.next_request_id = 0
        self.last_submitted_step = -1
        self.failures = 0
        self.closed = False
        self._contract_checked = False
        self._stand_elapsed_steps = 0
        self._stand_stable_steps = 0
        self._stand_complete = False
        self._warmup_started = False
        self._warmup_complete = False
        self._last_applied_wrist_target: np.ndarray | None = None
        self._last_applied_wrist_step = -1

    def reset(self) -> None:
        if self.pending is not None:
            self.pending.cancel()
        self.pending = None
        self.pending_request = None
        self.ready_chunk = None
        self.last_activated_chunk = None
        self.ready_step = -1
        self.ready_wall_latency_s = 0.0
        self.history.clear()
        self.image_history.clear()
        self.buffer.clear()
        self.next_request_id = 0
        self.last_submitted_step = -1
        self.failures = 0
        self._contract_checked = False
        self._stand_elapsed_steps = 0
        self._stand_stable_steps = 0
        self._stand_complete = False
        self._warmup_started = False
        self._warmup_complete = False
        self._last_applied_wrist_target = None
        self._last_applied_wrist_step = -1

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.pending is not None:
            self.pending.cancel()
        self.executor.shutdown(wait=True, cancel_futures=True)
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def _fail_closed(self, robot: Any, reason: str) -> None:
        robot._force_stand_reference = True
        robot._stop_requested = True
        robot._groot_spatial_vla_control_active = False
        robot._groot_spatial_v2_failure_reason = str(reason)
        print(f"[g1-vla-v2] fail-closed: {reason}", flush=True)

    def _check_robot_contract(self, robot: Any) -> None:
        if self._contract_checked:
            return
        validate_control_dt(float(robot.dt))
        future_steps = int(
            getattr(getattr(robot, "cfg", object()), "obs", {}).get("future_ref_steps", -1)
        )
        if future_steps != TRACKER_WINDOW_HORIZON:
            raise ValueError(
                f"v2 robot future_ref_steps={future_steps}; expected {TRACKER_WINDOW_HORIZON}"
            )
        actor_obs = set(
            getattr(getattr(robot.cfg, "obs", object()), "obs_dict", {}).get("actor_obs", [])
        )
        forbidden = sorted(actor_obs.intersection(FORBIDDEN_VLA_STATE_FIELDS))
        if forbidden:
            raise ValueError(f"v2 low-level actor contains forbidden phase fields: {forbidden}")
        body_names = list(robot.rigid_body_names_extend)
        actual_keypoints = [body_names[int(index)] for index in robot.key_points_index]
        expected_keypoints = list(self.runtime_manifest["keypoint_names"])
        if actual_keypoints != expected_keypoints:
            raise ValueError(
                f"v2 runtime keypoint order is {actual_keypoints}; expected {expected_keypoints}"
            )
        hold_force = getattr(robot, "_gripper_hold_force", None)
        configure_hysteresis = getattr(hold_force, "set_reference_hysteresis", None)
        if not callable(configure_hysteresis):
            raise ValueError(
                "v2 direct-hand runtime requires GripperHoldForce reference hysteresis"
            )
        configure_hysteresis(
            engage_closure=self.config.gripper_hold_engage_closure,
            release_closure=self.config.gripper_hold_release_closure,
        )
        # The rollout recorder fixes each diagnostic field's shape from its
        # first frame.  Initialize these before the first VLA response so the
        # later six-joint wrist diagnostics are not silently recorded as
        # zero-width arrays.
        robot._groot_spatial_v2_raw_wrist_target = np.full(WRIST_DIM, np.nan, dtype=np.float32)
        robot._groot_spatial_v2_active_chunk_wrist_span_deg = np.full(
            WRIST_DIM, np.nan, dtype=np.float32
        )
        robot._groot_spatial_v2_active_chunk_wrist_max_velocity_rad_s = float("nan")
        self._contract_checked = True

    def _stand_ready(self, robot: Any) -> bool:
        if self._stand_complete:
            return True
        # The simulator is reset from the selected rollout's bootstrap motion.
        # Stabilize against that same frame instead of the fixed world-origin
        # cfg.init_state reference.
        robot._groot_spatial_vla_stand_reference_from_motion_frame0 = True
        self._stand_elapsed_steps += 1
        if (
            self._warmup_complete
            and self.config.stand_min_s == 0.0
            and self.config.stand_stable_s == 0.0
        ):
            # Training/collection begins the dynamic reference at bootstrap
            # frame 0.  A closed-loop-only static hold changes both the state
            # history and the low-level policy regime, and can excite a motion
            # tracker that was trained on moving references.  With the warmup
            # chunk already available, activate it immediately.
            self._stand_complete = True
            robot._groot_spatial_vla_stand_gate_complete = True
            print(
                "[g1-vla-v2] pre-switch stand gate bypassed; "
                "collection-aligned activation from bootstrap frame 0",
                flush=True,
            )
            return True
        linear = float(np.linalg.norm(_flat(getattr(robot, "vel", np.zeros(3)))))
        angular = float(np.linalg.norm(_flat(getattr(robot, "omega", np.zeros(3)))))
        dq = _flat(getattr(robot, "dq", np.zeros(0)))
        joint_rms = float(np.sqrt(np.mean(np.square(dq)))) if dq.size else 0.0
        gravity = _flat(getattr(robot, "gvec", np.zeros(3)))
        gravity_norm = float(np.linalg.norm(gravity))
        tilt = (
            float(np.arccos(np.clip(-gravity[2] / gravity_norm, -1.0, 1.0)))
            if gravity.size >= 3 and gravity_norm > 1e-6
            else float("inf")
        )
        stable = (
            linear <= self.config.max_base_linear_speed_m_s
            and angular <= self.config.max_base_angular_speed_rad_s
            and joint_rms <= self.config.max_joint_speed_rms_rad_s
            and tilt <= self.config.max_tilt_rad
        )
        self._stand_stable_steps = self._stand_stable_steps + 1 if stable else 0
        elapsed = self._stand_elapsed_steps * float(robot.dt)
        stable_s = self._stand_stable_steps * float(robot.dt)
        robot._force_stand_reference = True
        robot._groot_spatial_vla_control_active = False
        if self.config.stand_timeout_s > 0.0 and elapsed >= self.config.stand_timeout_s:
            self._fail_closed(robot, "v2 stand stabilization timed out")
            return False
        if (
            self._warmup_complete
            and elapsed >= self.config.stand_min_s
            and stable_s >= self.config.stand_stable_s
        ):
            self._stand_complete = True
            robot._groot_spatial_vla_stand_gate_complete = True
        return self._stand_complete

    def _submit(self, robot: Any, step: int, *, warmup: bool = False) -> None:
        stereo = bool(os.environ.get("GROOT_SPATIAL_STEREO_CAMERA_PROFILES"))
        getter = getattr(
            robot,
            "get_groot_spatial_latest_images" if stereo else "get_groot_spatial_latest_image",
            None,
        )
        image = getter() if callable(getter) else None
        if image is None:
            raise RuntimeError("v2 VLA requires a live ego image")
        visual_history_frames = int(self.runtime_manifest.get("visual_history_frames", 1))
        query_images: list[np.ndarray] | None = None
        if visual_history_frames > 1 and not warmup:
            image = (
                {key: np.asarray(value, dtype=np.uint8).copy() for key, value in image.items()}
                if isinstance(image, Mapping)
                else np.asarray(image, dtype=np.uint8).copy()
            )
            if self.image_history:
                previous_step = int(self.image_history[-1][0])
                if int(step) - previous_step != VLA_QUERY_INTERVAL_STEPS:
                    # A missed query boundary makes the nominal [-2,-1,0]
                    # timing false.  Discard stale history and safely fall
                    # back to repeat-current padding for this request.
                    self.image_history.clear()
                    self.history.clear()
                    robot._groot_spatial_v2_visual_history_reset_count = (
                        int(getattr(robot, "_groot_spatial_v2_visual_history_reset_count", 0)) + 1
                    )
            self.image_history.append((int(step), image))
            query_images = [entry[1] for entry in self.image_history]
            robot._groot_spatial_v2_visual_history_valid_frames = len(query_images)
        query_root_xyz = _flat(robot.pos).reshape(3).copy()
        query_root_yaw = _yaw_from_quat_xyzw(robot.quat)
        anchor_source = self.runtime_manifest.get("query_anchor_source", "measured_pelvis")
        anchor_padded = False
        if anchor_source == "reference_pelvis" and not warmup:
            reference_anchor = self.buffer.query_reference_anchor(int(step))
            if reference_anchor is not None:
                query_root_xyz, query_root_yaw, anchor_padded = reference_anchor
            else:
                anchor_source = "measured_pelvis_bootstrap"
        robot._groot_spatial_v2_query_anchor_source = anchor_source
        robot._groot_spatial_v2_query_anchor_padded = anchor_padded
        robot._groot_spatial_v2_query_anchor_xy_yaw = np.asarray(
            [*query_root_xyz[:2], query_root_yaw], dtype=np.float32
        )
        # Resolve the reference/query anchor BEFORE expressing measured state.
        # The same immutable anchor is also used by previous and the response.
        frame = build_v2_state_frame(
            robot, query_root_xyz=query_root_xyz, query_root_yaw=query_root_yaw
        )
        if STATE_PELVIS_ANCHOR_POSE and STATE_HISTORY > 1:
            frame["_state_anchor_xyz"] = query_root_xyz.copy()
            frame["_state_anchor_yaw"] = np.asarray(query_root_yaw)
        if warmup:
            observation_history = [frame]
        else:
            self.history.append(frame)
            observation_history = list(self.history)
        if STATE_PELVIS_ANCHOR_POSE and STATE_HISTORY > 1:
            observation_history = reanchor_state_history(
                observation_history,
                query_root_xyz,
                query_root_yaw,
            )
        previous_metadata = None
        if bool(self.runtime_manifest.get("previous_chunk_conditioning", False)):
            previous_abi = self.runtime_manifest.get("previous_chunk_abi")
            if previous_abi == RESIDUAL_PREVIOUS_CHUNK_ABI:
                previous_builder = build_previous_chunk_residual_runtime_metadata
            elif previous_abi == ABSOLUTE_PREVIOUS40_ABI:
                previous_builder = build_previous_chunk_absolute40_runtime_metadata
            else:
                previous_builder = build_previous_chunk_runtime_metadata
            previous_metadata = previous_builder(
                self.last_activated_chunk,
                query_step=int(step),
                query_root_xyz=query_root_xyz,
                query_root_yaw=query_root_yaw,
            )
        observation = build_v2_policy_observation(
            observation_history,
            image,
            self.config.task,
            image_history=query_images,
            visual_history_frames=visual_history_frames,
            previous_chunk_metadata=previous_metadata,
        )
        request = _PendingRequest(
            request_id=-1 if warmup else self.next_request_id,
            query_step=int(step),
            query_root_xyz=query_root_xyz,
            query_root_yaw=query_root_yaw,
            submitted_wall_s=time.monotonic(),
            warmup=bool(warmup),
        )
        self.pending_request = request
        self.pending = self.executor.submit(self.client.get_action, observation)
        if warmup:
            self._warmup_started = True
            robot._groot_spatial_v2_warmup_started = True
        else:
            self.last_submitted_step = int(step)
            self.next_request_id += 1
            robot._groot_spatial_vla_submit_count = self.next_request_id

    def _collect(self, robot: Any, step: int) -> None:
        if self.pending is None or not self.pending.done():
            return
        request = self.pending_request
        try:
            if request is None:
                raise RuntimeError("v2 completed response has no query anchor")
            action, info = self.pending.result()
            wall_latency_s = time.monotonic() - request.submitted_wall_s
            if request.warmup:
                # Exercise the complete image/model/action path before the first
                # scheduled query.  The output is deliberately discarded: it
                # has no valid 2.5 Hz activation boundary.
                normalize_v2_action(action)
                self._warmup_complete = True
                self.failures = 0
                robot._groot_spatial_v2_warmup_complete = True
                robot._groot_spatial_v2_warmup_wall_latency_s = wall_latency_s
                print(
                    "[g1-vla-v2] warmup complete "
                    f"completion_step={int(step)} wall_latency_s={wall_latency_s:.4f}",
                    flush=True,
                )
                return
            valid_mask = None
            if isinstance(info, Mapping) and "action_valid_mask" in info:
                valid_mask = np.asarray(info["action_valid_mask"], dtype=bool)
            chunk = decode_query_action_to_world(
                action,
                request_id=request.request_id,
                query_step=request.query_step,
                query_root_xyz=request.query_root_xyz,
                query_root_yaw=request.query_root_yaw,
                valid_mask=valid_mask,
            )
            if self.ready_chunk is not None:
                raise RuntimeError("v2 completed response would overwrite an unactivated chunk")
            self.ready_chunk = chunk
            self.ready_step = int(step)
            self.ready_wall_latency_s = wall_latency_s
            self.failures = 0
            completion_latency = int(step) - request.query_step
            robot._groot_spatial_v2_completion_latency_steps = completion_latency
            robot._groot_spatial_v2_completion_latency_s = (
                completion_latency * CONTRACT.reference_dt_s
            )
            robot._groot_spatial_v2_wall_latency_s = wall_latency_s
            robot._groot_spatial_vla_receive_count = (
                int(getattr(robot, "_groot_spatial_vla_receive_count", 0)) + 1
            )
            print(
                "[g1-vla-v2] response ready "
                f"request_id={request.request_id} query_step={request.query_step} "
                f"ready_step={int(step)} completion_latency_steps={completion_latency} "
                f"wall_latency_s={wall_latency_s:.4f}",
                flush=True,
            )
        except Exception as exc:
            self.failures += 1
            if request is not None and request.warmup:
                self._warmup_started = False
            robot._groot_spatial_vla_last_error = f"{type(exc).__name__}: {exc}"
            if self.failures >= self.config.max_consecutive_failures:
                self._fail_closed(robot, robot._groot_spatial_vla_last_error)
        finally:
            self.pending = None
            self.pending_request = None

    def _activate_ready(self, robot: Any, step: int) -> bool:
        if self.ready_chunk is None:
            return False
        step = int(step)
        if step % VLA_QUERY_INTERVAL_STEPS != 0:
            raise ValueError(f"v2 chunk activation step {step} is not a 2.5 Hz boundary")
        chunk = self.ready_chunk
        activation_latency = step - int(chunk.query_step)
        self.buffer.stitch(chunk, activation_step=step)
        self.last_activated_chunk = chunk
        wrist = np.asarray(chunk.extra_control[:, :WRIST_DIM], dtype=np.float64)
        wrist_span_deg = np.degrees(np.ptp(wrist, axis=0))
        wrist_speed = np.abs(np.diff(wrist, axis=0)) / CONTRACT.reference_dt_s
        robot._groot_spatial_v2_latency_steps = activation_latency
        robot._groot_spatial_v2_latency_s = activation_latency * CONTRACT.reference_dt_s
        robot._groot_spatial_v2_activation_step = step
        robot._groot_spatial_v2_active_chunk_wrist_span_deg = wrist_span_deg.astype(np.float32)
        robot._groot_spatial_v2_active_chunk_wrist_max_velocity_rad_s = float(
            np.max(wrist_speed) if wrist_speed.size else 0.0
        )
        print(
            "[g1-vla-v2] response activated "
            f"request_id={chunk.request_id} query_step={chunk.query_step} "
            f"ready_step={self.ready_step} activation_step={step} "
            f"activation_latency_steps={activation_latency} "
            f"wall_latency_s={self.ready_wall_latency_s:.4f}",
            flush=True,
        )
        self.ready_chunk = None
        self.ready_step = -1
        self.ready_wall_latency_s = 0.0
        return True

    def _apply_extra_control(self, robot: Any, window: TrajectoryWindow) -> None:
        current = np.asarray(window.extra_control[0], dtype=np.float64)
        following = np.asarray(window.extra_control[1], dtype=np.float64)
        target = np.asarray(robot.extra_control_target_q, dtype=np.float64).copy()
        current_step = int(np.asarray(window.control_steps).reshape(-1)[0])
        # KickMotionLib refreshes ``robot.extra_control_target_q`` before the
        # VLA controller runs on every tick.  Using that refreshed bootstrap
        # wrist value as the slew-limit origin traps the VLA command within
        # one max-step forever.  Own the applied wrist state here and advance
        # it exactly once per 50 Hz control step.
        previous_wrist = self._last_applied_wrist_target
        if previous_wrist is None or self._last_applied_wrist_step != current_step - 1:
            previous_wrist = target[:WRIST_DIM].copy()
        applied_wrist = _rate_limit_wrist_target(
            previous_wrist,
            current[:WRIST_DIM],
            max_velocity_rad_s=self.config.max_wrist_target_velocity_rad_s,
        )
        target[:WRIST_DIM] = applied_wrist
        following_wrist = _rate_limit_wrist_target(
            applied_wrist,
            following[:WRIST_DIM],
            max_velocity_rad_s=self.config.max_wrist_target_velocity_rad_s,
        )
        hand_indices = np.concatenate(
            [_gripper_indices(robot, "left"), _gripper_indices(robot, "right")]
        )
        if hand_indices.size != HAND_TARGET_DIM:
            raise ValueError(f"v2 requires fourteen hand joints, got {hand_indices.size}")
        target[hand_indices] = current[WRIST_DIM:]
        target = project_g1_hand_targets_to_physical_close_branch(
            robot.extra_control_dof_names,
            target,
            robot.extra_control_open_q,
            robot.extra_control_closed_q,
        )
        if hasattr(robot, "_clip_extra_control_targets"):
            target = robot._clip_extra_control_targets(target)
        robot.extra_control_target_q = target.copy()
        self._last_applied_wrist_target = target[:WRIST_DIM].copy()
        self._last_applied_wrist_step = current_step
        # Do not inherit the reset-time ``open`` effort profile.  Diffusion
        # joint targets use the normal per-joint actuator limits.
        robot.extra_control_mode = "target"
        robot._groot_spatial_last_wrist_target = target[:WRIST_DIM].astype(np.float32)
        robot._groot_spatial_v2_raw_wrist_target = current[:WRIST_DIM].astype(np.float32)
        entry = np.asarray(
            getattr(robot, "wrist_reference_pid_extra_entry_indices", []), dtype=np.int32
        )
        joint = np.asarray(
            getattr(robot, "wrist_reference_pid_extra_joint_indices", []), dtype=np.int32
        )
        if entry.size and entry.size == joint.size:
            robot.wrist_reference_pid_ref_q[entry] = target[joint]
            robot.wrist_reference_pid_ref_dq[entry] = (
                following_wrist[joint] - target[:WRIST_DIM][joint]
            ) / CONTRACT.reference_dt_s
            robot.wrist_reference_pid_has_reference = True

    def _apply_window(self, robot: Any, step: int) -> None:
        steps = int(step) + np.arange(TRACKER_WINDOW_HORIZON, dtype=np.int64)
        window = self.buffer.sample(steps)
        body = np.asarray(robot.rigid_body_pos_extend, dtype=np.float32).reshape(-1, 3)
        key_pos = body[np.asarray(robot.key_points_index, dtype=np.int32)]
        lowlevel = self.sampler.build_lowlevel_obs(
            live_root_xyz=_flat(robot.pos),
            live_root_yaw=_yaw_from_quat_xyzw(robot.quat),
            live_key_pos_world=key_pos,
            window=window,
        )
        robot._obs_future_dif_local_key_pos = torch.from_numpy(
            lowlevel["future_dif_local_key_pos"].copy()
        )
        robot._obs_future_local_key_pos = torch.from_numpy(lowlevel["future_local_key_pos"].copy())
        robot._obs_future_local_key_rot = torch.from_numpy(lowlevel["future_local_key_rot"].copy())
        self._apply_extra_control(robot, window)
        robot._groot_spatial_v2_window_steps = steps.copy()
        robot._groot_spatial_v2_padding_rows = int(window.padded.sum())
        robot._groot_spatial_global_key_pos = window.world_key_pos.copy()
        robot._groot_spatial_global_key_rot = window.world_key_rot_xyzw.copy()
        robot._force_stand_reference = False
        robot._groot_spatial_vla_control_active = True

    def step(self, robot: Any) -> None:
        if self.closed:
            raise RuntimeError("v2 controller is closed")
        try:
            self._check_robot_contract(robot)
            step = int(getattr(robot, "timer", 0))
            boundary = step % VLA_QUERY_INTERVAL_STEPS == 0
            request = self.pending_request
            if (
                self.config.wait_for_boundary_response
                and self.pending is not None
                and request is not None
                and (
                    request.warmup
                    or (boundary and step - int(request.query_step) >= VLA_QUERY_INTERVAL_STEPS)
                )
            ):
                wait([self.pending], timeout=max(0.001, self.config.timeout_ms / 1000.0))
            self._collect(robot, step)
            if (
                not self._warmup_started
                and not self._warmup_complete
                and self.pending is None
                and not getattr(robot, "_stop_requested", False)
            ):
                self._submit(robot, step, warmup=True)
                if self.config.wait_for_boundary_response and self.pending is not None:
                    wait([self.pending], timeout=max(0.001, self.config.timeout_ms / 1000.0))
                    self._collect(robot, step)
            if not self._stand_ready(robot):
                return
            if boundary:
                self._activate_ready(robot, step)
            if self.buffer._rows:
                self._apply_window(robot, step)
            else:
                robot._force_stand_reference = True
                robot._groot_spatial_vla_control_active = False
            if (
                boundary
                and step != self.last_submitted_step
                and self.pending is None
                and self.ready_chunk is None
                and not getattr(robot, "_stop_requested", False)
            ):
                self._submit(robot, step)
        except Exception as exc:
            self._fail_closed(robot, f"{type(exc).__name__}: {exc}")


def make_controller_from_env() -> G1SpatialVLARecedingV2Controller | None:
    if os.environ.get("G1_WORKHORSE_ENABLED") == "1":
        from workhorse_controller import make_controller_from_env as workhorse_factory

        return workhorse_factory()
    config = RecedingV2ControllerConfig.from_env()
    if not config.enabled:
        return None
    return G1SpatialVLARecedingV2Controller(config)
