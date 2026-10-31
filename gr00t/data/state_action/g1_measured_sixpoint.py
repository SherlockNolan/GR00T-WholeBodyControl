"""Actual six-point poses in the SAME ground-XY/yaw anchor as Spatial action.

Pure NumPy/SciPy helper shared byte-for-byte with the simulator adapter.
Heading-local rotations are measured robot rotations, never reference targets.
"""

import numpy as np
from scipy.spatial.transform import Rotation


KEY_INDICES = (0, 24, 25, 26, 6, 12)
STATE_PROFILE = "hands_pelvis_measured_sixpoint_ground69_v1"
STATE85_PROFILE = "hands_measured_sixpoint_body_joint_ground85_v1"
STATE85_GROUPS = dict(
    wrist_pos=6, hand_joint_pos=14, measured_key_pos=18, measured_key_rot=24, body_joint_pos=23
)
BODY_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)


def measured_sixpoint_in_anchor(
    world_positions, heading_rotations, root_quat, query_roots, query_yaws
):
    points = np.asarray(world_positions, np.float64)
    local = np.asarray(heading_rotations, np.float64)
    root = np.asarray(root_quat, np.float64)
    anchor = np.asarray(query_roots, np.float64)
    yaw = np.asarray(query_yaws, np.float64)
    lead = points.shape[:-2]
    if (
        points.shape != (*lead, 6, 3)
        or local.shape != (*lead, 6, 4)
        or root.shape != (*lead, 4)
        or anchor.shape != (*lead, 3)
        or yaw.shape != lead
    ):
        raise ValueError("Measured six-point/anchor shape mismatch")
    if not all(np.isfinite(a).all() for a in (points, local, root, anchor, yaw)):
        raise ValueError("Non-finite measured six-point pose")
    if (np.linalg.norm(local, axis=-1) < 1e-6).any() or (
        np.linalg.norm(root, axis=-1) < 1e-6
    ).any():
        raise ValueError("Degenerate actual quaternion")
    root = root / np.linalg.norm(root, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(root, -1, 0)
    measured_yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    dx, dy = points[..., 0] - anchor[..., None, 0], points[..., 1] - anchor[..., None, 1]
    c, s = np.cos(yaw)[..., None], np.sin(yaw)[..., None]
    positions = np.stack((c * dx + s * dy, -s * dx + c * dy, points[..., 2]), axis=-1)
    delta = np.zeros((*lead, 6, 3))
    delta[..., 2] = (measured_yaw - yaw)[..., None]
    rotations = (
        Rotation.from_rotvec(delta.reshape(-1, 3)) * Rotation.from_quat(local.reshape(-1, 4))
    ).as_quat(canonical=True)
    rotations = rotations.reshape(*lead, 24)
    return positions.reshape(*lead, 18).astype(np.float32), rotations.astype(np.float32)


def reanchor_sixpoint(position, rotation, old_roots, old_yaws, new_root, new_yaw):
    """Historical measured poses reexpressed in one live query ground anchor."""
    p = np.asarray(position, np.float64).reshape(-1, 6, 3)
    q = np.asarray(rotation, np.float64).reshape(-1, 6, 4)
    roots = np.asarray(old_roots, np.float64).reshape(-1, 3)
    yaws = np.asarray(old_yaws, np.float64).reshape(-1)
    root = np.broadcast_to(np.asarray(new_root, np.float64), roots.shape)
    new_yaw = np.broadcast_to(np.asarray(new_yaw, np.float64), yaws.shape)
    c, s = np.cos(yaws)[:, None], np.sin(yaws)[:, None]
    world = p.copy()
    world[..., 0] = roots[:, None, 0] + c * p[..., 0] - s * p[..., 1]
    world[..., 1] = roots[:, None, 1] + s * p[..., 0] + c * p[..., 1]
    heading = np.zeros((len(yaws), 4))
    heading[:, 2] = np.sin(yaws / 2)
    heading[:, 3] = np.cos(yaws / 2)
    return measured_sixpoint_in_anchor(world, q, heading, root, new_yaw)
