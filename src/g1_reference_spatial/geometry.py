"""Measured camera-heading Spatial ABI: state10x62, action45x62, previous30.

History drift is applied in WORLD space before final camera-heading packing.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from g1_reference_spatial.history_geometry import interpolate_stream


@dataclass(frozen=True)
class CameraSpatialContract:
    version: str = "g1-cameraheading62-groundxy-h10-dt02-i3-h45-rtc15-ar20-v2"
    state_frames: int = 10
    state_period: float = 0.02
    image_frames: int = 3
    image_period: float = 0.3
    horizon: int = 45
    action_period: float = 0.02
    replan_period: float = 0.3
    inference_steps: int = 4
    state_dim: int = 62
    action_dim: int = 62
    previous_steps: int = 30
    query_shift: int = 15

    def to_dict(self):
        return asdict(self)


CONTRACT = CameraSpatialContract()


def pack_camera_action(p, q, controls, anchor_p, anchor_q):
    p, q = np.asarray(p), np.asarray(q)
    anchor_p, anchor_q = np.asarray(anchor_p), np.asarray(anchor_q)
    r = Rotation.from_quat(anchor_q)
    local_p = r.inv().apply((p - anchor_p).reshape(-1, 3)).reshape(p.shape)
    local_q = (r.inv() * Rotation.from_quat(q.reshape(-1, 4))).as_quat().reshape(q.shape)
    return np.concatenate(
        (local_p.reshape(*p.shape[:-2], 18), local_q.reshape(*p.shape[:-2], 24), controls), -1
    ).astype(np.float32)


def unpack_camera_action(action, anchor_p, anchor_q):
    a = np.asarray(action)
    anchor_p, anchor_q = np.asarray(anchor_p), np.asarray(anchor_q)
    if a.shape[-1] != 62 or not np.isfinite(a).all():
        raise ValueError("Require finite physical camera action62")
    q = a[..., 18:42].reshape(*a.shape[:-1], 6, 4)
    if (np.linalg.norm(q, axis=-1) < 1e-6).any():
        raise ValueError("Zero quaternion in camera reference")
    r = Rotation.from_quat(anchor_q)
    p = r.apply(a[..., :18].reshape(-1, 3)).reshape(*a.shape[:-1], 6, 3) + anchor_p
    q = (r * Rotation.from_quat(q.reshape(-1, 4))).as_quat().reshape(q.shape)
    return p, q, a[..., 42:]


def pack_camera_state(p, q, controls, anchor_p, anchor_q):
    a = pack_camera_action(p, q, controls, anchor_p, anchor_q)
    return np.concatenate((a[..., 42:], a[..., :42]), -1).astype(np.float32)


def camera_heading_anchor(position, quaternion):
    """Measured LEFT optical XY at ground Z=0 + optical-forward heading.

    Optical axes are Xright/Ydown/Zforward. Euler yaw of an optical rotation
    uses the wrong axis: heading comes from its +Z sightline projected to XY.
    The origin is [camera_x, camera_y, 0]; yaw only, no camera height/pitch/roll.
    """
    position = np.asarray(position, np.float64)
    forward = Rotation.from_quat(quaternion).as_matrix()[:, 2]
    if (
        position.shape != (3,)
        or not np.isfinite(position).all()
        or np.linalg.norm(forward[:2]) < 1e-6
    ):
        raise ValueError("Camera heading is undefined for a vertical/nonfinite optical view")
    yaw = np.arctan2(forward[1], forward[0])
    anchor = position.copy()
    anchor[2] = 0.0
    return anchor, Rotation.from_euler("z", yaw).as_quat()


def reanchor_sample(sample, anchor_position, anchor_quaternion):
    """Transport every encoded geometric field, preserving WORLD observations/GT."""
    old_p, old_q = sample["anchor_position"], sample["anchor_quaternion"]
    result = dict(sample)
    state = sample["state"]
    valid = np.asarray(sample["state_valid"], bool)
    as_action = np.concatenate((state[:, 20:], state[:, :20]), -1).copy()
    as_action[~valid, 18:42] = np.tile([0, 0, 0, 1], 6)
    p, q, u = unpack_camera_action(as_action, old_p, old_q)
    result["state"] = pack_camera_state(p, q, u, anchor_position, anchor_quaternion)
    result["state"][~valid] = 0
    for key in ["action", "previous_full"]:
        if key in sample:
            p, q, u = unpack_camera_action(sample[key], old_p, old_q)
            result[key] = pack_camera_action(p, q, u, anchor_position, anchor_quaternion)
    result["anchor_position"] = np.asarray(anchor_position).copy()
    result["anchor_quaternion"] = np.asarray(anchor_quaternion).copy()
    return result


def observe_history(episode, t0):
    times = np.asarray(episode["measured_times"])
    if np.max(np.diff(times)) > 0.032 + 1e-6:
        raise ValueError("Dense measured history has gaps")
    wanted = t0 + np.arange(1 - CONTRACT.state_frames, 1) * CONTRACT.state_period
    p, q, u, valid = interpolate_stream(
        *(episode["measured_" + k] for k in ("times", "positions", "quaternions", "controls")),
        wanted,
        history=True,
    )
    ct = np.asarray(episode["camera_times"])
    if np.max(np.diff(ct)) > 0.032 + 1e-6:
        raise ValueError("Dense measured calibrated-camera history has gaps")
    cp, cq, _, cv = interpolate_stream(
        ct,
        np.repeat(episode["camera_positions"][:, None], 6, 1),
        np.repeat(episode["camera_quaternions"][:, None], 6, 1),
        np.zeros((len(ct), 20)),
        wanted,
        history=True,
    )
    cp, cq = cp[:, 0], cq[:, 0]
    anchor_p, anchor_q = camera_heading_anchor(cp[-1], cq[-1])
    return dict(
        state=pack_camera_state(p, q, u, anchor_p, anchor_q),
        history_world_positions=p.copy(),
        history_world_quaternions=q.copy(),
        history_controls=u.copy(),
        state_valid=valid & cv,
        state_times=wanted,
        camera_positions=cp,
        camera_quaternions=cq,
        anchor_position=anchor_p,
        anchor_quaternion=anchor_q,
        observation_time=float(t0),
    )


def build_sample(episode, t0):
    sample = observe_history(episode, t0)
    streams = tuple(
        episode["command_" + k] for k in ("times", "positions", "quaternions", "controls")
    )
    if np.max(np.diff(streams[0])) > 0.032:
        raise ValueError("Genuine50Hz reference labels required")
    times = t0 + np.arange(CONTRACT.horizon) * CONTRACT.action_period
    p, q, u, _ = interpolate_stream(*streams, times)
    future = (p, q, u)
    sample["action_times"] = times
    old_times = times - CONTRACT.replan_period
    p, q, u, valid = interpolate_stream(*streams, old_times, history=True)
    sample["action"] = pack_camera_action(
        *future, sample["anchor_position"], sample["anchor_quaternion"]
    )
    sample["previous_full"] = pack_camera_action(
        p, q, u, sample["anchor_position"], sample["anchor_quaternion"]
    )
    # Before one full replan there was no previous query. Padding is not a plan.
    sample["previous_valid"] = valid[CONTRACT.query_shift :] & (
        old_times[0] >= streams[0][0] - 1e-7
    )
    return sample
