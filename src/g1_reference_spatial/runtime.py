"""Calibrated camera/time adapters between Workhorse flow and existing G1 WBC.

The pose at capture time is immutable. A result arriving late never starts a
new time origin; elapsed samples are skipped. The previous world chunk is
reprojected to the NEW camera before RTC, never re-used as camera-local numbers.
"""

import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from g1_reference_spatial.history_geometry import CONTRACT, pack_poses, unpack_poses


def load_camera_calibration(path, *, eye="left"):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if data.get("optical_axes") != {"x": "right", "y": "down", "z": "forward"}:
        raise ValueError("Require the explicit calibrated optical convention")
    if data.get("extrinsics_parent") != "torso_link; not pelvis or world":
        raise ValueError("Unknown measured camera mount/FK contract")
    if eye == "left" and set(data["eyes"]) == {"mono"}:
        eye = "mono"
    transform = np.asarray(data["eyes"][eye]["torso_T_optical"], np.float64)
    if transform.shape != (4, 4) or not np.allclose(transform[3], [0, 0, 0, 1]):
        raise ValueError("Invalid camera extrinsic")
    if not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6):
        raise ValueError("Camera extrinsic rotation is not orthonormal")
    return transform, hashlib.sha256(raw).hexdigest()


def measured_camera_pose(world_T_torso, torso_T_optical):
    """world_T_torso MUST come from actual state/FK, including measured waist."""
    mount = np.asarray(world_T_torso, np.float64)
    optical = np.asarray(torso_T_optical, np.float64)
    if mount.shape[-2:] != (4, 4) or optical.shape != (4, 4):
        raise ValueError("Expected actual FK mount transform and calibrated extrinsic")
    world_T_camera = mount @ optical
    if not np.isfinite(world_T_camera).all():
        raise ValueError("Invalid measured camera pose")
    rotation = world_T_camera[..., :3, :3]
    quat = (
        Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_quat().reshape(*rotation.shape[:-2], 4)
    )
    return world_T_camera[..., :3, 3], quat


def measured_torso_fk(root_positions, root_quaternions, dof_positions, dof_names, model_xml):
    """Exact calibrated pelvis->three-waist->torso chain, without mesh assets.

    Use when archived actual_replay.mjb was removed but measured root/waist
    recordings remain. The original model XML is explicit and hashed by the
    exporter; joint order is resolved by name, never by an assumed channel.
    This evaluates only FK and cannot simulate or synthesize observations.
    """
    root_positions = np.asarray(root_positions)
    root_quaternions = np.asarray(root_quaternions)
    dof_positions = np.asarray(dof_positions)
    if dof_positions.shape != (len(root_positions), len(dof_names)):
        raise ValueError("Measured DOF channels and named order disagree")
    document = ET.parse(model_xml).getroot()
    compiler = document.find("compiler")
    if compiler is None or compiler.get("angle") != "radian":
        raise ValueError("Expected the calibrated radian G1 kinematic model")
    body = document.find(".//body[@name='pelvis']")
    transform = np.broadcast_to(np.eye(4), (len(root_positions), 4, 4)).copy()
    transform[:, :3, :3] = Rotation.from_quat(root_quaternions).as_matrix()
    transform[:, :3, 3] = root_positions
    for body_name, joint_name in (
        ("waist_yaw_link", "waist_yaw_joint"),
        ("waist_roll_link", "waist_roll_joint"),
        ("torso_link", "waist_pitch_joint"),
    ):
        if body is None:
            raise ValueError("Calibrated pelvis/waist chain is missing")
        body = body.find(f"body[@name='{body_name}']")
        if body is None or any(k in body.attrib for k in ("euler", "axisangle", "xyaxes", "zaxis")):
            raise ValueError("Unsupported/changed calibrated waist chain")
        joint = body.find(f"joint[@name='{joint_name}']")
        if joint is None or joint.get("type", "hinge") != "hinge" or joint_name not in dof_names:
            raise ValueError("Missing measured calibrated waist joint")
        constant = np.eye(4)
        constant[:3, 3] = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
        quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
        constant[:3, :3] = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        axis = np.fromstring(joint.get("axis", "0 0 1"), sep=" ")
        axis /= np.linalg.norm(axis)
        pivot = np.fromstring(joint.get("pos", "0 0 0"), sep=" ")
        angles = dof_positions[:, dof_names.index(joint_name)] - float(joint.get("ref", "0"))
        rotation = Rotation.from_rotvec(angles[:, None] * axis).as_matrix()
        moving = np.broadcast_to(np.eye(4), transform.shape).copy()
        moving[:, :3, :3] = rotation
        moving[:, :3, 3] = pivot - np.einsum("nij,j->ni", rotation, pivot)
        transform = transform @ constant @ moving
    if not np.isfinite(transform).all():
        raise ValueError("Invalid measured camera mount FK")
    return transform


@dataclass
class WorldChunk:
    observation_time: float
    times: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray
    controls: np.ndarray

    @classmethod
    def from_action(cls, physical_action, *, observation_time, camera_position, camera_quaternion):
        if np.shape(physical_action) != (CONTRACT.horizon, CONTRACT.action_dim):
            raise ValueError(
                f"Expected one camera-frame action{CONTRACT.horizon}x{CONTRACT.action_dim}"
            )
        # Retain the native deployment's 5m fail-closed position bound in the
        # measured camera frame. Reject divergent references before the WBC;
        # never hide them by clipping/offsetting six-point markers or commands.
        if np.max(np.abs(np.asarray(physical_action)[..., :18])) > 5.0:
            raise ValueError("Workhorse key position exceeds the native 5m fail-closed bound")
        p, q, u = unpack_poses(physical_action, camera_position, camera_quaternion)
        # Reject a near-singular rotation6d decode instead of feeding a
        # >4500deg/s orientation reversal into the unchanged physical tracker.
        dot = np.abs(np.sum(q[1:] * q[:-1], axis=-1))
        if np.any(2 * np.arccos(np.clip(dot, 0, 1)) > np.pi / 2):
            raise ValueError("Workhorse angular step exceeds90deg in20ms; reference rejected")
        if np.any(np.linalg.norm(np.diff(p, axis=0), axis=-1) > 1.0):
            raise ValueError("Workhorse linear step exceeds1m in20ms; reference rejected")
        times = observation_time + np.arange(CONTRACT.horizon) * CONTRACT.action_period
        return cls(observation_time, times, p, q, u)

    def sample(self, times):
        times = np.asarray(times, np.float64)
        valid = (times >= self.times[0] - 1e-7) & (times <= self.times[-1] + 1e-7)
        query = np.clip(times, self.times[0], self.times[-1])
        p = np.stack(
            [
                np.interp(query, self.times, v)
                for v in self.positions.reshape(len(self.times), -1).T
            ],
            -1,
        ).reshape(-1, 6, 3)
        u = np.stack([np.interp(query, self.times, v) for v in self.controls.T], -1)
        q = np.stack(
            [
                Slerp(self.times, Rotation.from_quat(self.quaternions[:, k]))(query).as_quat()
                for k in range(6)
            ],
            axis=1,
        )
        return p, q, u, valid

    def executable_window(self, now, *, samples=10, period=0.02):
        """Retain the current tracker's native ten 50Hz command samples.

        The paper's six 25Hz lookahead samples are NOT silently fed into a
        tracker trained for a different ABI. Caller may explicitly request6/.04
        only after adapting and validating that low-level policy.
        """
        times = float(now) + np.arange(samples) * period
        p, q, u, valid = self.sample(times)
        if not valid.all():
            raise ValueError(
                "Reference window expired: retain valid old plan or invoke caller's existing fallback"
            )
        return times, p, q, u


def rtc_prior(previous, *, t0, camera_position, camera_quaternion, committed_until):
    """Align the accepted world plan and taper the full overlap with a C2 mask.

    Weight1 covers already committed times strictly BEFORE activation. The
    quintic transition covers ALL remaining valid overlap; nonexistent
    previous tail has weight0. The commitment clock belongs to the caller's
    physical controller, never the inference server's wall clock.
    """
    if previous is None:
        return None
    if committed_until < t0:
        raise ValueError("Invalid RTC commitment clock")
    times = t0 + np.arange(CONTRACT.horizon) * CONTRACT.action_period
    p, q, u, valid = previous.sample(times)
    prior = pack_poses(p, q, u, camera_position, camera_quaternion)
    end = int(valid.sum())
    if not np.array_equal(valid, np.arange(CONTRACT.horizon) < end):
        raise ValueError("RTC overlap must be a contiguous prefix, not future/holey commands")
    start = min(int(np.count_nonzero(times < committed_until - 1e-7)), end)
    phase = np.clip((np.arange(CONTRACT.horizon) - start) / max(end - start, 1), 0, 1)
    weights = 1 - phase**3 * (10 - 15 * phase + 6 * phase**2)
    weights[np.arange(CONTRACT.horizon) < start] = 1.0
    weights[~valid] = 0.0
    return prior, weights.astype(np.float32)


def world_to_legacy_action62(positions, quaternions, controls, anchor_position, anchor_yaw):
    """World poses -> original groundXY/yaw/worldZ tracker transport.

    Camera-relative coordinates never enter the original tracker unchanged.
    This adapter only changes coordinates, not the physical requested motion.
    """
    p = np.array(positions, copy=True, dtype=np.float64)
    p[..., :2] -= np.asarray(anchor_position)[:2]
    inv = Rotation.from_euler("z", -anchor_yaw)
    p = inv.apply(p.reshape(-1, 3)).reshape(p.shape)
    q = (inv * Rotation.from_quat(np.asarray(quaternions).reshape(-1, 4))).as_quat()
    return np.concatenate((p.reshape(-1, 18), q.reshape(-1, 24), controls), -1).astype(np.float32)


class CameraHistory:
    """Bounded measured-stream history shared by training and online adapters."""

    def __init__(self, seconds=2.0):
        self.seconds = seconds
        self.rows = []

    def append(
        self, timestamp, positions, quaternions, controls, camera_position, camera_quaternion
    ):
        if self.rows and timestamp <= self.rows[-1][0]:
            raise ValueError("Out-of-order measured state timestamp")
        values = [
            np.asarray(v).copy()
            for v in (positions, quaternions, controls, camera_position, camera_quaternion)
        ]
        self.rows.append((float(timestamp), *values))
        while len(self.rows) > 2 and self.rows[1][0] < timestamp - self.seconds:
            self.rows.pop(0)

    def observation(self, t0):
        from g1_reference_spatial.history_geometry import interpolate_stream, pack_history

        columns = list(zip(*self.rows))
        if len(columns) != 6:
            raise ValueError("Measured camera history is empty")
        times, p, q, u, cp, cq = (np.asarray(v) for v in columns)
        if len(times) == 1:
            # A live episode starts with one actual observation. Repeat its
            # values for padding, but never fabricate earlier measurements.
            if abs(float(t0) - float(times[0])) > 1e-7:
                raise ValueError("A single measured state cannot cover another capture time")
            wanted = t0 + np.arange(1 - CONTRACT.state_frames, 1) * CONTRACT.state_period
            repeated = [np.repeat(v, CONTRACT.state_frames, axis=0) for v in (p, q, u, cp, cq)]
            hp, hq, hu, hcp, hcq = repeated
            return dict(
                state=pack_history(hp, hq, hu, cp[0], cq[0], hcp, hcq),
                state_valid=wanted >= times[0] - 1e-7,
                anchor_position=cp[0].copy(),
                anchor_quaternion=cq[0].copy(),
                observation_time=float(t0),
            )
        if np.max(np.diff(times)) > CONTRACT.state_period + 1e-6:
            raise ValueError("Measured-state history has a gap")
        wanted = t0 + np.arange(1 - CONTRACT.state_frames, 1) * CONTRACT.state_period
        p, q, u, valid = interpolate_stream(times, p, q, u, wanted, history=True)
        cameras_p, cameras_q, _, camera_valid = interpolate_stream(
            times,
            np.repeat(cp[:, None], 6, 1),
            np.repeat(cq[:, None], 6, 1),
            np.zeros((len(times), 20)),
            wanted,
            history=True,
        )
        cp, cq = cameras_p[:, 0], cameras_q[:, 0]
        return dict(
            state=pack_history(p, q, u, cp[-1], cq[-1], cp, cq),
            state_valid=valid & camera_valid,
            anchor_position=cp[-1],
            anchor_quaternion=cq[-1],
            observation_time=float(t0),
        )
