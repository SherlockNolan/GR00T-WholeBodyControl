"""Camera Spatial85/62 adapter to the proven physical10x50Hz sampler.

Reuses the successful2026-11-04 Workhorse controller's capture, transport,
commit/buffer and native low-level path; changes only planner ABI and actual
body23 observation transport. No simulation integration/planner is rewritten.
"""

import hashlib
import json
import os
import sys
import time
import types
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from humanoidverse.deploy_gripper.groot_spatial_vla_receding_v2_control import (
    G1SpatialVLARecedingV2Controller,
    RecedingV2ControllerConfig,
    RecedingWindowSampler10,
    WorldTimeTrajectoryBuffer,
    _measured_extra_control,
    default_v2_policy_client_factory,
)
from scipy.spatial.transform import Rotation

# Reuse the established minimal namespace for pure geometry in the clot process;
# the VLM remains exclusively in its separate, native groot environment.
_groot = Path(os.environ["GROOT_SPATIAL_REPO"]) / "gr00t"
for _name, _path in [
    ("gr00t", _groot),
    ("gr00t.policy", _groot / "policy"),
    ("gr00t.data", _groot / "data"),
    ("gr00t.data.state_action", _groot / "data/state_action"),
]:
    if _name not in sys.modules:
        _module = types.ModuleType(_name)
        _module.__path__ = [str(_path)]
        sys.modules[_name] = _module
from g1_camera_spatial.geometry import CONTRACT  # noqa: E402
from g1_camera_spatial.runtime import (  # noqa: E402
    WorldChunk,
    load_camera_calibration,
    measured_camera_pose,
)


@dataclass
class TrackerChunk:
    request_id: int
    query_step: int
    world_key_pos: np.ndarray
    world_key_rot_xyzw: np.ndarray
    extra_control: np.ndarray
    valid_mask: np.ndarray

    @property
    def control_steps(self):
        return self.query_step + np.arange(45, dtype=np.int64)


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def measured_sixpoint_world(robot):
    """Actual MuJoCo FK plus the existing marker offsets/corrections.

    Read actual xquat directly: fast tracking modes can skip the old rotation
    observation refresh, so cached/reference rotations are not a safe source.
    """
    positions = np.asarray(robot.data.xpos)
    quaternions = np.asarray(robot.data.xquat)[:, [1, 2, 3, 0]]
    base = getattr(robot, "body_indices", None)
    base = np.arange(1, len(positions)) if base is None else as_numpy(base).astype(int)
    parents = as_numpy(robot.extend_body_parent_ids).astype(int)
    parent_rotation = Rotation.from_quat(quaternions[parents])
    ep = positions[parents] + parent_rotation.apply(as_numpy(robot.extend_pos).reshape(-1, 3))
    local = Rotation.from_quat(as_numpy(robot.extend_rot_xyzw).reshape(-1, 4))
    correction = getattr(robot, "extend_curr_rot_correction_xyzw", None)
    if correction is not None:
        local = local * Rotation.from_quat(as_numpy(correction).reshape(-1, 4))
    eq = (parent_rotation * local).as_quat()
    indices = np.asarray(robot.key_points_index, dtype=int)
    return np.concatenate([positions[base], ep])[indices].copy(), np.concatenate(
        [quaternions[base], eq]
    )[indices].copy()


class CameraSpatialController(G1SpatialVLARecedingV2Controller):
    def __init__(self, config):
        self.config = config
        self.runtime_manifest = json.loads(Path(config.runtime_manifest).read_text())
        m = self.runtime_manifest
        assert m["planner_contract"] == CONTRACT.version
        assert m["action_shape"] == [45, 62] and m["state_shape"] == [CONTRACT.state_frames, 85]
        assert (
            hashlib.sha256(Path(config.lowlevel_onnx).read_bytes()).hexdigest()
            == m["lowlevel_onnx_sha256"]
        )
        self.camera_mount, self.calibration_hash = load_camera_calibration(m["camera_calibration"])
        assert self.calibration_hash == m["calibration_sha256"]
        self.client = default_v2_policy_client_factory(config)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workhorse-query")
        # Learned previous consistency owns overlap. No RTC or second seam filter.
        self.buffer = WorldTimeTrajectoryBuffer(blend_steps=0)
        self.sampler = RecedingWindowSampler10()
        self.reset()

    def reset(self):
        if getattr(self, "pending", None) is not None:
            self.pending.cancel()
        self.pending = None
        self.request = None
        self.closed = False
        self._contract_checked = False
        self._last_applied_wrist_target = None
        self._last_applied_wrist_step = -1
        self.states = deque()
        self.images = deque()
        self.committed = None
        self.buffer.clear()
        self.next_request_id = 0
        self.last_submitted_step = -1
        self.last_observed_step = -1
        self.audit_count = 0
        self.prediction_records = []

    def close(self):
        if getattr(self, "prediction_records", None):
            path = (
                Path(os.environ["MUJOCO_REPLAY_OUTPUT_PATH"]).parent / "workhorse_predictions.jsonl"
            )
            path.write_text("".join(json.dumps(r) + "\n" for r in self.prediction_records))
        super().close()

    def _observe(self, robot, step):
        if step == self.last_observed_step:
            return
        assert step > self.last_observed_step
        p, q = measured_sixpoint_world(robot)
        u = _measured_extra_control(robot).copy()
        torso = robot.model.body("torso_link").id
        T = np.eye(4)
        T[:3, 3] = robot.data.xpos[torso]
        T[:3, :3] = robot.data.xmat[torso].reshape(3, 3)
        cp, cq = measured_camera_pose(T, self.camera_mount)
        from g1_camera_spatial.body import BODY_JOINT_NAMES

        if not hasattr(self, "_body_joint_addresses"):
            self._body_joint_addresses = np.asarray(
                [int(robot.model.joint(n).qposadr[0]) for n in BODY_JOINT_NAMES]
            )
        body = robot.data.qpos[self._body_joint_addresses].copy()
        self.states.append((step * 0.02, p, q, u, cp, cq, body))
        while len(self.states) > 2 and self.states[1][0] < step * 0.02 - 1.4:
            self.states.popleft()
        if step % 5 == 0:
            frames = robot.get_groot_spatial_latest_images()
            pixels = np.stack([frames["ego_left"], frames["ego_right"]])
            assert pixels.shape == (2, 320, 320, 3) and pixels.dtype == np.uint8
            self.images.append((step * 0.02, pixels.copy()))
            while len(self.images) > 2 and self.images[1][0] < step * 0.02 - 1.2:
                self.images.popleft()
        self.last_observed_step = step

    def _submit_query(self, robot, step):
        t0 = step * 0.02
        columns = list(zip(*self.states))
        times, p, q, u, cp, cq, body = [np.asarray(v) for v in columns]
        captured = np.asarray([t for t, _ in self.images])
        wanted = t0 + np.arange(1 - CONTRACT.image_frames, 1) * CONTRACT.image_period
        wanted = np.maximum(wanted, self.states[0][0])
        indices = np.searchsorted(captured, wanted + 1e-7, side="right") - 1
        assert (indices >= 0).all()
        image_times = np.repeat(captured[indices, None], 2, axis=1)
        pixels = np.stack([self.images[int(i)][1] for i in indices])
        old = (
            None
            if self.committed is None
            else {
                k: getattr(self.committed, k)
                for k in ["observation_time", "times", "positions", "quaternions", "controls"]
            }
        )
        observation = dict(
            t0=t0,
            times=times,
            positions=p,
            quaternions=q,
            controls=u,
            camera_positions=cp,
            camera_quaternions=cq,
            body_joints=body,
            images=pixels,
            image_times=image_times,
            language=self.config.task,
            committed_until=t0 + 0.3,
            committed_chunk=old,
        )
        root = Path(os.environ["MUJOCO_REPLAY_OUTPUT_PATH"]).parent
        if self.audit_count < 3:
            folder = root / "workhorse_inputs"
            folder.mkdir(exist_ok=True)
            # Capture actual observations before normalization, not reference targets.
            np.savez_compressed(
                folder / f"query_{step:06d}.npz",
                **{k: v for k, v in observation.items() if k != "committed_chunk"},
            )
            self.audit_count += 1
        self.request = dict(id=self.next_request_id, step=step, wall=time.monotonic())
        self.pending = self.executor.submit(self.client.get_action, observation)
        self.last_submitted_step = step
        self.next_request_id += 1
        robot._groot_spatial_vla_submit_count = self.next_request_id

    def _collect_query(self, robot, step):
        if self.pending is None or not self.pending.done():
            return
        response, info = self.pending.result()
        chunk = WorldChunk(**response)
        r = self.request
        assert abs(chunk.observation_time - r["step"] * 0.02) < 1e-6
        assert (
            chunk.positions.shape == (45, 6, 3)
            and chunk.quaternions.shape == (45, 6, 4)
            and chunk.controls.shape == (45, 20)
        )
        assert np.isfinite(chunk.positions).all() and np.isfinite(chunk.controls).all()
        assert np.allclose(np.linalg.norm(chunk.quaternions, axis=-1), 1, atol=1e-4)
        assert step % 15 == 0 and 15 <= step - r["step"] <= 35
        chunk.executable_window(step * 0.02)
        transport = TrackerChunk(
            r["id"],
            r["step"],
            chunk.positions,
            chunk.quaternions,
            chunk.controls,
            np.ones(45, bool),
        )
        self.buffer.stitch(transport, activation_step=step)
        self.committed = chunk
        latency = time.monotonic() - r["wall"]
        robot._groot_spatial_vla_receive_count = (
            int(getattr(robot, "_groot_spatial_vla_receive_count", 0)) + 1
        )
        robot._groot_spatial_v2_latency_steps = step - r["step"]
        robot._groot_spatial_v2_wall_latency_s = latency
        robot._groot_spatial_v2_activation_step = step
        robot._groot_spatial_v2_active_chunk_wrist_span_deg = np.degrees(
            np.ptp(chunk.controls[:, :6], axis=0)
        ).astype(np.float32)
        robot._groot_spatial_v2_active_chunk_wrist_max_velocity_rad_s = float(
            np.max(np.abs(np.diff(chunk.controls[:, :6], axis=0))) / 0.02
        )
        self.prediction_records.append(
            dict(
                request_id=r["id"],
                query_step=r["step"],
                activation_step=step,
                wall_s=latency,
                positions=chunk.positions.tolist(),
                quaternions=chunk.quaternions.tolist(),
                controls=chunk.controls.tolist(),
            )
        )
        print(
            f"[workhorse] activated request={r['id']} query={r['step']} step={step} wall_s={latency:.4f}",
            flush=True,
        )
        self.pending = None
        self.request = None

    def step(self, robot):
        if self.closed or getattr(robot, "_stop_requested", False):
            return
        # Reset.UpdateObs runs before routing activates a policy. It must
        # not consume a prediction or RNG draw before the real control tick0.
        if getattr(robot, "_ref_pid", 0) < 0:
            return
        try:
            self._check_robot_contract(robot)
            step = int(robot.timer)
            if step == self.last_observed_step:
                return  # Duplicate observations are not new control ticks.
            self._observe(robot, step)
            if step % 15 == 0:
                if self.pending is not None:
                    if self.config.wait_for_boundary_response:
                        # Offline accelerated simulation may wait at a boundary.
                        # Real control keeps consuming the old world trajectory.
                        wait([self.pending], timeout=max(0.001, self.config.timeout_ms / 1000))
                        if not self.pending.done():
                            raise TimeoutError("Camera-Spatial request timeout")
                    if self.pending.done():
                        self._collect_query(robot, step)
                if self.buffer._rows:
                    window = self.buffer.sample(step + np.arange(10))
                    assert not window.padded.any(), "Expired Workhorse reference cannot be padded"
                if self.pending is None and step != self.last_submitted_step:
                    self._submit_query(robot, step)
            if self.buffer._rows:
                self._apply_window(robot, step)
            else:
                robot._force_stand_reference = True
                robot._groot_spatial_vla_control_active = False
        except Exception as exc:
            self._fail_closed(robot, f"Workhorse {type(exc).__name__}: {exc}")


def make_controller_from_env():
    config = RecedingV2ControllerConfig.from_env()
    return CameraSpatialController(config) if config.enabled else None
