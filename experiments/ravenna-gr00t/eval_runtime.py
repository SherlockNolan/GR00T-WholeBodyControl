"""Run the ScaleGen physical tracker with Ravenna's monocular SpatialVLA policy."""

import json
import os
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from scalegen.deploy_gripper.groot_spatial_vla_receding_v2_control import (
    G1SpatialVLARecedingV2Controller,
    RecedingV2ControllerConfig,
    RecedingWindowSampler10,
    WorldTimeTrajectoryBuffer,
    _measured_extra_control,
    default_v2_policy_client_factory,
)

from isaac_client import IsaacCameraClient

DT = 0.02
QUERY_STEPS = 15
IMAGE_STEPS = 5
OPTICAL_BASIS = np.diag([1.0, -1.0, -1.0])


def as_numpy(value):
    return np.asarray(value.detach().cpu() if hasattr(value, "detach") else value)


def measured_keypoints(robot):
    positions = robot.data.xpos
    rotations = robot.data.xquat[:, [1, 2, 3, 0]]
    tracked = getattr(robot, "body_indices", None)
    tracked = np.arange(1, len(positions)) if tracked is None else as_numpy(tracked).astype(int)
    parents = as_numpy(robot.extend_body_parent_ids).astype(int)
    parent_rotations = Rotation.from_quat(rotations[parents])
    marker_positions = positions[parents] + parent_rotations.apply(
        as_numpy(robot.extend_pos).reshape(-1, 3)
    )
    marker_rotations = Rotation.from_quat(as_numpy(robot.extend_rot_xyzw).reshape(-1, 4))
    correction = getattr(robot, "extend_curr_rot_correction_xyzw", None)
    if correction is not None:
        marker_rotations *= Rotation.from_quat(as_numpy(correction).reshape(-1, 4))
    indices = np.asarray(robot.key_points_index, dtype=int)
    return (
        np.concatenate([positions[tracked], marker_positions])[indices],
        np.concatenate([rotations[tracked], (parent_rotations * marker_rotations).as_quat()])[
            indices
        ],
    )


class MonocularCamera:
    def __init__(self, model, data, manifest):
        profile = json.loads(Path(manifest["camera_calibration"]).read_text())["eyes"]["mono"]
        self.id = model.camera(profile["camera_name"]).id
        if model.body(model.cam_bodyid[self.id]).name != "torso_link":
            raise ValueError("The Ravenna camera must be attached to torso_link")
        mount = np.eye(4)
        mount[:3, :3] = (
            Rotation.from_quat(model.cam_quat[self.id][[1, 2, 3, 0]]).as_matrix()
            @ OPTICAL_BASIS
        )
        mount[:3, 3] = model.cam_pos[self.id]
        width, height = profile["source_resolution_wh"]
        focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[self.id]) / 2))
        intrinsics = profile["source_intrinsics"]
        if not np.allclose(mount, profile["torso_T_optical"], atol=1e-6) or not np.allclose(
            [focal, focal, (width - 1) / 2, (height - 1) / 2],
            [intrinsics[key] for key in ("fx", "fy", "cx", "cy")],
            atol=1e-6,
        ):
            raise ValueError("Ravenna scene camera differs from the checkpoint calibration")
        crop = profile["outer_crop320"]
        x, y, crop_width, crop_height = crop["crop_xywh"]
        self.crop = (x, y, x + crop_width, y + crop_height)
        self.size = tuple(crop["resolution_wh"])
        self.renderer = IsaacCameraClient(
            model, data, self.id, (width, height), manifest["isaac_renderer"]
        )

    def pose(self, data):
        matrix = data.cam_xmat[self.id].reshape(3, 3) @ OPTICAL_BASIS
        return data.cam_xpos[self.id].copy(), Rotation.from_matrix(matrix).as_quat()

    def render(self, data):
        rgb = Image.fromarray(self.renderer.render(data))
        return np.asarray(rgb.crop(self.crop).resize(self.size, Image.Resampling.LANCZOS))


class RavennaController(G1SpatialVLARecedingV2Controller):
    def __init__(self):
        self.config = RecedingV2ControllerConfig.from_env()
        self.runtime_manifest = json.loads(Path(self.config.runtime_manifest).read_text())
        self.client = default_v2_policy_client_factory(self.config)
        self.sampler = RecedingWindowSampler10()
        self.buffer = WorldTimeTrajectoryBuffer(blend_steps=0)
        self.camera = None
        self.reset()

    def reset(self):
        self.buffer.clear()
        self.states = deque(maxlen=51)
        self.images = deque(maxlen=7)
        self.committed = None
        self.last_step = -1
        self._contract_checked = False
        self._last_applied_wrist_target = None
        self._last_applied_wrist_step = -1
        self.closed = False
        self.queries = 0

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.client.close()
        if self.camera is not None:
            self.camera.renderer.close()

    def _query(self, robot, step):
        t0 = step * DT
        columns = [np.asarray(column) for column in zip(*self.states)]
        times, positions, rotations, controls, camera_positions, camera_rotations = columns
        image_steps = np.array([time for time, _ in self.images])
        wanted = np.maximum(step + np.array([-30, -15, 0]), image_steps[0])
        indices = np.searchsorted(image_steps, wanted, side="right") - 1
        observation = dict(
            t0=t0,
            times=times,
            positions=positions,
            quaternions=rotations,
            controls=controls,
            camera_positions=camera_positions,
            camera_quaternions=camera_rotations,
            images=np.stack([self.images[index][1] for index in indices])[:, None],
            image_times=image_steps[indices, None] * DT,
            language=self.config.task,
            committed_chunk=self.committed,
        )
        if self.runtime_manifest.get("evaluation_session") is not None:
            observation["evaluation_session"] = self.runtime_manifest["evaluation_session"]
        response, info = self.client.get_action(observation)
        horizon = len(response["times"])
        if horizon != 45 or not np.allclose(response["times"], t0 + np.arange(horizon) * DT):
            raise ValueError("SpatialVLA response violates the 45-sample world-reference timeline")
        self.buffer.stitch(SimpleNamespace(
            request_id=self.queries,
            query_step=step,
            control_steps=step + np.arange(horizon),
            world_key_pos=response["positions"],
            world_key_rot_xyzw=response["quaternions"],
            extra_control=response["controls"],
            valid_mask=np.ones(horizon, dtype=bool),
        ), activation_step=step)
        self.committed = response
        self.queries += 1
        robot._groot_spatial_vla_submit_count = self.queries
        robot._groot_spatial_vla_receive_count = self.queries
        print(f"RAVENNA_QUERY step={step} inference_s={info['wall_s']:.4f}", flush=True)

    def step(self, robot):
        if self.closed or getattr(robot, "_ref_pid", -1) < 0 or robot.timer == self.last_step:
            return
        try:
            self._check_robot_contract(robot)
            step = int(robot.timer)
            if step != self.last_step + 1:
                raise ValueError(f"Discontinuous control ticks: {self.last_step} to {step}")
            mujoco.mj_kinematics(robot.model, robot.data)
            mujoco.mj_camlight(robot.model, robot.data)
            if self.camera is None:
                self.camera = MonocularCamera(robot.model, robot.data, self.runtime_manifest)
            positions, rotations = measured_keypoints(robot)
            camera_position, camera_rotation = self.camera.pose(robot.data)
            self.states.append((
                step * DT, positions, rotations, _measured_extra_control(robot).copy(),
                camera_position, camera_rotation,
            ))
            if step % IMAGE_STEPS == 0:
                self.images.append((step, self.camera.render(robot.data)))
            if step % QUERY_STEPS == 0:
                # Freeze simulation time at each decision so a faster GPU does
                # not change the episode's effective inference delay.
                self._query(robot, step)
            self._apply_window(robot, step)
            self.last_step = step
        except Exception as exc:
            self._fail_closed(robot, f"Ravenna {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    from scalegen import urci_gripper
    from scalegen.deploy_gripper.urcirobot_components import observations

    observations.make_receding_v2_controller_from_env = RavennaController
    urci_gripper.main()
