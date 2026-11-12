"""Same camera-Spatial adapter for simulation, real deployment and feedback.

planned cadence0.3s, public action45x62, previous30; native RTC15 inpainting; no post-hoc output blend.
"""

import time

import numpy as np
import torch

from g1_reference_spatial.dataset import CameraSpatialNormalizer
from g1_reference_spatial.geometry import (
    CONTRACT,
    observe_history,
    pack_camera_action,
    unpack_camera_action,
)
from g1_reference_spatial.history_policy import format_vlm_history
from g1_reference_spatial.runtime import (
    CameraHistory,
    WorldChunk,
    load_camera_calibration,
    world_to_legacy_action62,
)


class SpatialCameraHistory(CameraHistory):
    def append(
        self,
        timestamp,
        positions,
        quaternions,
        controls,
        camera_position,
        camera_quaternion,
        body_joints=None,
    ):
        # body_joints is accepted only for the existing simulator transport ABI.
        # It is never read or encoded into the62D network state.
        super().append(
            timestamp, positions, quaternions, controls, camera_position, camera_quaternion
        )
        self.rows[-1] = (
            *self.rows[-1],
            np.asarray([] if body_joints is None else body_joints).copy(),
        )

    def observation(self, t0):
        if not self.rows:
            raise ValueError("Measured history is empty")
        columns = [np.asarray(v) for v in zip(*self.rows)]
        times, p, q, u, cp, cq, body = columns
        if len(times) == 1:
            if abs(t0 - times[0]) > 1e-7:
                raise ValueError("Newest measurement does not cover capture time")
            # Synthetic leading timestamp is padding only. State_valid is fixed
            # afterwards; it is never presented as an actual past measurement.
            times = np.array([times[0] - 0.02, times[0]])
            p, q, u, cp, cq, body = [np.repeat(v, 2, axis=0) for v in columns[1:]]
        episode = dict(
            measured_times=times,
            measured_positions=p,
            measured_quaternions=q,
            measured_controls=u,
            camera_times=times,
            camera_positions=cp,
            camera_quaternions=cq,
        )
        result = observe_history(episode, t0)
        result["state_valid"] &= result["state_times"] >= self.rows[0][0] - 1e-7
        return result


class SpatialWorldChunk(WorldChunk):
    @classmethod
    def from_action(
        cls,
        physical_action,
        *,
        observation_time,
        camera_position,
        camera_quaternion,
        previous=None,
        previous_valid=None,
    ):
        a = np.asarray(physical_action)
        if a.shape != (45, 62) or not np.isfinite(a).all() or np.max(np.abs(a[:, :18])) > 5:
            raise ValueError("Invalid/divergent camera-Spatial reference")
        p, q, u = unpack_camera_action(a, camera_position, camera_quaternion)
        dot = np.abs(np.sum(q[1:] * q[:-1], axis=-1))
        if (2 * np.arccos(np.clip(dot, 0, 1)) > np.pi / 2).any():
            raise ValueError("Reference angular step exceeds90deg/20ms")
        if (np.linalg.norm(np.diff(p, axis=0), axis=-1) > 1).any():
            raise ValueError("Reference linear step exceeds1m/20ms")
        # Validate the RAW RTC-clamped prediction. No extra output blend hides errors.
        if (previous is None) != (previous_valid is None):
            raise ValueError("Aligned previous and validity must be supplied together")
        return cls(float(observation_time), observation_time + np.arange(45) * 0.02, p, q, u)


def aligned_previous(chunk, observation):
    if chunk is None:
        return np.zeros((30, 62), np.float32), np.zeros(30, np.float32)
    if chunk.observation_time >= observation["observation_time"] - 1e-7:
        raise ValueError("Previous chunk must be strictly causal")
    times = observation["observation_time"] + np.arange(30) * 0.02
    p, q, u, valid = chunk.sample(times)
    a = pack_camera_action(
        p, q, u, observation["anchor_position"], observation["anchor_quaternion"]
    )
    a[~valid] = 0
    return a, valid.astype(np.float32)


class G1CameraSpatialPolicy:
    replan_period = CONTRACT.replan_period

    def __init__(self, model, processor, normalizer, calibration_path, *, embodiment_id=31):
        _, sha = load_camera_calibration(calibration_path)
        if not isinstance(normalizer, CameraSpatialNormalizer):
            raise TypeError("Use matching camera-Spatial normalizer")
        if (
            not getattr(model.config, "use_g1_reference_spatial_head", False)
            or model.config.g1_reference_spatial_contract != CONTRACT.to_dict()
            or model.config.g1_reference_spatial_calibration_sha256 != sha
            or model.config.g1_reference_spatial_normalization_sha256 != normalizer.fingerprint()
        ):
            raise ValueError("Checkpoint/runtime contract, calibration or statistics differ")
        self.model, self.processor, self.normalizer = model, processor, normalizer
        self.embodiment_id = embodiment_id
        self.history, self.committed_chunk = SpatialCameraHistory(), None
        self.model.eval()

    @torch.no_grad()
    def predict(self, *, t0, stereo_images, image_times, language):
        if not self.history.rows:
            raise ValueError("Measured history is empty")
        images = np.asarray(stereo_images)
        if (
            images.ndim != 5
            or images.shape[0] != CONTRACT.image_frames
            or images.shape[1] not in (1, 2)
            or images.shape[2:] != (320, 320, 3)
        ):
            raise ValueError("Require three genuine mono/stereo320 RGB exposures")
        views = images.shape[1]
        times = np.asarray(image_times)
        if (
            times.shape != (CONTRACT.image_frames, views)
            or not np.isfinite(times).all()
            or abs(times[-1, 0] - t0) > 1e-6
            or (np.abs(times - times[:, :1]) > 0.0200001).any()
        ):
            raise ValueError("Invalid stereo exposure timestamps")
        wanted = np.maximum(
            t0 + np.arange(1 - CONTRACT.image_frames, 1) * CONTRACT.image_period,
            self.history.rows[0][0],
        )
        if ((times[:, 0] > wanted + 1e-7) | (wanted - times[:, 0] > 0.08)).any():
            raise ValueError("Incorrect/stale image history cadence")
        observed = self.history.observation(t0)
        previous, valid = aligned_previous(self.committed_chunk, observed)
        features = format_vlm_history(
            self.processor, stereo_images, language, relative_times=times - t0
        )
        stats = self.normalizer.statistics["action"]
        features.update(
            state=self.normalizer.normalize("state", observed["state"]),
            state_valid=observed["state_valid"],
            camera_previous=previous,
            camera_previous_valid=valid,
            camera_action_offset=np.asarray(stats["offset"], np.float32),
            camera_action_scale=np.asarray(stats["scale"], np.float32),
            embodiment_id=np.int64(self.embodiment_id),
        )
        inputs = self.model.collator([features])["inputs"]
        with torch.autocast(
            device_type=self.model.device.type,
            dtype=torch.bfloat16,
            enabled=self.model.device.type == "cuda",
        ):
            action = self.model.get_action(inputs).action_pred[0].float().cpu().numpy()
        physical_action = self.normalizer.denormalize("action", action)
        try:
            return SpatialWorldChunk.from_action(
                physical_action,
                observation_time=t0,
                camera_position=observed["anchor_position"],
                camera_quaternion=observed["anchor_quaternion"],
                previous=previous,
                previous_valid=valid,
            )
        except ValueError:
            import os
            from pathlib import Path

            debug = os.environ.get("G1_CAMERA_SPATIAL_DEBUG_DIR")
            if debug:
                folder = Path(debug)
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    folder / f"rejected_{time.time_ns()}_t{t0:.2f}.npz",
                    action=physical_action,
                    t0=t0,
                    anchor_position=observed["anchor_position"],
                    anchor_quaternion=observed["anchor_quaternion"],
                    state=observed["state"],
                    previous=previous,
                    previous_valid=valid,
                )
            raise

    def commit(self, chunk, now):
        chunk.executable_window(now)
        if self.committed_chunk and chunk.observation_time <= self.committed_chunk.observation_time:
            raise ValueError("Reject out-of-order inference")
        self.committed_chunk = chunk

    def tracker_window(self, now, *, legacy_anchor_position, legacy_anchor_yaw):
        if self.committed_chunk is None:
            raise ValueError("No committed reference")
        times, p, q, u = self.committed_chunk.executable_window(now)
        return dict(
            times=times,
            world_key_pos=p,
            world_key_rot_xyzw=q,
            extra_control=u,
            legacy_action62=world_to_legacy_action62(
                p, q, u, legacy_anchor_position, legacy_anchor_yaw
            ),
        )
