"""Workhorse-style history augmentation, independent of legacy noise code.

One backward random walk moves recorded body/camera histories; smaller walks
move wrists/feet. At the newest exposure all walks are identity. RGB uses the
same camera transforms and calibrated depth. Optional rigid part labels refine
self-body projection; the paper-style default does not require segmentation. Future clean
commands, query anchor and current geometric state are never perturbed.
Measured wrist/finger angles additionally receive small, correlated sensing
noise, including at t0. This does not move the robot or alter rendered geometry.
This is segmented rigid reprojection, not a new IK/physics run.
"""

from dataclasses import asdict, dataclass
import json

import numpy as np
from scipy.spatial.transform import Rotation

from gr00t.data.state_action.g1_workhorse import (
    CONTRACT,
    FINGER_STATE_NOISE_STD_RAD,
    WRIST_STATE_NOISE_STD_RAD,
    interpolate_stream,
    pack_history,
    unpack_poses,
)


PART_SCHEMA = "workhorse_rigid_parts_v1"
# Background is static; torso/head/remaining robot follow common body drift.
# Wrists/feet follow their own residual walk as well. Held objects must be
# assigned to the holding-hand part by the RGBD exporter, not to background.
PART_LINKS = (None, None, 1, 2, 4, 5)


@dataclass(frozen=True)
class WorkhorseAugmentationConfig:
    version: str = "workhorse-history-augmentation-v2"
    probability: float = 1.0
    drift_probability: float = 1.0
    photometric_probability: float = 1.0
    history_mask_probability: float = 0.05
    link_mask_probability: float = 0.02
    joint_measurement_noise_probability: float = 1.0
    wrist_measurement_noise_std_rad: float = WRIST_STATE_NOISE_STD_RAD
    finger_measurement_noise_std_rad: float = FINGER_STATE_NOISE_STD_RAD
    joint_noise_history_correlation: float = 0.8
    joint_noise_clip_std: float = 3.0
    body_translation_step_m: float = 0.003
    body_rotation_step_rad: float = 0.003
    body_translation_limit_m: float = 0.03
    body_rotation_limit_rad: float = 0.05
    limb_translation_step_m: float = 0.0008
    limb_rotation_step_rad: float = 0.0015
    limb_translation_limit_m: float = 0.01
    limb_rotation_limit_rad: float = 0.025
    motion_reference_m_s: float = 0.3
    maximum_motion_multiplier: float = 2.0
    brightness_range: tuple = (0.85, 1.15)
    contrast_range: tuple = (0.85, 1.15)
    lighting_gradient_limit: float = 0.1
    maximum_hole_fraction: float = 0.12
    rigid_part_reprojection: bool = False
    seed: int = 20261102

    def validate(self):
        for key, value in asdict(self).items():
            if key in ("version", "seed"):
                continue
            values = np.asarray(value, np.float64)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Invalid Workhorse augmentation {key}")
            if "probability" in key or key == "maximum_hole_fraction":
                if (values > 1).any():
                    raise ValueError(f"Probability outside [0,1]: {key}")
        for key in ("brightness_range", "contrast_range"):
            bounds = getattr(self, key)
            if len(bounds) != 2 or bounds[0] <= 0 or bounds[1] < bounds[0]:
                raise ValueError(f"Invalid photometric bounds {key}")
        if self.motion_reference_m_s <= 0 or self.maximum_motion_multiplier < 1:
            raise ValueError("Invalid motion-dependent walk scale")
        if self.joint_noise_history_correlation > 1 or self.joint_noise_clip_std <= 0:
            raise ValueError("Invalid joint sensing noise correlation/clip")
        return self

    @classmethod
    def from_json(cls, path):
        with open(path) as stream:
            values = json.load(stream)
        # Explicit historical v1 configs remain reproducible. Fresh defaults
        # are v2; do not silently enable a new noise source in an archived run.
        if values.get("version") == "workhorse-history-augmentation-v1":
            values.setdefault("joint_measurement_noise_probability", 0.0)
        return cls(**values).validate()

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class AugmentationPlan:
    active: bool
    drift: bool = False
    photometric: bool = False


def _bound_vectors(value, limit):
    return value * np.minimum(
        1.0, limit / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-12)
    )


def _transforms(positions, quaternions):
    shape = np.shape(positions)[:-1]
    result = np.broadcast_to(np.eye(4), (*shape, 4, 4)).copy()
    result[..., :3, 3] = positions
    result[..., :3, :3] = (
        Rotation.from_quat(np.asarray(quaternions).reshape(-1, 4)).as_matrix().reshape(*shape, 3, 3)
    )
    return result


def _sample_pose_stream(times, positions, quaternions, wanted):
    p, q, _, _ = interpolate_stream(
        times,
        np.repeat(np.asarray(positions)[:, None], 6, 1),
        np.repeat(np.asarray(quaternions)[:, None], 6, 1),
        np.zeros((len(times), 20)),
        np.asarray(wanted).reshape(-1),
        history=True,
    )
    return _transforms(p[:, 0], q[:, 0])


def project_rgbd(rgb, depth, parts, source_to_destination, rays, *, fill=128):
    """Exact rigid point projection with a nearest-depth z-buffer and hole mask.

    Segmentation IDs0..5 follow PART_SCHEMA. Rays are optical XYZ with Z=1;
    depth is metric OPTICAL Z, not Euclidean range. No guessed constant depth.
    """
    rgb, depth, parts = np.asarray(rgb), np.asarray(depth, np.float32), np.asarray(parts)
    if rgb.shape != (320, 320, 3) or rgb.dtype != np.uint8:
        raise ValueError("Require calibrated stereo320 uint8 RGB")
    if depth.shape != (320, 320) or parts.shape != depth.shape:
        raise ValueError("RGB/depth/part masks are not pixel-aligned")
    if parts.dtype.kind not in "ui" or ((parts < 0) | (parts > 5)).any():
        raise ValueError("Unknown rigid part labels")
    matrices, k = source_to_destination
    if matrices.shape != (6, 4, 4) or not np.isfinite(matrices).all():
        raise ValueError("Invalid coupled reprojection transforms")
    z = depth.reshape(-1)
    safe_z = np.where(np.isfinite(z) & (z > 0), z, 1.0)
    points = rays * safe_z[:, None]
    labels = parts.reshape(-1)
    projected = np.empty_like(points)
    # Avoid BLAS thread fan-out in DataLoader workers; transforms are only3x3.
    for part in range(6):
        selected = labels == part
        p = points[selected]
        rotation, translation = matrices[part, :3, :3], matrices[part, :3, 3]
        for axis in range(3):
            projected[selected, axis] = (
                p[:, 0] * rotation[axis, 0]
                + p[:, 1] * rotation[axis, 1]
                + p[:, 2] * rotation[axis, 2]
                + translation[axis]
            )
    new_z = projected[:, 2]
    valid = np.isfinite(z) & (z > 0) & np.isfinite(projected).all(1) & (new_z > 1e-4)
    denom = np.maximum(new_z, 1e-4)
    u = np.rint(k[0, 0] * projected[:, 0] / denom + k[0, 2]).astype(np.int64)
    v = np.rint(k[1, 1] * projected[:, 1] / denom + k[1, 2]).astype(np.int64)
    valid &= (u >= 0) & (u < 320) & (v >= 0) & (v < 320)
    source_ids = np.flatnonzero(valid)
    target_ids = v[valid] * 320 + u[valid]
    zbuffer = np.full(320 * 320, np.inf, np.float32)
    np.minimum.at(zbuffer, target_ids, new_z[valid])
    front = new_z[valid] <= zbuffer[target_ids] + 1e-5
    output = np.full((320 * 320, 3), fill, np.uint8)
    output[target_ids[front]] = rgb.reshape(-1, 3)[source_ids[front]]
    holes = ~np.isfinite(zbuffer)
    return output.reshape(320, 320, 3), holes.reshape(320, 320)


def first_order_depth_warp(rgb, depth, source_to_destination, intrinsics, rays):
    """Paper-style depth interaction matrix and inverse bilinear image warp.

    Valid for the small history drifts used here. This is a first-order camera
    approximation, not an occlusion-complete renderer. No dense sort/z-buffer.
    """
    import cv2

    cv2.setNumThreads(1)
    depth = np.asarray(depth, np.float32)
    if depth.shape != (320, 320):
        raise ValueError("Expected pixel-aligned optical-Z depth")
    valid = np.isfinite(depth) & (depth > 0)
    inverse_depth = np.divide(1.0, depth, out=np.zeros_like(depth), where=valid)
    x, y = rays[:, 0].reshape(320, 320), rays[:, 1].reshape(320, 320)
    wx, wy, wz = Rotation.from_matrix(source_to_destination[:3, :3]).as_rotvec().astype(np.float32)
    tx, ty, tz = source_to_destination[:3, 3].astype(np.float32)
    fx, fy = np.float32(intrinsics[0, 0]), np.float32(intrinsics[1, 1])
    du = fx * ((tx - x * tz) * inverse_depth - x * y * wx + (1 + x * x) * wy - y * wz)
    dv = fy * ((ty - y * tz) * inverse_depth - (1 + y * y) * wx + x * y * wy + x * wz)
    u = np.broadcast_to(np.arange(320, dtype=np.float32)[None], (320, 320))
    v = np.broadcast_to(np.arange(320, dtype=np.float32)[:, None], (320, 320))
    map_x, map_y = u - du, v - dv
    holes = (~valid) | (map_x < 0) | (map_x > 319) | (map_y < 0) | (map_y > 319)
    output = cv2.remap(
        rgb,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(128, 128, 128),
    )
    output[~valid] = 128
    return output, holes


class WorkhorseHistoryAugmenter:
    def __init__(self, calibration, config=None):
        self.config = (config or WorkhorseAugmentationConfig()).validate()
        if isinstance(calibration, (str, bytes)) or hasattr(calibration, "__fspath__"):
            with open(calibration) as stream:
                calibration = json.load(stream)
        self.rays, self.intrinsics, self.left_T_eye = [], [], []
        left = np.asarray(calibration["eyes"]["left"]["torso_T_optical"], np.float64)
        for eye in ("left", "right"):
            info = calibration["eyes"][eye]
            values = info["outer_crop320"]["intrinsics"]
            k = np.array(
                [[values["fx"], 0, values["cx"]], [0, values["fy"], values["cy"]], [0, 0, 1]],
                np.float32,
            )
            v, u = np.mgrid[:320, :320].astype(np.float32)
            self.rays.append(
                np.stack(
                    ((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)), -1
                ).reshape(-1, 3)
            )
            self.intrinsics.append(k)
            self.left_T_eye.append(np.linalg.inv(left) @ np.asarray(info["torso_T_optical"]))
        v, u = np.mgrid[:320, :320].astype(np.float32)
        self.gradient_x, self.gradient_y = (u - 159.5) / 159.5, (v - 159.5) / 159.5

    def plan(self, rng):
        cfg = self.config
        if rng.random() >= cfg.probability:
            return AugmentationPlan(False)
        return AugmentationPlan(
            True, rng.random() < cfg.drift_probability, rng.random() < cfg.photometric_probability
        )

    def drift_history(self, sample, rng):
        """Continuous body/camera and wrist/foot histories, exact identity at t0."""
        cfg = self.config
        state = sample["state"]
        physical = np.concatenate((state[:, :54], state[:, 58:]), -1)
        p, q, controls = unpack_poses(
            physical, sample["anchor_position"], sample["anchor_quaternion"]
        )
        cp, cq = sample["camera_positions"], sample["camera_quaternions"]
        speed = np.linalg.norm(np.diff(cp, axis=0), axis=-1) / np.diff(sample["state_times"])
        multiplier = min(
            cfg.maximum_motion_multiplier, 1.0 + float(np.mean(speed)) / cfg.motion_reference_m_s
        )
        # Batch exponential maps, then only12 tiny matrix products. This avoids
        # calling SciPy for each limb/time and computes no unused posed outputs.
        count = len(state)
        step_scale = np.sqrt(float(np.mean(np.diff(sample["state_times"]))) / CONTRACT.state_period)
        draws = rng.normal(size=(count - 1, 2, 3)) * step_scale
        steps = np.broadcast_to(np.eye(4), (count - 1, 4, 4)).copy()
        steps[:, :3, :3] = Rotation.from_rotvec(
            draws[:, 0] * cfg.body_rotation_step_rad * multiplier
        ).as_matrix()
        steps[:, :3, 3] = draws[:, 1] * cfg.body_translation_step_m * multiplier
        local = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
        cumulative = np.eye(4)
        for i, step in enumerate(steps):
            cumulative = step @ cumulative
            local[count - 2 - i] = cumulative
        cameras = _transforms(cp, cq)
        local[:, :3, 3] = _bound_vectors(local[:, :3, 3], cfg.body_translation_limit_m)
        rv = Rotation.from_matrix(local[:, :3, :3]).as_rotvec()
        local[:, :3, :3] = Rotation.from_rotvec(
            _bound_vectors(rv, cfg.body_rotation_limit_rad)
        ).as_matrix()
        body = cameras @ local @ np.linalg.inv(cameras)
        body[-1] = np.eye(4)
        p = np.einsum("tij,tkj->tki", body[:, :3, :3], p) + body[:, None, :3, 3]
        q = (
            (
                Rotation.from_matrix(np.repeat(body[:, None, :3, :3], 6, 1).reshape(-1, 3, 3))
                * Rotation.from_quat(q.reshape(-1, 4))
            )
            .as_quat()
            .reshape(-1, 6, 4)
        )
        new_camera = body @ cameras
        parts = np.repeat(body[:, None], 6, 1)
        parts[:, 0] = np.eye(4)  # Static world/background.
        translation = np.zeros((count, 4, 3))
        rotation = np.zeros_like(translation)
        translation[:-1] = np.cumsum(
            rng.normal(0, cfg.limb_translation_step_m * step_scale, (count - 1, 4, 3)), axis=0
        )[::-1]
        rotation[:-1] = np.cumsum(
            rng.normal(0, cfg.limb_rotation_step_rad * step_scale, (count - 1, 4, 3)), axis=0
        )[::-1]
        translation = _bound_vectors(translation, cfg.limb_translation_limit_m)
        rotation = _bound_vectors(rotation, cfg.limb_rotation_limit_rad)
        basis = new_camera[:, :3, :3][:, None]
        local_rotation = (
            Rotation.from_rotvec(rotation.reshape(-1, 3)).as_matrix().reshape(count, 4, 3, 3)
        )
        world_rotation = basis @ local_rotation @ np.swapaxes(basis, -1, -2)
        world_translation = np.einsum(
            "tkij,tkj->tki", np.broadcast_to(basis, (count, 4, 3, 3)), translation
        )
        links = [1, 2, 4, 5]
        residual = np.broadcast_to(np.eye(4), (count, 4, 4, 4)).copy()
        residual[:, :, :3, :3] = world_rotation
        residual[:, :, :3, 3] = (
            p[:, links]
            + world_translation
            - np.einsum("tkij,tkj->tki", world_rotation, p[:, links])
        )
        p[:, links] += world_translation
        q[:, links] = (
            (
                Rotation.from_matrix(world_rotation.reshape(-1, 3, 3))
                * Rotation.from_quat(q[:, links].reshape(-1, 4))
            )
            .as_quat()
            .reshape(count, 4, 4)
        )
        parts[:, [2, 3, 4, 5]] = residual @ body[:, None]
        parts[-1] = np.eye(4)
        result = pack_history(
            p,
            q,
            controls,
            sample["anchor_position"],
            sample["anchor_quaternion"],
            new_camera[:, :3, 3],
            Rotation.from_matrix(new_camera[:, :3, :3]).as_quat(),
        )
        result[-1] = state[-1]  # No numerical drift of the immutable current state.
        return result, body, parts

    def _warp_images(self, sample, images, image_times, episode, body, parts, depth, labels):
        if np.shape(depth) != (len(images), 2, 320, 320):
            raise ValueError("Coupled drift requires aligned depth for both eyes")
        if self.config.rigid_part_reprojection:
            if np.shape(labels) != (len(images), 2, 320, 320):
                raise ValueError("Rigid-part refinement requires aligned part labels")
        else:
            labels = np.zeros((len(images), 2, 320, 320), np.uint8)
        query_times = np.asarray(image_times).reshape(-1)
        body_t = _sample_pose_stream(
            sample["state_times"],
            body[:, :3, 3],
            Rotation.from_matrix(body[:, :3, :3]).as_quat(),
            query_times,
        )
        part_t = None
        if self.config.rigid_part_reprojection:
            part_t = np.stack(
                [
                    _sample_pose_stream(
                        sample["state_times"],
                        parts[:, part, :3, 3],
                        Rotation.from_matrix(parts[:, part, :3, :3]).as_quat(),
                        query_times,
                    )
                    for part in range(6)
                ],
                axis=1,
            )
        left_poses = _sample_pose_stream(
            episode["camera_times"],
            episode["camera_positions"],
            episode["camera_quaternions"],
            query_times,
        )
        output, maximum_holes = np.array(images, copy=True), 0.0
        for i in range(len(images)):
            for eye in range(2):
                j = i * 2 + eye
                if np.allclose(body_t[j], np.eye(4), atol=1e-10) and (
                    part_t is None or np.allclose(part_t[j], np.eye(4), atol=1e-10)
                ):
                    continue
                old_camera = left_poses[j] @ self.left_T_eye[eye]
                new_camera = body_t[j] @ old_camera
                if part_t is None:
                    matrix = np.linalg.inv(new_camera) @ old_camera
                    output[i, eye], holes = first_order_depth_warp(
                        images[i, eye], depth[i, eye], matrix, self.intrinsics[eye], self.rays[eye]
                    )
                else:
                    matrices = np.linalg.inv(new_camera)[None] @ part_t[j] @ old_camera[None]
                    output[i, eye], holes = project_rgbd(
                        images[i, eye],
                        depth[i, eye],
                        labels[i, eye],
                        (matrices, self.intrinsics[eye]),
                        self.rays[eye],
                    )
                maximum_holes = max(maximum_holes, float(holes.mean()))
        return output, maximum_holes

    def apply(
        self, sample, images, *, image_times, episode, rng, plan=None, depth=None, labels=None
    ):
        plan = self.plan(rng) if plan is None else plan
        metadata = dict(
            active=plan.active,
            drift_requested=plan.drift,
            drift_applied=False,
            drift_rejected=False,
            maximum_hole_fraction=0.0,
            joint_measurement_noise_applied=False,
        )
        if not plan.active:
            return sample, images, metadata
        result = dict(sample)
        result["state"] = np.array(sample["state"], copy=True)
        result["state_valid"] = np.array(sample["state_valid"], copy=True)
        output = images
        if plan.drift:
            if depth is None:
                raise ValueError(
                    "Workhorse physical history drift needs calibrated RGBD; no state-only fallback"
                )
            state, body, parts = self.drift_history(sample, rng)
            warped, holes = self._warp_images(
                sample, images, image_times, episode, body, parts, depth, labels
            )
            metadata["maximum_hole_fraction"] = holes
            if holes <= self.config.maximum_hole_fraction:
                result["state"], output = state, warped
                metadata["drift_applied"] = True
            else:
                # Roll back BOTH modalities together; do not train inconsistent data.
                metadata["drift_rejected"] = True
        if plan.photometric:
            cfg = self.config
            gain = np.float32(rng.uniform(*cfg.brightness_range))
            contrast = np.float32(rng.uniform(*cfg.contrast_range))
            gx, gy = rng.uniform(
                -cfg.lighting_gradient_limit, cfg.lighting_gradient_limit, 2
            ).astype(np.float32)
            lighting = gain * (1 + gx * self.gradient_x + gy * self.gradient_y)
            output = np.array(output, np.float32, copy=True)
            np.multiply(output, (contrast * lighting)[None, None, ..., None], out=output)
            np.add(
                output,
                (np.float32(127.5) * (1 - contrast) * lighting)[None, None, ..., None],
                out=output,
            )
            np.clip(output, 0, 255, out=output)
            output = output.astype(np.uint8)
        # Random historical observation/link masking, not state white noise.
        keep = np.arange(len(sample["state"])) < len(sample["state"]) - 1
        valid = result["state_valid"]
        drop = (
            (rng.random(len(sample["state"])) < self.config.history_mask_probability) & keep & valid
        )
        result["state_valid"][drop] = False
        result["state"][drop] = 0
        links = (
            (rng.random((len(sample["state"]), 6)) < self.config.link_mask_probability)
            & keep[:, None]
            & valid[:, None]
        )
        for link in range(6):
            result["state"][links[:, link], link * 3 : link * 3 + 3] = 0
            result["state"][links[:, link], 18 + link * 6 : 18 + link * 6 + 6] = 0
        result["masked_links"] = links
        cfg = self.config
        if (
            cfg.joint_measurement_noise_probability > 0
            and rng.random() < cfg.joint_measurement_noise_probability
        ):
            # Measurement error, not pose drift: current angles can be noisy
            # while the current camera/poses and clean action targets stay exact.
            # A shared bias models calibration error; the smaller frame term
            # models sensing jitter without independently shaking every history.
            sigma = np.repeat(
                [cfg.wrist_measurement_noise_std_rad, cfg.finger_measurement_noise_std_rad],
                [6, 14],
            )
            rho = cfg.joint_noise_history_correlation
            noise = np.sqrt(rho) * rng.normal(size=(1, 20)) + np.sqrt(1 - rho) * rng.normal(
                size=(len(sample["state"]), 20)
            )
            noise = np.clip(noise, -cfg.joint_noise_clip_std, cfg.joint_noise_clip_std) * sigma
            valid = result["state_valid"]
            result["state"][valid, 58:] += noise[valid].astype(np.float32)
            metadata["joint_measurement_noise_applied"] = bool((sigma > 0).any())
        return result, output, metadata
