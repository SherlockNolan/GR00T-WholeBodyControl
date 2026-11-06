"""Reuse the proven dense RGBD loader with a distinct camera-Spatial contract."""

import hashlib
import json
import multiprocessing

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import ndtri

from g1_camera_spatial.augmentation import WorkhorseAugmentationConfig
from g1_camera_spatial.geometry import (
    CONTRACT,
    build_sample,
    previous_random_walk,
    random_walk,
)
from g1_camera_spatial.history_dataset import WorkhorseDataset
from g1_camera_spatial.history_geometry import (
    pack_history as pack_workhorse_history,
)
from g1_camera_spatial.history_geometry import (
    rotation_from_6d,
)


class CameraSpatialNormalizer:
    def __init__(self, statistics):
        if statistics["contract"] != CONTRACT.to_dict():
            raise ValueError("Use matching camera-Spatial85 statistics")
        self.statistics = statistics
        for key, dim in (("state", 85), ("action", 62)):
            for name in ("offset", "scale"):
                v = np.asarray(statistics[key][name])
                if v.shape != (dim,) or not np.isfinite(v).all():
                    raise ValueError("Invalid normalization dimensions/values")
            if (np.asarray(statistics[key]["scale"]) <= 0).any():
                raise ValueError("Normalization scales must be positive")

    def fingerprint(self):
        return hashlib.sha256(
            json.dumps(self.statistics, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def normalize(self, key, value):
        s = self.statistics[key]
        return ((np.asarray(value) - s["offset"]) / s["scale"]).astype(np.float32)

    def denormalize(self, key, value):
        s = self.statistics[key]
        return (np.asarray(value) * s["scale"] + s["offset"]).astype(np.float32)

    @classmethod
    def fit(cls, samples):
        moments = {
            key: [0, np.zeros(dim), np.zeros(dim)] for key, dim in (("state", 85), ("action", 62))
        }
        for sample in samples:
            for key, (n, mean, m2) in list(moments.items()):
                v = np.asarray(sample[key], np.float64)
                if key == "state":
                    v = v[np.asarray(sample["state_valid"], bool)]
                if not len(v):
                    continue
                if v.ndim != 2 or v.shape[1] != len(mean) or not np.isfinite(v).all():
                    raise ValueError("Invalid genuine normalization sample")
                count = len(v)
                delta = v.mean(0) - mean
                moments[key] = [
                    n + count,
                    mean + delta * count / (n + count),
                    m2 + ((v - v.mean(0)) ** 2).sum(0) + delta**2 * n * count / (n + count),
                ]
        out = dict(
            contract=CONTRACT.to_dict(), normalization="physical-floors-quaternion-identity-v1"
        )
        for key, (n, mean, m2) in moments.items():
            if n < 2:
                raise ValueError("Insufficient real training observations")
            std = np.sqrt(m2 / n)
            if key == "state":
                floors = np.r_[
                    np.full(6, 0.01),
                    np.full(14, 0.02),
                    np.full(18, 0.005),
                    np.ones(24),
                    np.full(23, 0.01),
                ]
                quat = slice(38, 62)
            else:
                floors = np.r_[np.full(18, 0.005), np.ones(24), np.full(6, 0.01), np.full(14, 0.02)]
                quat = slice(18, 42)
            scale = np.maximum(std, floors)
            mean[quat], scale[quat] = 0, 1
            out[key] = dict(
                offset=mean.tolist(), scale=scale.tolist(), data_std=std.tolist(), count=n
            )
        return cls(out)


class CameraSpatialAugmenter:
    """Rigid history/image walk plus independent sensing error, clean GT.

    Gaussian feature noise models estimation error, not a physical robot move.
    It does not warp RGB or mutate the actual exposure-time camera anchor.
    """

    def __init__(self, existing_augmenter):
        self.base = existing_augmenter
        self.config = existing_augmenter.config
        # Discrete Gaussian at the output sensor's uint8 resolution. Avoid
        # millions of floating normal draws/worker for eight RGB images.
        self.rgb_noise_lut = np.rint(2 * ndtri((np.arange(256) + 0.5) / 256)).astype(np.int16)

    def plan(self, rng):
        return self.base.plan(rng)

    def apply(self, sample, images, **kwargs):
        rng = kwargs["rng"]
        original = sample["state"]
        p = original[:, 20:38].reshape(CONTRACT.state_frames, 6, 3)
        q = original[:, 38:62].reshape(CONTRACT.state_frames, 6, 4)
        # Only a representation bridge; the saved network state remains85D.
        world_p = Rotation.from_quat(sample["anchor_quaternion"]).apply(p.reshape(-1, 3))
        world_p = world_p.reshape(CONTRACT.state_frames, 6, 3) + sample["anchor_position"]
        world_q = (
            (Rotation.from_quat(sample["anchor_quaternion"]) * Rotation.from_quat(q.reshape(-1, 4)))
            .as_quat()
            .reshape(CONTRACT.state_frames, 6, 4)
        )
        temp = dict(
            sample,
            state=pack_workhorse_history(
                world_p,
                world_q,
                original[:, :20],
                sample["anchor_position"],
                sample["anchor_quaternion"],
                sample["camera_positions"],
                sample["camera_quaternions"],
            ),
        )
        out, rgb, meta = self.base.apply(temp, images, **kwargs)
        if not kwargs["plan"].active:
            return sample, images, meta
        state = original.copy()
        state[:, 20:38] = out["state"][:, :18]
        state[:, 38:62] = (
            Rotation.from_matrix(rotation_from_6d(out["state"][:, 18:54].reshape(-1, 6)))
            .as_quat()
            .reshape(CONTRACT.state_frames, 24)
        )
        valid = out["state_valid"]
        if kwargs["plan"].drift and meta["drift_applied"]:
            joint_sigma = np.r_[np.full(6, 0.01), np.full(14, 0.02), np.full(23, 0.01)]
            walk = random_walk(
                rng, CONTRACT.state_frames, 43, joint_sigma, dt=CONTRACT.state_period, backward=True
            )
            state[:, :20] += walk[:, :20]
            state[:, 62:] += walk[:, 20:]
        # Preserve exact current geometry under the backwards walk itself.
        state[-1] = original[-1]
        if rng.random() < 0.8:
            # Bias + per-frame Gaussian simulate an imperfect latest sensor too.
            sigma = np.r_[np.full(6, 0.01), np.full(14, 0.02), np.full(23, 0.01)]
            noise = 0.8**0.5 * rng.normal(size=(1, 43)) + 0.2**0.5 * rng.normal(
                size=(CONTRACT.state_frames, 43)
            )
            noise = np.clip(noise, -3, 3) * sigma
            state[:, :20] += noise[:, :20]
            state[:, 62:] += noise[:, 20:]
            trans = np.clip(rng.normal(0, 0.002, (CONTRACT.state_frames, 3)), -0.006, 0.006)
            rot = np.clip(rng.normal(0, 0.005, (CONTRACT.state_frames, 3)), -0.015, 0.015)
            points = state[:, 20:38].reshape(CONTRACT.state_frames, 6, 3)
            center = points[:, :1].copy()
            points[:] = (
                np.einsum("tij,tkj->tki", Rotation.from_rotvec(rot).as_matrix(), points - center)
                + center
                + trans[:, None]
            )
            delta = Rotation.from_rotvec(np.repeat(rot, 6, 0))
            state[:, 38:62] = (
                (delta * Rotation.from_quat(state[:, 38:62].reshape(-1, 4)))
                .as_quat()
                .reshape(CONTRACT.state_frames, 24)
            )
        masked = out.get("masked_links", np.zeros((CONTRACT.state_frames, 6), bool))
        for link in range(6):
            state[masked[:, link], 20 + link * 3 : 23 + link * 3] = 0
            state[masked[:, link], 38 + link * 4 : 42 + link * 4] = 0
        state[~valid] = 0
        noise = self.rgb_noise_lut[rng.integers(0, 256, images.shape, dtype=np.uint8)]
        rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        result = dict(sample, state=state, state_valid=valid, masked_links=masked)
        meta.update(
            joint_walk=True,
            gaussian_observation_noise=True,
            rgb_gaussian_std_8bit=2,
            gaussian_is_feature_measurement_not_physical_motion=True,
        )
        return result, rgb, meta


class CameraSpatialDataset(WorkhorseDataset):
    contract = CONTRACT
    build_geometry_sample = staticmethod(build_sample)

    def __init__(self, *args, feedback=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.feedback = feedback
        self.loss_scales = None
        self.epoch = multiprocessing.get_context("spawn").Value("q", 0)

    def enable_augmentation(self, calibration_path, config=None):
        if config is None:
            config = WorkhorseAugmentationConfig(joint_measurement_noise_probability=0)
        if config.joint_measurement_noise_probability:
            raise ValueError("Camera state has its own sensing noise; disable legacy duplicate")
        super().enable_augmentation(calibration_path, config)
        self.augmenter = CameraSpatialAugmenter(self.augmenter)

    def normalize_sample_state(self, sample):
        state = self.normalizer.normalize("state", sample["state"])
        for link in range(6):
            if "masked_links" in sample:
                mask = sample["masked_links"][:, link]
                state[mask, 20 + 3 * link : 23 + 3 * link] = 0
                state[mask, 38 + 4 * link : 42 + 4 * link] = 0
        state[~sample["state_valid"]] = 0
        return state

    def __getitem__(self, index):
        # Match each selected model previous to its own complete observation
        # and GT. Non-model observations retain the native uniform sampler.
        if (
            self.augmenter is None
            or self.feedback is None
            or not getattr(self.feedback, "query_pool", False)
        ):
            return super().__getitem__(index)
        rng = self._rng()
        self._planned_source_draw = float(rng.random())
        try:
            if self._planned_source_draw < 0.1:
                planned = self.feedback.planned_query(rng, len(self))
                if planned is not None:
                    index = planned
            return super().__getitem__(index)
        finally:
            self._planned_source_draw = None

    def condition_features(self, vlm, sample, index):
        ep, t0 = self.index[index]
        rng = self._rng() if self.augmenter is not None else np.random.default_rng(0)
        source = 3  # 0=model,1=dropout,2=random walk,3=GT
        reference = sample["previous_full"][15:45].copy()
        previous = reference.copy()
        valid = sample["previous_valid"].copy()
        requested = False
        if self.augmenter is not None:
            forced = getattr(self, "_planned_source_draw", None)
            draw = rng.random() if forced is None else forced
            if draw < 0.1:
                requested = True
                # Native demand feedback is bound by Trainer at consumption,
                # not by prefetched workers before the producer can finish.
                value = (
                    self.feedback.get(ep, t0, sample)
                    if self.feedback is not None
                    and not getattr(self.feedback, "exact_demand", False)
                    else None
                )
                if value is not None:
                    previous, valid = value
                    reference = previous.copy()
                    source = 0
            elif draw < 0.2:
                source = 1
                valid[:] = False
            elif draw < 0.7:
                source = 2
                key = (
                    f"{CONTRACT.version}:{self.epoch.value}:"
                    f"{self.rows[ep].get('seed', ep)}:{t0 - 0.3:.7f}"
                )
                seed = int.from_bytes(
                    hashlib.blake2b(key.encode(), digest_size=8).digest(), "little"
                )
                previous = previous_random_walk(
                    sample["previous_full"], np.random.default_rng(seed)
                )
        previous[~valid] = 0
        reference[~valid] = 0
        vlm.update(
            camera_previous=previous,
            camera_previous_reference=reference,
            camera_previous_valid=valid.astype(np.float32),
            camera_previous_source=np.int64(source),
            camera_feedback_requested=np.float32(requested),
            camera_feedback_query_index=np.int64(index),
            camera_feedback_gt_valid=sample["previous_valid"].astype(np.float32),
            camera_action_offset=np.asarray(
                self.normalizer.statistics["action"]["offset"], np.float32
            ),
            camera_action_scale=np.asarray(
                self.normalizer.statistics["action"]["scale"], np.float32
            ),
            camera_anchor_position=sample["anchor_position"],
            camera_anchor_quaternion=sample["anchor_quaternion"],
        )
        if getattr(self, "loss_scales", None) is not None:
            vlm.update(
                camera_loss_scales=self.loss_scales.temporal,
                camera_rotation_loss_scale=self.loss_scales.rotation,
            )
        return vlm


def initialize_camera_spatial(model, *, calibration_sha256, normalization_sha256):
    """Explicit new ABI, retaining native DiT and compatible Spatial weights.

    No old optimizer/statistics are resumed across this camera/history change.
    """
    import torch

    from g1_camera_spatial.objective import CameraSpatialActionHead

    config, old = model.config, model.action_head
    config.use_g1_camera_spatial_head = True
    config.g1_camera_spatial_contract = CONTRACT.to_dict()
    config.g1_camera_spatial_calibration_sha256 = calibration_sha256
    config.g1_camera_spatial_normalization_sha256 = normalization_sha256
    config.max_state_dim, config.state_history_length = 85, CONTRACT.state_frames
    config.max_action_dim, config.action_horizon = 62, 45
    config.num_inference_timesteps = 4
    config.use_g1_spatial_ref_head = config.use_g1_spatial_receding_v2_head = True
    config.g1_spatial_condition_dim = 85
    config.g1_spatial_action_groups = dict(
        future_heading_xy_world_z_key_pos=18, future_heading_key_rot=24, extra_control_target=20
    )
    config.g1_spatial_action_group_order = [
        "future_heading_xy_world_z_key_pos",
        "future_heading_key_rot",
        "extra_control_target",
    ]
    config.g1_spatial_previous_chunk_conditioning = True
    config.g1_spatial_previous_chunk_horizon = 30
    config.g1_spatial_previous_chunk_abi = "camera_overlap30_absolute_v1"
    config.g1_spatial_absolute_previous40 = config.g1_spatial_residual_previous40 = False
    config.g1_spatial_rtc_enabled = config.g1_spatial_rtc_action_prior = False
    config.g1_spatial_previous_noise_anchor = config.g1_spatial_self_forcing_anchor = False
    config.g1_spatial_visual_history_frames = CONTRACT.image_frames
    config.g1_spatial_state_noise = {}
    config.g1_spatial_unified_temporal_max_total_fraction = 0.15
    config.g1_camera_loss_recipe = (
        "camera-pairs-identity-continuous-flow-blended-reference15-temporal15-v5"
    )
    config.g1_spatial_rotation_flow_reference = "identity"
    config.state_dropout_prob = 0.0  # Explicit previous dropout only in this recipe.
    head = CameraSpatialActionHead(config).to(device=old.device, dtype=torch.float32)
    prior = old.state_dict()
    compatible = {
        k: v
        for k, v in prior.items()
        if k in head.state_dict() and head.state_dict()[k].shape == v.shape
    }
    head.load_state_dict(compatible, strict=False)
    # Extend the learned state-time embedding by actual physical offsets; do
    # not stretch0.8s to1.2s and silently relabel the original times.
    if getattr(old, "g1_spatial_conditioner", None) is not None:
        old_time = old.g1_spatial_conditioner.time_embedding.detach().float().cpu().numpy()
        if old_time.shape[1] == 3:
            new_times = np.arange(-12, 1) * 0.1
            values = np.stack([np.interp(new_times, [-0.8, -0.4, 0], v) for v in old_time[0].T], -1)
            head.g1_spatial_conditioner.time_embedding.data.copy_(
                torch.as_tensor(values[None], device=head.device)
            )
    head.state_encoder.requires_grad_(False)
    model.action_head = head
    return dict(
        contract=CONTRACT.to_dict(),
        copied_compatible_tensors=len(compatible),
        optimizer="fresh required",
        calibration_sha256=calibration_sha256,
        original_dit_retained=True,
        spatial_decoder_retained=True,
    )
