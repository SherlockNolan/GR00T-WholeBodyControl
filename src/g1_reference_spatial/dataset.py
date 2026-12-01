"""Reuse the proven dense RGBD loader with a distinct camera-Spatial contract."""

import hashlib
import json
import multiprocessing

import numpy as np

from g1_reference_spatial.augmentation import WorkhorseAugmentationConfig
from g1_reference_spatial.geometry import CONTRACT, build_sample
from g1_reference_spatial.history_dataset import WorkhorseDataset

from .augmentation_ref import ReferenceHistoryAugmenter as CameraSpatialAugmenter
from .profile import MODEL_PREVIOUS_FRACTION


class CameraSpatialNormalizer:
    def __init__(self, statistics):
        if statistics["contract"] != CONTRACT.to_dict():
            raise ValueError("Use matching camera-heading62/history10 statistics")
        self.statistics = statistics
        for key, dim in (("state", 62), ("action", 62)):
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
            key: [0, np.zeros(dim), np.zeros(dim)] for key, dim in (("state", 62), ("action", 62))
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
        from .history_walk_profile import configure_history_walk

        config = configure_history_walk(config)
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
        return super().__getitem__(index)

    def condition_features(self, vlm, sample, index):
        ep, t0 = self.index[index]
        rng = self._rng() if self.augmenter is not None else np.random.default_rng(0)
        source = 3  # 0=model,1=dropout,2=random walk,3=GT
        reference = sample["previous_full"][15:45].copy()
        previous = reference.copy()
        valid = sample["previous_valid"].copy()
        requested = False
        forced = getattr(self, "_planned_source_draw", None)
        draw = rng.random() if forced is None else forced
        requested = bool(
            self.augmenter is not None and draw < MODEL_PREVIOUS_FRACTION and valid.any()
        )
        # Model feedback is bound at actual optimizer consumption, where its
        # matching reference anchor transports the WHOLE observation and labels.
        previous[~valid] = 0
        reference[~valid] = 0
        meta = getattr(self, "last_augmentation_metadata", {}) if self.augmenter is not None else {}
        applied = float(meta.get("drift_applied", False))
        vlm.update(
            camera_augmentation_applied=np.float32(applied),
            camera_augmentation_state_walk=np.float32(applied),
            camera_augmentation_image_walk=np.float32(meta.get("image_random_walk_applied", False)),
            camera_augmentation_attempts=np.float32(meta.get("drift_draw_attempts", 0)),
            camera_augmentation_border=np.float32(meta.get("maximum_border_fraction", 0)),
            camera_augmentation_invalid=np.float32(meta.get("maximum_hole_fraction", 0)),
            camera_augmentation_translation_sq=np.float32(
                applied * meta.get("history_translation_endpoint_m", 0) ** 2
            ),
            camera_augmentation_rotation_sq=np.float32(
                applied * meta.get("history_rotation_endpoint_deg", 0) ** 2
            ),
        )
        vlm.update(
            g1_spatial_trajectory_origin_time_s=np.float32(t0),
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
        vlm.update(
            camera_base_state=vlm["state"].copy(),
            camera_base_action=vlm["action"].copy(),
            camera_gt_previous=reference.copy(),
            camera_base_anchor_position=sample["anchor_position"].copy(),
            camera_base_anchor_quaternion=sample["anchor_quaternion"].copy(),
        )
        return vlm


def initialize_camera_spatial(model, *, calibration_sha256, normalization_sha256):
    """Explicit new ABI, retaining native DiT and compatible Spatial weights.

    No old optimizer/statistics are resumed across this camera/history change.
    """
    import torch

    config, old = model.config, model.action_head
    config.use_g1_reference_spatial_head = True
    config.use_g1_camera_spatial_head = False
    config.use_g1_workhorse_head = False
    config.g1_reference_spatial_contract = CONTRACT.to_dict()
    config.g1_reference_spatial_calibration_sha256 = calibration_sha256
    config.g1_reference_spatial_normalization_sha256 = normalization_sha256
    config.max_state_dim, config.state_history_length = 62, CONTRACT.state_frames
    config.max_action_dim, config.action_horizon = 62, 45
    config.num_inference_timesteps = 4
    config.use_g1_spatial_ref_head = config.use_g1_spatial_receding_v2_head = True
    config.g1_spatial_condition_dim = 62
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
    config.g1_spatial_previous_chunk_noise_probability = 0.0
    config.g1_spatial_previous_chunk_dropout_prob = 0.0
    config.g1_reference_spatial_previous_model_fraction = MODEL_PREVIOUS_FRACTION
    config.g1_spatial_previous_chunk_abi = "camera_overlap30_absolute_v1"
    config.g1_spatial_absolute_previous40 = config.g1_spatial_residual_previous40 = False
    config.g1_spatial_rtc_enabled = config.g1_spatial_rtc_action_prior = False
    config.g1_spatial_previous_noise_anchor = config.g1_spatial_self_forcing_anchor = False
    config.g1_spatial_visual_history_frames = CONTRACT.image_frames
    config.g1_spatial_state_noise = {}
    config.g1_spatial_query_anchor_source = "measured_left_camera_ground_xy_heading"
    config.g1_spatial_state_body_joint_angles = False
    config.g1_spatial_unified_temporal_max_total_fraction = 0.20
    config.g1_camera_loss_recipe = "rtc15-single-blend-pose-derivatives-v1"
    config.g1_spatial_rotation_flow_reference = "identity"
    config.state_dropout_prob = (
        0.2  # Retain old Spatial measured-state dropout; previous is never dropped.
    )
    native_profile = json.loads(
        (__import__("pathlib").Path(__file__).resolve().with_name("rtc_native_config.json")).read_text()
    )
    for key, value in native_profile.items():
        if key.startswith("g1_spatial_") or key in ("state_dropout_prob",):
            setattr(config, key, value)
    config.g1_camera_loss_recipe = "rtc15-single-blend-pose-derivatives-v1"
    config.max_state_dim, config.state_history_length, config.action_horizon = 62, 10, 45
    from .head_factory import create_shared_action_head
    from .trajectory_supervision import configure_supervision

    configure_supervision(config)
    head = create_shared_action_head(config).to(device=old.device, dtype=torch.float32)
    prior = old.state_dict()
    compatible = {
        k: v
        for k, v in prior.items()
        if k in head.state_dict() and head.state_dict()[k].shape == v.shape
    }
    head.load_state_dict(compatible, strict=False)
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
