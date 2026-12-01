"""Dense recorded observations -> the exact same camera contract used online.

Manifest format and native-export instructions are documented in
examples/G1Spatial/workhorse/README.md. Sparse legacy previous40 payloads are
intentionally rejected instead of silently inventing missing observations.
"""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from g1_reference_spatial.history_geometry import (
    CONTRACT,
    FINGER_STATE_NOISE_STD_RAD,
    WRIST_STATE_NOISE_STD_RAD,
    build_sample,
    image_indices,
)


class WorkhorseNormalizer:
    def __init__(self, statistics):
        if statistics["contract"] != CONTRACT.to_dict():
            raise ValueError("Normalization belongs to a different action/state contract")
        self.statistics = statistics
        for key, dim in (("state", 78), ("action", 74)):
            offset, scale = (
                np.asarray(statistics[key][k], np.float32) for k in ("offset", "scale")
            )
            if offset.shape != (dim,) or scale.shape != (dim,) or (scale <= 0).any():
                raise ValueError("Invalid Workhorse normalization")
            if not np.isfinite(offset).all() or not np.isfinite(scale).all():
                raise ValueError("Non-finite normalization")

    def normalize(self, key, value):
        stats = self.statistics[key]
        return ((np.asarray(value) - stats["offset"]) / stats["scale"]).astype(np.float32)

    def denormalize(self, key, value):
        stats = self.statistics[key]
        return (np.asarray(value) * stats["scale"] + stats["offset"]).astype(np.float32)

    def fingerprint(self):
        payload = json.dumps(self.statistics, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def validate_joint_noise_scales(self, wrist_std, finger_std):
        """Reject new sensing noise with an incompatible old fitted normalizer.

        Existing checkpoints retain their exact statistics/hash. Refitting only
        the JSON underneath an old state encoder is not a valid model migration.
        """
        sigma = np.repeat([wrist_std, finger_std], [6, 14])
        scale = np.asarray(self.statistics["state"]["scale"])[58:]
        bad = np.flatnonzero(scale + 1e-12 < sigma)
        if len(bad):
            raise ValueError(
                "Joint measurement noise exceeds state normalization scale at dimensions "
                f"{(bad + 58).tolist()}. Prepare fresh noise-aware statistics; do not overwrite "
                "an existing checkpoint's normalization."
            )

    def joint_state_diagnostics(self, state, *, warning_z=8.0):
        """Read-only deployment telemetry, in the same units as model inputs."""
        value = np.asarray(state)
        if value.shape[-1] != 78 or not np.isfinite(value).all():
            raise ValueError("Expected finite measured state78 for joint diagnostics")
        scale = np.asarray(self.statistics["state"]["scale"])[58:]
        offset = np.asarray(self.statistics["state"]["offset"])[58:]
        z = np.abs((value[..., 58:] - offset) / scale).reshape(-1, 20)
        maximum = z.max(axis=0)
        return dict(
            maximum_abs_normalized=float(maximum.max()),
            outlier_state_dimensions=(np.flatnonzero(maximum > warning_z) + 58).tolist(),
            small_scale_state_dimensions=(
                np.flatnonzero(
                    scale
                    < np.repeat([WRIST_STATE_NOISE_STD_RAD, FINGER_STATE_NOISE_STD_RAD], [6, 14])
                )
                + 58
            ).tolist(),
        )

    @classmethod
    def fit(
        cls,
        samples,
        *,
        wrist_state_scale_floor_rad=WRIST_STATE_NOISE_STD_RAD,
        finger_state_scale_floor_rad=FINGER_STATE_NOISE_STD_RAD,
    ):
        floors = np.repeat([wrist_state_scale_floor_rad, finger_state_scale_floor_rad], [6, 14])
        if not np.isfinite(floors).all() or (floors <= 0).any():
            raise ValueError("State joint scale floors must be finite positive radians")
        moments = {
            key: [0, np.zeros(dim), np.zeros(dim)] for key, dim in (("state", 78), ("action", 74))
        }
        for sample in samples:
            for key, (n, mean, m2) in moments.items():
                values = np.asarray(sample[key], np.float64)
                if key == "state":
                    values = values[sample["state_valid"]]
                if not len(values):
                    continue
                batch_mean = values.mean(0)
                delta, count = batch_mean - mean, len(values)
                moments[key] = [
                    n + count,
                    mean + delta * count / (n + count),
                    m2 + ((values - batch_mean) ** 2).sum(0) + delta**2 * n * count / (n + count),
                ]
        stats = {
            "contract": CONTRACT.to_dict(),
            "state_joint_normalization": {
                "version": "physical-joint-scale-floor-v1",
                "wrist_floor_rad": float(wrist_state_scale_floor_rad),
                "finger_floor_rad": float(finger_state_scale_floor_rad),
                "indices": [58, 78],
                "rule": "max(clean_data_std, physical_measurement_noise_std)",
            },
        }
        for key, (n, mean, m2) in moments.items():
            if n < 2:
                raise ValueError("Insufficient genuine training observations for normalization")
            data_std = np.sqrt(m2 / n)
            scale = np.where(data_std > 1e-5, data_std, 1.0)
            if key == "state":
                # Includes exactly constant measured joints. The legacy1e-5
                # branch created an abrupt1.0 ->1e-5 input-scale discontinuity.
                scale[58:] = np.maximum(data_std[58:], floors)
            # Rotation6d and projected gravity retain geometric unit scale.
            geometric = slice(18, 57 if key == "state" else 54)
            mean[geometric], scale[geometric] = 0.0, 1.0
            stats[key] = {
                "offset": mean.tolist(),
                "scale": scale.tolist(),
                "data_std": data_std.tolist(),
                "count": n,
            }
        return cls(stats)


class WorkhorseDataset(Dataset):
    contract = CONTRACT
    build_geometry_sample = staticmethod(build_sample)

    def __init__(self, manifest_path, *, calibration_sha256, processor=None, normalizer=None):
        self.manifest_path = Path(manifest_path).resolve()
        self.root = self.manifest_path.parent
        self.calibration_sha256 = calibration_sha256
        self.processor, self.normalizer = processor, normalizer
        self.augmenter = None
        self._rng_identity, self._augmentation_rng = None, None
        self.last_augmentation_metadata = None
        rows = [
            json.loads(line) for line in self.manifest_path.read_text().splitlines() if line.strip()
        ]
        self.rows = rows
        layouts = {tuple(sorted(row["images"])) for row in rows}
        if len(layouts) != 1 or next(iter(layouts)) not in (("mono",), ("left", "right")):
            raise ValueError("Need a uniform actual mono or calibrated stereo layout")
        self.camera_names = next(iter(layouts))
        self.index = []
        for i, row in enumerate(rows):
            if (
                row.get("contract") != self.contract.version
                or row.get("calibration_sha256") != calibration_sha256
            ):
                raise ValueError("Dataset contract/calibration differs from deployment")
            if not row.get("language", "").strip():
                raise ValueError("Each episode needs the intended task language")
            if row.get("crop_profile") != (
                "recorded_mono320_v1"
                if self.camera_names == ("mono",)
                else "stereo_outer_square_v1"
            ):
                raise ValueError("Dataset must pin the existing calibrated outer-stereo crop")
            for eye in self.camera_names:
                if row["images"][eye].get("physical_eye") != eye:
                    raise ValueError(
                        "Explicit physical eye mapping is required; historical filenames are ambiguous"
                    )
            for t0 in row["query_times"]:
                self.index.append((i, float(t0)))
        if not self.index:
            raise ValueError("No Workhorse training queries")

    @lru_cache(maxsize=8)
    def episode(self, i):
        with np.load(self.root / self.rows[i]["dense_npz"], allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    @lru_cache(maxsize=32)
    def prepared_geometry(self, i):
        """Read-only mmap: expensive measured/command geometry was prepared once."""
        spec = self.rows[i]["geometry_cache"]
        directory = self.root / spec["path"]
        record = json.loads((directory / "READY.json").read_text())
        if record["contract"] != self.contract.to_dict():
            raise ValueError("Prepared geometry uses a different time/coordinate contract")
        if record["calibration_sha256"] != self.calibration_sha256:
            raise ValueError("Prepared geometry calibration differs from the dataset")
        arrays = {
            key: np.load(directory / (key + ".npy"), mmap_mode="r", allow_pickle=False)
            for key in record["fields"]
        }
        if not np.array_equal(arrays["observation_time"], self.rows[i]["query_times"]):
            raise ValueError("Prepared geometry query times differ from the manifest")
        return arrays

    @lru_cache(maxsize=128)
    def camera_episode(self, i):
        # History RGB warping needs only the measured camera stream. Do not
        # decompress all world commands and body observations for every query.
        with np.load(self.root / self.rows[i]["dense_npz"], allow_pickle=False) as data:
            return {
                "camera_" + key: data["camera_" + key]
                for key in ("times", "positions", "quaternions")
            }

    def geometry(self, index):
        i, t0 = self.index[index]
        if "geometry_cache" in self.rows[i]:
            arrays = self.prepared_geometry(i)
            row = int(np.searchsorted(arrays["observation_time"], t0))
            if row >= len(arrays["observation_time"]) or arrays["observation_time"][row] != t0:
                raise ValueError("Query is absent from the prepared geometry")
            return {key: np.array(value[row], copy=True) for key, value in arrays.items()}
        return self.build_geometry_sample(self.episode(i), t0)

    def __len__(self):
        return len(self.index)

    def normalization_samples(self):
        """Same genuine query population, combined into per-episode reductions."""
        if not all("geometry_cache" in row for row in self.rows):
            yield from (self.geometry(i) for i in range(len(self)))
            return
        for i in range(len(self.rows)):
            arrays = self.prepared_geometry(i)
            yield dict(
                state=arrays["state"].reshape(-1, self.contract.state_dim),
                state_valid=arrays["state_valid"].reshape(-1),
                action=arrays["action"].reshape(-1, self.contract.action_dim),
            )

    def enable_augmentation(self, calibration_path, config=None):
        from g1_reference_spatial.augmentation import PART_SCHEMA, WorkhorseHistoryAugmenter
        from g1_reference_spatial.rgbd import validate_depth_source

        if (
            hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest()
            != self.calibration_sha256
        ):
            raise ValueError("History augmentation calibration differs from dataset")
        augmenter = WorkhorseHistoryAugmenter(calibration_path, config)
        if (
            augmenter.config.probability > 0
            and augmenter.config.drift_probability > 0
            and augmenter.config.image_random_walk
        ):
            for row in self.rows:
                for eye in self.camera_names:
                    spec = row["images"][eye]
                    depth, parts = spec.get("depth", {}), spec.get("parts", {})
                    validate_depth_source(self.root, depth, len(spec["timestamps"]))
                    if augmenter.config.rigid_part_reprojection:
                        if parts.get("schema") != PART_SCHEMA:
                            raise ValueError(
                                "Optional rigid-part refinement requires matching part schema"
                            )
                        path = self.root / parts.get("path", "")
                        if path.suffix != ".npy" or not path.is_file():
                            raise FileNotFoundError(f"Missing mmap RGBD auxiliary file: {path}")
        self.augmenter = augmenter

    def _rng(self):
        identity = (os.getpid(), torch.initial_seed())
        if self._rng_identity != identity:
            # Reinitialize after fork/spawn, with deterministic rank/worker seeds.
            seed = (
                torch.initial_seed()
                + self.augmenter.config.seed
                + 1000003 * int(os.environ.get("RANK", "0"))
            )
            self._augmentation_rng = np.random.default_rng(seed)
            self._rng_identity = identity
        return self._augmentation_rng

    def __getitem__(self, index):
        if self.processor is None or self.normalizer is None:
            raise ValueError(
                "Use geometry() when fitting statistics; model samples require a processor"
            )
        i, t0 = self.index[index]
        row = self.rows[i]
        sample = self.geometry(index)
        rng = self._rng() if self.augmenter is not None else None
        plan = self.augmenter.plan(rng) if self.augmenter is not None else None
        images, selected_times = [], []
        depths, labels = [], []
        for eye in self.camera_names:
            spec = row["images"][eye]
            times = np.asarray(spec["timestamps"], np.float64)
            ids, valid = image_indices(
                times, t0, frames=self.contract.image_frames, period=self.contract.image_period
            )
            if eye == self.camera_names[0] and not np.isclose(
                times[ids[-1]], t0, rtol=0, atol=1e-6
            ):
                raise ValueError("t0 must be the actual newest left image capture time")
            source = self.root / spec["path"]
            if source.suffix == ".npy":
                frames = (
                    self._producer_rgb(source)
                    if hasattr(self, "_producer_rgb")
                    else np.load(source, mmap_mode="r", allow_pickle=False)
                )
                if len(frames) != len(times):
                    raise ValueError("RGB frame count and timestamps differ")
                chosen = np.array(frames[ids], copy=True)
            else:
                from g1_reference_spatial.video import get_frames_by_indices

                chosen = get_frames_by_indices(
                    str(source), ids, decoder_kwargs={"num_ffmpeg_threads": 1}
                )
            if (
                chosen.shape != (self.contract.image_frames, 320, 320, 3)
                or chosen.dtype != np.uint8
            ):
                raise ValueError(
                    "Need the calibrated outer-cropped stereo320 RGB; no implicit crop/resize"
                )
            # Explicit bootstrap padding only before the first available image.
            # Missing later frames are rejected, not silently treated as real.
            wanted = t0 + np.arange(1 - self.contract.image_frames, 1) * self.contract.image_period
            if ((~valid) & (wanted >= times[0])).any():
                raise ValueError("RGB history has a gap/insufficient source frame rate")
            images.append(chosen)
            selected_times.append(times[ids])
            if plan is not None and plan.drift and self.augmenter.config.image_random_walk:
                from g1_reference_spatial.rgbd import read_depth

                needed = times[ids] < t0 - 1e-9
                depths.append(read_depth(self.root, spec["depth"], ids, len(times), eye, needed))
                extra_sources = []
                if self.augmenter.config.rigid_part_reprojection:
                    extra_sources.append(("parts", labels))
                for key, destination in extra_sources:
                    extra = np.load(
                        self.root / spec[key]["path"], mmap_mode="r", allow_pickle=False
                    )
                    if extra.shape != (len(times), 320, 320):
                        raise ValueError("RGBD auxiliary frames/timestamps/pixel shapes disagree")
                    # Identity-at-t0 needs no current-depth read. Keep the same
                    # four-frame tensor ABI while avoiding25% of synced RGBD IO.
                    needed = times[ids] < t0 - 1e-9
                    chosen_extra = np.full(
                        (self.contract.image_frames, 320, 320),
                        1 if key == "depth" else 0,
                        extra.dtype,
                    )
                    chosen_extra[needed] = extra[ids[needed]]
                    destination.append(chosen_extra)
        if (
            len(selected_times) == 2
            and (np.abs(selected_times[0] - selected_times[1]) > 0.02 + 1e-7).any()
        ):
            raise ValueError("Stereo exposure skew exceeds one control tick")
        images = np.stack(images, axis=1)  # temporal order, then physical L/R
        if self.augmenter is not None:
            sample, images, self.last_augmentation_metadata = self.augmenter.apply(
                sample,
                images,
                image_times=np.stack(selected_times, 1),
                episode=self.camera_episode(i),
                rng=rng,
                plan=plan,
                depth=np.stack(depths, 1) if depths else None,
                labels=np.stack(labels, 1) if labels else None,
            )
        from g1_reference_spatial.history_policy import format_vlm_history

        vlm = format_vlm_history(
            self.processor, images, row["language"], relative_times=np.stack(selected_times, 1) - t0
        )
        normalized_state = self.normalize_sample_state(sample)
        vlm.update(
            state=normalized_state,
            state_valid=sample["state_valid"],
            action=self.normalizer.normalize("action", sample["action"]),
            action_mask=np.ones((self.contract.horizon, self.contract.action_dim), np.float32),
            embodiment_id=np.int64(row.get("embodiment_id", 31)),
        )
        return self.condition_features(vlm, sample, index)

    def condition_features(self, vlm, sample, index):
        return vlm

    def normalize_sample_state(self, sample):
        normalized_state = self.normalizer.normalize("state", sample["state"])
        if "masked_links" in sample:
            for link in range(6):
                dropped = sample["masked_links"][:, link]
                normalized_state[dropped, link * 3 : link * 3 + 3] = 0
                normalized_state[dropped, 18 + link * 6 : 18 + link * 6 + 6] = 0
        return normalized_state


def initialize_workhorse_from_groot(model, *, calibration_sha256, normalization_sha256):
    """Explicit architecture migration: reuse VLM/compatible DiT, new I/O heads.

    Call on an originally loaded GR00T checkpoint BEFORE creating an optimizer.
    A legacy optimizer/resume state cannot be restored across this ABI change.
    """
    from gr00t.model.modules.g1_workhorse import G1WorkhorseActionHead

    config, previous = model.config, model.action_head
    if getattr(config, "use_g1_workhorse_head", False):
        raise ValueError("Architecture migration is not a Workhorse checkpoint resume")
    for key in (
        "use_g1_spatial_ref_head",
        "use_g1_spatial_receding_v2_head",
        "g1_spatial_previous_chunk_conditioning",
        "g1_spatial_self_forcing_anchor",
        "g1_spatial_rtc_enabled",
        "g1_spatial_absolute_previous40",
        "g1_spatial_residual_previous40",
        "g1_spatial_unified_temporal_consistency",
    ):
        setattr(config, key, False)
    config.use_g1_workhorse_head = True
    config.g1_workhorse_camera_reference = "left_optical"
    config.g1_workhorse_calibration_sha256 = calibration_sha256
    config.g1_workhorse_normalization_sha256 = normalization_sha256
    config.use_alternate_vl_dit = False
    config.g1_spatial_condition_dim = 0
    config.g1_spatial_state_measured_sixpoint_pose = False
    config.g1_spatial_state_body_joint_angles = False
    config.g1_spatial_state_pelvis_anchor_pose = False
    config.g1_spatial_previous_chunk_horizon = 0
    config.g1_spatial_previous_chunk_abi = ""
    config.g1_spatial_state_noise = {}
    config.state_dropout_prob = 0.0
    config.max_state_dim, config.state_history_length = 78, CONTRACT.state_frames
    config.max_action_dim, config.action_horizon = CONTRACT.action_dim, CONTRACT.horizon
    config.g1_spatial_visual_history_frames = 4
    config.num_inference_timesteps = 10
    head = G1WorkhorseActionHead(config).to(device=previous.device, dtype=previous.dtype)
    # Same DiT architecture/parameter names, revised context routing/masking.
    head.model.load_state_dict(previous.model.state_dict(), strict=True)
    if type(head.vlln) is type(previous.vlln):
        head.vlln.load_state_dict(previous.vlln.state_dict())
    model.action_head = head
    return {
        "backbone": "retained",
        "dit": "all parameter tensors retained",
        "new": ["camera-history encoder", "action74 encoder/decoder", "time-position embeddings"],
        "optimizer": "must initialize afresh",
        "contract": CONTRACT.to_dict(),
        "calibration_sha256": calibration_sha256,
    }
