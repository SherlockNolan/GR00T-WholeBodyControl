# ruff: noqa: E402
"""Behavior checks for owner-authorized state-only random-walk fallback."""

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

B = Path(__file__).resolve().parent
P = B
sys.path.insert(0, str(P))
from g1_reference_spatial.augmentation import (
    AugmentationPlan,
    WorkhorseAugmentationConfig,
    WorkhorseHistoryAugmenter,
)
from g1_reference_spatial.augmentation_ref import ReferenceHistoryAugmenter
from g1_reference_spatial.dataset import CameraSpatialDataset
from g1_reference_spatial.geometry import build_sample
from g1_reference_spatial.history_walk_profile import configure_history_walk


def episode():
    t = np.arange(151) * 0.02
    p = np.zeros((151, 6, 3))
    p[..., 0] = t[:, None] * 0.1 + np.arange(6)[None] * 0.05
    p[..., 2] = 0.8
    q = np.tile([0.0, 0.0, 0.0, 1.0], (151, 6, 1))
    u = np.zeros((151, 20))
    e = {}
    for name in ["measured", "command"]:
        for k, v in [("times", t), ("positions", p), ("quaternions", q), ("controls", u)]:
            e[name + "_" + k] = v.copy()
    e.update(
        camera_times=t,
        camera_positions=np.c_[t * 0.1, np.zeros(151), np.ones(151) * 1.3],
        camera_quaternions=np.tile(Rotation.from_euler("y", 75, degrees=True).as_quat(), (151, 1)),
    )
    return e


def augmenter():
    cal = json.loads((P / "calibration/camera_parameters.json").read_text())
    cfg = configure_history_walk(WorkhorseAugmentationConfig(joint_measurement_noise_probability=0))
    return ReferenceHistoryAugmenter(WorkhorseHistoryAugmenter(cal, cfg))


def forbidden(*args, **kwargs):
    raise AssertionError("State-only mode must never read depth or reproject RGB")


@pytest.mark.parametrize("photo", [False, True])
def test_images_keep_geometry_and_state_moves_before_same_anchor(photo):
    aug = augmenter()
    aug.base._warp_images = forbidden
    e = episode()
    sample = build_sample(e, 1.0)
    rgb = np.random.default_rng(10).integers(0, 256, (3, 2, 320, 320, 3), dtype=np.uint8)
    original = rgb.copy()
    times = np.tile([0.4, 0.7, 1.0], (2, 1)).T
    a, pixels, meta = aug.apply(
        sample,
        rgb,
        image_times=times,
        episode=e,
        rng=np.random.default_rng(37),
        plan=AugmentationPlan(True, True, photo),
        depth=None,
        labels=None,
    )
    assert meta["drift_applied"] and meta["state_only_random_walk"]
    assert not meta["image_random_walk_applied"] and not meta["matched_rgbd_walk"]
    assert meta["maximum_hole_fraction"] == meta["maximum_border_fraction"] == 0
    np.testing.assert_array_equal(rgb, original)
    if not photo:
        np.testing.assert_array_equal(pixels, rgb)
    else:
        assert pixels.shape == rgb.shape and np.mean(np.abs(pixels.astype(float) - rgb)) > 0
    # GT and anchors are clean; only measured historical six poses and sensing angles move.
    for key in [
        "action",
        "previous_full",
        "anchor_position",
        "anchor_quaternion",
        "state_times",
        "state_valid",
    ]:
        np.testing.assert_array_equal(a[key], sample[key])
    assert (
        np.max(np.abs(a["history_world_positions"][:-1] - sample["history_world_positions"][:-1]))
        > 0.001
    )
    np.testing.assert_allclose(
        a["history_world_positions"][-1], sample["history_world_positions"][-1], atol=1e-7
    )
    # Quaternion sign equivalence, unit norm, no component-wise quaternion white noise.
    np.testing.assert_allclose(
        np.linalg.norm(a["history_world_quaternions"], axis=-1), 1, atol=1e-6
    )
    np.testing.assert_allclose(
        abs((a["history_world_quaternions"][-1] * sample["history_world_quaternions"][-1]).sum(-1)),
        1,
        atol=1e-6,
    )
    assert np.isfinite(a["state"]).all() and a["state"].shape == (10, 62)


def test_inactive_plan_keeps_everything_clean():
    aug = augmenter()
    sample = build_sample(episode(), 1.0)
    rgb = np.zeros((3, 2, 320, 320, 3), np.uint8)
    a, pixels, meta = aug.apply(
        sample,
        rgb,
        image_times=np.tile([0.4, 0.7, 1.0], (2, 1)).T,
        episode=episode(),
        rng=np.random.default_rng(7),
        plan=AugmentationPlan(False),
        depth=None,
    )
    np.testing.assert_array_equal(a["state"], sample["state"])
    np.testing.assert_array_equal(pixels, rgb)
    assert not meta["drift_applied"] and not meta["image_random_walk_applied"]


def test_native_loader_skips_missing_depth_and_projects_nothing(tmp_path, monkeypatch):
    import g1_reference_spatial.rgbd as depth_api

    monkeypatch.setattr(depth_api, "read_depth", forbidden)
    monkeypatch.setattr(depth_api, "validate_depth_source", forbidden)
    e = episode()
    sample = build_sample(e, 1.0)
    cal = P / "calibration/camera_parameters.json"
    calhash = __import__("hashlib").sha256(cal.read_bytes()).hexdigest()
    # Exercise __getitem__ itself with actual NPY RGB; minimal processor avoids a VLM download.
    dataset = object.__new__(CameraSpatialDataset)
    dataset.root = tmp_path
    dataset.calibration_sha256 = calhash
    dataset._rng_identity = None
    dataset._augmentation_rng = None
    dataset.rows = [dict(language="test", images={})]
    dataset.camera_names = ("left", "right")
    dataset.index = [(0, 1.0)]
    times = np.arange(0, 1.01, 0.1)
    for eye in ["left", "right"]:
        np.save(tmp_path / f"{eye}.npy", np.full((len(times), 320, 320, 3), 37, np.uint8))
        dataset.rows[0]["images"][eye] = dict(
            path=f"{eye}.npy",
            timestamps=times.tolist(),
            depth=dict(path="deliberately_missing_depth.npy"),
        )
    dataset.geometry = lambda index: {k: np.array(v, copy=True) for k, v in sample.items()}
    dataset.camera_episode = lambda ep: e
    dataset.processor = types.SimpleNamespace(
        format_workhorse_history=lambda images, *args: dict(recorded_rgb=images.copy())
    )
    dataset.normalizer = types.SimpleNamespace(
        normalize=lambda key, value: value.copy(),
        statistics={"action": {"offset": np.zeros(62), "scale": np.ones(62)}},
    )
    dataset.enable_augmentation(
        cal, WorkhorseAugmentationConfig(joint_measurement_noise_probability=0)
    )
    dataset.augmenter.base._warp_images = forbidden
    dataset.augmenter.base.plan = lambda rng: AugmentationPlan(True, True, False)
    result = dataset[0]
    np.testing.assert_array_equal(result["recorded_rgb"], 37)
    assert (
        result["camera_augmentation_image_walk"] == 0
        and result["camera_augmentation_state_walk"] == 1
    )
    assert not np.array_equal(result["state"], sample["state"])


@pytest.mark.parametrize(
    "brightness,contrast,gradient", [(1.1, 1.0, 0.0), (1.0, 1.1, 0.0), (1.0, 1.0, 0.1)]
)
def test_workhorse_photometric_components_shared_across_history(brightness, contrast, gradient):
    from dataclasses import replace

    aug = augmenter()
    cfg = replace(
        aug.config,
        brightness_range=(brightness, brightness),
        contrast_range=(contrast, contrast),
        lighting_gradient_limit=gradient,
    )
    aug.config = cfg
    aug.base.config = cfg
    aug.base._warp_images = forbidden
    rgb = np.full((3, 2, 320, 320, 3), 64, np.uint8)
    sample = build_sample(episode(), 1.0)
    _, out, meta = aug.apply(
        sample,
        rgb,
        image_times=np.tile([0.4, 0.7, 1.0], (2, 1)).T,
        episode=episode(),
        rng=np.random.default_rng(55),
        plan=AugmentationPlan(True, False, True),
        depth=None,
    )
    assert np.any(out != rgb)
    for frame in out.reshape(6, 320, 320, 3):
        np.testing.assert_array_equal(frame, out[0, 0])
    if gradient:
        assert np.ptp(out[0, 0].astype(float)) > 0
    else:
        expected = int(
            np.clip(64 * contrast * brightness + 127.5 * (1 - contrast) * brightness, 0, 255)
        )
        np.testing.assert_array_equal(out, expected)
    assert not meta["image_random_walk_applied"]
