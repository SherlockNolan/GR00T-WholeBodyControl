"""Fail-closed camera/checkpoint contracts and actual native 45->10 transport."""

import copy
import json
import os
import sys
import time
from concurrent.futures import Future
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from g1_workhorse.geometry import CONTRACT
from g1_workhorse.runtime import WorldChunk
from prepare_runtime import prepare
from workhorse_contract import create_manifest, sha, validate_camera_profiles, validate_checkpoint

HERE = Path(__file__).resolve().parent


def test_physical_eyes_extrinsics_intrinsics_crop():
    profiles = {
        f"ego_{eye}": json.loads((HERE / f"calibration/camera_{eye}_outer320.json").read_text())
        for eye in ("left", "right")
    }
    validate_camera_profiles(HERE / "calibration", profiles)
    bad = copy.deepcopy(profiles)
    bad["ego_left"]["position_m"][0] += 0.01
    with pytest.raises(ValueError, match="extrinsics"):
        validate_camera_profiles(HERE / "calibration", bad)
    bad = copy.deepcopy(profiles)
    bad["ego_right"]["intrinsics"]["fx"] += 2
    with pytest.raises(ValueError, match="intrinsics"):
        validate_camera_profiles(HERE / "calibration", bad)
    bad = copy.deepcopy(profiles)
    bad["ego_left"]["crop_xywh"][0] = 280
    with pytest.raises(ValueError, match="crop"):
        validate_camera_profiles(HERE / "calibration", bad)


def test_unsharded_contract_and_same_size_tamper(tmp_path):
    from g1_workhorse.dataset import WorkhorseNormalizer

    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "camera_parameters.json").write_bytes(
        (HERE / "calibration/camera_parameters.json").read_bytes()
    )
    statistics = dict(
        contract=CONTRACT.to_dict(),
        state=dict(offset=[0.0] * 78, scale=[1.0] * 78),
        action=dict(offset=[0.0] * 74, scale=[1.0] * 74),
    )
    normalizer = WorkhorseNormalizer(statistics)
    (checkpoint / "workhorse_normalization.json").write_text(json.dumps(statistics))
    config = json.loads((HERE / "head_config.json").read_text())
    config.update(
        g1_workhorse_calibration_sha256=sha(checkpoint / "camera_parameters.json"),
        g1_workhorse_normalization_sha256=normalizer.fingerprint(),
    )
    (checkpoint / "config.json").write_text(json.dumps(config))
    weights = checkpoint / "model.safetensors"
    save_file({"test": torch.zeros(4)}, str(weights))
    lowlevel = tmp_path / "lowlevel.onnx"
    lowlevel.write_bytes(b"fixture")
    manifest = create_manifest(checkpoint, lowlevel, tmp_path / "manifest.json")
    validate_checkpoint(checkpoint, manifest)
    original = weights.read_bytes()
    weights.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="artifact changed"):
        validate_checkpoint(checkpoint, manifest)


def test_private_runtime_overlay_preserves_base(tmp_path):
    base = tmp_path / "base"
    (base / "humanoidverse").mkdir(parents=True)
    (base / "untouched.txt").write_text("owner")
    target = prepare(base, tmp_path / "private")
    assert (base / "untouched.txt").read_text() == "owner"
    assert (target / "untouched.txt").is_symlink()
    assert (
        "workhorse_factory"
        in (
            target / "humanoidverse/deploy_gripper/groot_spatial_vla_receding_v2_control.py"
        ).read_text()
    )
    assert prepare(base, target) == target


def test_native_controller_skips_elapsed_ticks():
    base = os.environ.get("G1_TEST_ROBOT_BASE")
    if not base:
        pytest.skip("Set G1_TEST_ROBOT_BASE to the installed complete robot checkout")
    # Only prevent eager unrelated simulator imports in this CPU integration test.
    # All loaded tracker/control functions are the actual pinned runtime source.
    for name, subdir in [
        ("humanoidverse", ""),
        ("humanoidverse.deploy_gripper", "deploy_gripper"),
        ("humanoidverse.utils", "utils"),
    ]:
        module = ModuleType(name)
        module.__path__ = [
            str(HERE / "runtime_overlay/humanoidverse" / subdir),
            str(Path(base) / "humanoidverse" / subdir),
        ]
        sys.modules[name] = module
    from humanoidverse.deploy_gripper.groot_spatial_vla_receding_v2_control import (
        WorldTimeTrajectoryBuffer,
    )

    from workhorse_controller import WorkhorseController

    positions = np.zeros((45, 6, 3))
    positions[:, :, 0] = np.arange(45)[:, None] * 0.001
    positions[:, :, 2] = 0.8
    chunk = WorldChunk(
        observation_time=0.0,
        times=np.arange(45) * 0.02,
        positions=positions,
        quaternions=np.broadcast_to([0.0, 0.0, 0.0, 1.0], (45, 6, 4)).copy(),
        controls=np.zeros((45, 20)),
    )
    controller = WorkhorseController.__new__(WorkhorseController)
    controller.buffer = WorldTimeTrajectoryBuffer(blend_steps=0)
    controller.prediction_records = []
    controller.pending = Future()
    controller.pending.set_result(
        (
            {
                name: getattr(chunk, name)
                for name in ("observation_time", "times", "positions", "quaternions", "controls")
            },
            {},
        )
    )
    controller.request = dict(id=0, step=0, wall=time.monotonic())
    controller._collect_query(SimpleNamespace(), 15)
    window = controller.buffer.sample(15 + np.arange(10))
    assert not window.padded.any()
    np.testing.assert_allclose(window.world_key_pos, chunk.positions[15:25], atol=1e-6)


def test_persistent_scaler_identical_pixels(monkeypatch):
    import importlib.util
    import shutil

    if not shutil.which("ffmpeg"):
        pytest.skip("Native FFmpeg is required for pixel parity")
    from persistent_rgb_scale import close, preprocess_rgb

    path = HERE / "runtime_overlay/humanoidverse/deploy_gripper/real_deploy_camera.py"
    spec = importlib.util.spec_from_file_location("native_camera_parity", path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    monkeypatch.delenv("G1_EVAL_PERSISTENT_CAMERA_SCALE", raising=False)
    rng = np.random.default_rng(20261104)
    try:
        for eye in ("left", "right"):
            profile = native.load_profile(HERE / f"calibration/camera_{eye}_outer320.json")
            for _ in range(3):
                frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
                np.testing.assert_array_equal(
                    preprocess_rgb(frame, profile), native.preprocess_rgb(frame, profile)
                )
    finally:
        close()
