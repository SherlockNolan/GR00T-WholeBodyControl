"""Matched camera/runtime manifest and physics overlay preflights."""

import copy
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from g1_camera_spatial.geometry import CONTRACT
from prepare_runtime import prepare
from runtime_contract import create_manifest, sha, validate_camera_profiles, validate_checkpoint

HERE = Path(__file__).parent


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
    from g1_camera_spatial.dataset import CameraSpatialNormalizer

    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "camera_parameters.json").write_bytes(
        (HERE / "calibration/camera_parameters.json").read_bytes()
    )
    statistics = dict(
        contract=CONTRACT.to_dict(),
        state=dict(offset=[0.0] * 85, scale=[1.0] * 85),
        action=dict(offset=[0.0] * 62, scale=[1.0] * 62),
    )
    normalizer = CameraSpatialNormalizer(statistics)
    (checkpoint / "camera_spatial_normalization.json").write_text(json.dumps(statistics))
    config = dict(
        use_g1_camera_spatial_head=True,
        max_state_dim=85,
        state_history_length=CONTRACT.state_frames,
        max_action_dim=62,
        action_horizon=45,
        num_inference_timesteps=4,
        g1_camera_spatial_contract=CONTRACT.to_dict(),
    )
    config.update(
        g1_camera_spatial_calibration_sha256=sha(checkpoint / "camera_parameters.json"),
        g1_camera_spatial_normalization_sha256=normalizer.fingerprint(),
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
        "camera_factory"
        in (
            target / "humanoidverse/deploy_gripper/groot_spatial_vla_receding_v2_control.py"
        ).read_text()
    )
    assert prepare(base, target) == target
