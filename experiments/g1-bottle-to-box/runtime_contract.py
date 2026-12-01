"""Bind all three model families to exactly the deployed camera/time contract."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from g1_reference_spatial.dataset import CameraSpatialNormalizer
from g1_reference_spatial.geometry import CONTRACT


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


EXPECTED = dict(
    planner_contract=CONTRACT.version,
    action_shape=[45, 62],
    state_shape=[CONTRACT.state_frames, 62],
    image_shape=[CONTRACT.image_frames, 2, 320, 320, 3],
    reference_dt_s=0.02,
    vla_query_interval_steps=15,
    tracker_window_horizon=10,
    query_anchor_source="measured_left_camera_groundXY_optical_forward_heading",
    previous_chunk_conditioning=True,
    rtc_inference=True,
    rtc_algorithm="H45_RTC15_flow_prefix_inpainting_no_extra_previous_tokens",
    legacy_seam_blend_steps=0,
)


def validate_camera_profiles(checkpoint, profiles):
    calibration = json.loads((Path(checkpoint) / "camera_parameters.json").read_text())
    if set(profiles) != {"ego_left", "ego_right"}:
        raise ValueError("Two separately calibrated physical camera profiles required")
    for key, profile in profiles.items():
        eye = key.removeprefix("ego_")
        expected = calibration["eyes"][eye]
        transform = np.eye(4)
        transform[:3, 3] = profile["position_m"]
        quat = np.asarray(profile["quaternion_wxyz"])[[1, 2, 3, 0]]
        transform[:3, :3] = Rotation.from_quat(quat).as_matrix() @ np.diag([1, -1, -1])
        if profile["body"] != "torso_link" or not np.allclose(
            transform, expected["torso_T_optical"], atol=1e-7
        ):
            raise ValueError(f"{eye}: rendered camera and training anchor extrinsics differ")
        intrinsics = profile["intrinsics"]
        K = [
            [intrinsics["fx"], 0, intrinsics["cx"]],
            [0, intrinsics["fy"], intrinsics["cy"]],
            [0, 0, 1],
        ]
        if not np.allclose(K, expected["K_rectified_HD720"], atol=1e-6):
            raise ValueError(f"{eye}: rendered and recorded intrinsics differ")
        x = 0 if eye == "left" else 560
        if (
            profile["source_camera"] != "head_camera_" + eye
            or profile.get("video_source_crop_profile") != "stereo_outer_square_v1"
            or profile["crop_xywh"] != [x, 0, 720, 720]
            or profile["output_shape"] != [320, 320, 3]
        ):
            raise ValueError(f"{eye}: physical eye/crop/size mismatch")


def validate_manifest(manifest):
    for key, expected in EXPECTED.items():
        if manifest.get(key) != expected:
            raise ValueError(f"Runtime {key}: {manifest.get(key)!r} != {expected!r}")
    if sha(manifest["camera_calibration"]) != manifest["calibration_sha256"]:
        raise ValueError("Runtime calibration artifact changed")
    return manifest


def weight_files(checkpoint):
    root = Path(checkpoint)
    index = root / "model.safetensors.index.json"
    names = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.is_file()
        else {"model.safetensors"}
    )
    if any(Path(name).name != name for name in names):
        raise ValueError("Checkpoint shards must be local filenames")
    names |= {"config.json", "camera_parameters.json", "camera_spatial_normalization.json"}
    names |= {
        p.name
        for p in root.glob("*")
        if p.is_file() and p.suffix in (".json", ".model", ".jinja", ".txt")
    }
    if index.is_file():
        names.add(index.name)
    return sorted(names)


def create_manifest(checkpoint, lowlevel, output):
    root = Path(checkpoint).resolve()
    stats = CameraSpatialNormalizer(
        json.loads((root / "camera_spatial_normalization.json").read_text())
    )
    files = {
        name: dict(bytes=(root / name).stat().st_size, sha256=sha(root / name))
        for name in weight_files(root)
    }
    config = json.loads((root / "config.json").read_text())
    manifest = dict(
        EXPECTED,
        camera_calibration=str(root / "camera_parameters.json"),
        calibration_sha256=sha(root / "camera_parameters.json"),
        normalization_sha256=stats.fingerprint(),
        checkpoint=str(root),
        checkpoint_files=files,
        lowlevel_onnx_sha256=sha(lowlevel),
        gripper_template_version="g1_bottle_compliant_v2",
        keypoint_names=[
            "pelvis",
            "left_hand_link",
            "right_hand_link",
            "head_link",
            "left_ankle_roll_link",
            "right_ankle_roll_link",
        ],
        backbone=config.get("backbone_kind", "gr00t"),
    )
    manifest["vla_checkpoint_sha256"] = hashlib.sha256(
        json.dumps(files, sort_keys=True).encode()
    ).hexdigest()
    validate_checkpoint(root, manifest)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError("Use the existing verified runtime manifest or a fresh output")
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate_checkpoint(checkpoint, manifest):
    root = Path(checkpoint).resolve()
    validate_manifest(manifest)
    config = json.loads((root / "config.json").read_text())
    expected = dict(
        use_g1_reference_spatial_head=True,
        max_state_dim=62,
        state_history_length=CONTRACT.state_frames,
        max_action_dim=62,
        action_horizon=45,
        num_inference_timesteps=4,
        g1_spatial_rtc_enabled=True,
        g1_spatial_rtc_prefix_steps=15,
        g1_spatial_previous_chunk_horizon=30,
        g1_spatial_query_anchor_source="measured_left_camera_ground_xy_heading",
    )
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Checkpoint {key} differs from camera Spatial85: {config.get(key)!r}")
    if config.get("g1_reference_spatial_contract") != CONTRACT.to_dict():
        raise ValueError("Checkpoint camera time/previous contract mismatch")
    if config["g1_reference_spatial_calibration_sha256"] != manifest["calibration_sha256"]:
        raise ValueError("Model/runtime calibration mismatch")
    stats = CameraSpatialNormalizer(
        json.loads((root / "camera_spatial_normalization.json").read_text())
    )
    if (
        config["g1_reference_spatial_normalization_sha256"] != stats.fingerprint()
        or manifest["normalization_sha256"] != stats.fingerprint()
    ):
        raise ValueError("Model/runtime normalization mismatch")
    if stats.statistics["contract"] != CONTRACT.to_dict():
        raise ValueError("Normalization camera contract mismatch")
    if set(weight_files(root)) != set(manifest["checkpoint_files"]):
        raise ValueError("Incomplete runtime checkpoint manifest")
    for name, record in manifest["checkpoint_files"].items():
        path = root / name
        if path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
            raise ValueError("Checkpoint artifact changed: " + name)
    return config


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--lowlevel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    create_manifest(args.checkpoint, args.lowlevel, args.output)
