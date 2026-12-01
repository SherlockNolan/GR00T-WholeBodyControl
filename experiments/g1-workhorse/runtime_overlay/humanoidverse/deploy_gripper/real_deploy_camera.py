"""Explicit camera geometry contract for real_deploy evaluation.

Camera poses are LOCAL to the named MuJoCo body, in MuJoCo optical convention
(look along -Z, +Y up), with wxyz quaternion. Isaac/USD poses MUST be converted
to that convention by the calibration exporter, not copied or guessed here.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# Exact spatial subsection of authoritative encode_query_video's FFmpeg filter.
TRAINING_SPATIAL_FILTER = "crop=720:720:280:0,scale=320:320:flags=lanczos"


def load_profile(path):
    path = Path(path).resolve()
    profile = json.loads(path.read_text())
    if profile.get("schema") not in (
        "real_deploy_isaac_right_camera_v1",
        "real_deploy_camera_intrinsics_v2",
        "real_deploy_camera_intrinsics_v3",
    ):
        raise ValueError("Unsupported real_deploy camera schema")
    if profile.get("source_camera") not in ("head_camera_left", "head_camera_right"):
        raise ValueError("Camera must select a named head stereo eye")
    if (
        profile["schema"] == "real_deploy_isaac_right_camera_v1"
        and profile["source_camera"] != "head_camera_right"
    ):
        raise ValueError("Legacy right-camera schema cannot describe the left eye")
    expected = {
        "source_shape": [720, 1280, 3],
        "crop_xywh": [280, 0, 720, 720],
        "output_shape": [320, 320, 3],
        "resize": "ffmpeg_lanczos",
        "optical_convention": "mujoco_minus_z_y_up",
    }
    if profile["schema"] == "real_deploy_camera_intrinsics_v3":
        # Explicit wide contract; legacy square contracts remain unchanged.
        expected.update(crop_xywh=[0, 0, 1280, 720], output_shape=[180, 320, 3])
    if profile.get("video_source_crop_profile") is not None:
        if profile["video_source_crop_profile"] != "stereo_outer_square_v1":
            raise ValueError("Unknown opt-in source crop profile")
        x = 0 if profile["source_camera"] == "head_camera_left" else 560
        expected.update(crop_xywh=[x, 0, 720, 720], output_shape=[320, 320, 3])
    for key, value in expected.items():
        if profile.get(key) != value:
            raise ValueError(f"Camera contract {key}: expected {value!r}, got {profile.get(key)!r}")
    calibration = profile.get("calibration_source")
    if not calibration:
        raise ValueError(
            "Missing original training camera calibration_source; no guessed camera allowed"
        )
    source = Path(calibration)
    if not source.is_absolute():
        source = path.parent / source
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != profile.get("calibration_sha256"):
        raise ValueError("Original camera calibration SHA256 mismatch")
    for key, size in (("position_m", 3), ("quaternion_wxyz", 4)):
        array = np.asarray(profile.get(key), dtype=float)
        if array.shape != (size,) or not np.isfinite(array).all():
            raise ValueError(f"Camera {key} must contain {size} finite values")
    if abs(np.linalg.norm(profile["quaternion_wxyz"]) - 1) > 1e-5:
        raise ValueError("Camera quaternion must be normalized")
    if not isinstance(profile.get("body"), str) or not profile["body"]:
        raise ValueError("Camera must name its calibrated robot attachment body")
    if profile["schema"] in (
        "real_deploy_camera_intrinsics_v2",
        "real_deploy_camera_intrinsics_v3",
    ):
        intrinsics = profile.get("intrinsics", {})
        if (
            intrinsics.get("resolution") != [1280, 720]
            or intrinsics.get("image_space") != "rectified"
        ):
            raise ValueError("Intrinsics must be for rectified HD720 (1280x720)")
        values = np.asarray([intrinsics.get(key) for key in ("fx", "fy", "cx", "cy")], dtype=float)
        if not np.isfinite(values).all() or np.any(values[:2] <= 0):
            raise ValueError("Intrinsics need finite fx/fy/cx/cy with positive focal lengths")
        if profile.get("intrinsics_quality") not in (
            "manufacturer_resolution_nominal",
            "device_rectified_calibration",
        ):
            raise ValueError("Camera must declare nominal versus device-calibrated intrinsics")
    else:
        fovy = profile.get("fovy_deg")
        if not isinstance(fovy, (int, float)) or not np.isfinite(fovy) or not 0 < fovy < 180:
            raise ValueError("Camera fovy_deg must be in (0, 180)")
    profile["camera_name"] = "real_deploy_isaac_" + profile["source_camera"].removeprefix(
        "head_camera_"
    )
    return profile


def install_camera(source_xml, output_xml, profile, *, asset_base=None):
    """Add only a visual camera; do not change geometry, dynamics or qpos."""
    tree = ET.parse(source_xml)
    base = Path(asset_base or Path(source_xml).parent).resolve()
    compiler = tree.getroot().find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    texturedir = compiler.get("texturedir", "") if compiler is not None else ""
    for asset in tree.findall("./asset/*"):
        filename = asset.get("file")
        if filename and not Path(filename).is_absolute():
            prefix = (
                meshdir if asset.tag == "mesh" else texturedir if asset.tag == "texture" else ""
            )
            resolved = (base / prefix / filename).resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f"Original scene asset missing: {resolved}")
            asset.set("file", str(resolved))
    if compiler is not None:
        for key, value in (("meshdir", meshdir), ("texturedir", texturedir)):
            if value:
                compiler.set(key, str((base / value).resolve()))
    bodies = [body for body in tree.iter("body") if body.get("name") == profile["body"]]
    if len(bodies) != 1:
        raise ValueError(f"Expected one attachment body {profile['body']!r}, got {len(bodies)}")
    if any(camera.get("name") == profile["camera_name"] for camera in tree.iter("camera")):
        raise ValueError("Aligned camera already exists; refusing an ambiguous duplicate")
    camera = ET.SubElement(
        bodies[0],
        "camera",
        name=profile["camera_name"],
        mode="fixed",
        pos=" ".join(map(str, profile["position_m"])),
        quat=" ".join(map(str, profile["quaternion_wxyz"])),
    )
    if "intrinsics" in profile:
        k = profile["intrinsics"]
        camera.set("resolution", "1280 720")
        camera.set("sensorsize", "5.12 2.88")
        camera.set("focalpixel", f"{k['fx']} {k['fy']}")
        # OpenCV uses integer pixel centers from top left. Positive MuJoCo
        # principalpixel shifts the rendered optical center LEFT and UP.
        # Verified by rendering: (10,20) maps center639.5,359.5 to629.5,339.5.
        camera.set("principalpixel", f"{639.5 - k['cx']} {359.5 - k['cy']}")
    else:
        camera.set("fovy", str(profile["fovy_deg"]))
    tree.write(output_xml, encoding="unicode")


def processed_intrinsics(profile):
    """Pixel-center preserving crop/scale, consistent with FFmpeg resampling."""
    k = profile["intrinsics"]
    x, y, width, height = profile["crop_xywh"]
    out_h, out_w, _ = profile["output_shape"]
    sx, sy = out_w / width, out_h / height
    return dict(
        fx=k["fx"] * sx,
        fy=k["fy"] * sy,
        cx=(k["cx"] - x + 0.5) * sx - 0.5,
        cy=(k["cy"] - y + 0.5) * sy - 0.5,
        resolution=[out_w, out_h],
    )


def preprocess_rgb(frame, profile):
    import os

    if os.environ.get("G1_EVAL_PERSISTENT_CAMERA_SCALE") == "1":
        from persistent_rgb_scale import preprocess_rgb as persistent_preprocess

        return persistent_preprocess(frame, profile)
    frame = np.asarray(frame)
    if frame.dtype != np.uint8 or list(frame.shape) != profile["source_shape"]:
        raise ValueError(
            f"Expected raw RGB uint8 {profile['source_shape']}, got {frame.shape}/{frame.dtype}"
        )
    # Use the SAME scale implementation/flag as the authoritative dataset
    # preparer. This matches geometry/interpolation, not Isaac shading or the
    # historical H264/YUV420 compression artefacts.
    x, y, width, height = profile["crop_xywh"]
    out_h, out_w, channels = profile["output_shape"]
    spatial_filter = f"crop={width}:{height}:{x}:{y},scale={out_w}:{out_h}:flags=lanczos"
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-i",
            "pipe:0",
            "-vf",
            spatial_filter,
            "-filter_threads",
            "1",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        input=frame.tobytes(),
        capture_output=True,
        timeout=15,
        check=True,
    )
    if len(result.stdout) != out_w * out_h * channels:
        raise ValueError("FFmpeg returned an incomplete RGB frame")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(out_h, out_w, channels).copy()
