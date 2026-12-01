"""Aligned GT depth ingestion; crop with the SAME calibrated pixel-center rule."""

from pathlib import Path

import numpy as np


def depth_scale(spec):
    convention, unit = spec.get("convention"), spec.get("unit")
    if convention == "optical_z_m":
        if unit not in (None, "m"):
            raise ValueError("optical_z_m depth cannot declare another unit")
        return 1.0
    if convention == "distance_to_image_plane":
        unit = unit or "m"
    elif convention != "optical_z":
        raise ValueError("Need optical Z depth, not camera Euclidean distance/range")
    if unit not in ("m", "mm"):
        raise ValueError("Depth units must explicitly be m or mm")
    return 1.0 if unit == "m" else 0.001


def validate_depth_source(root, spec, frames):
    depth_scale(spec)
    paths = spec.get("paths")
    if paths is not None:
        if not isinstance(paths, list) or len(paths) != frames:
            raise ValueError("Per-frame depth paths and RGB timestamps disagree")
        candidates = [Path(root) / paths[0], Path(root) / paths[-1]]
        if any(p.suffix.lower() not in (".npy", ".png") for p in candidates):
            raise ValueError("Use per-frame NPY or lossless depth PNG")
    else:
        candidates = [Path(root) / spec.get("path", "")]
        if candidates[0].suffix != ".npy":
            raise ValueError("Packed depth must be mmap NPY [frames,H,W]")
    if not all(p.is_file() for p in candidates):
        raise FileNotFoundError(f"Missing GT depth source: {candidates}")


def crop_auxiliary(frames, eye):
    frames = np.asarray(frames)
    if frames.shape[-2:] == (320, 320):
        return np.array(frames, copy=True)
    if frames.shape[-2:] != (720, 1280) or eye not in ("left", "right"):
        raise ValueError("Depth must match calibrated320 crop or native rectified HD720")
    indices = np.rint((np.arange(320) + 0.5) * 720 / 320 - 0.5).astype(np.int64)
    x = indices + (0 if eye == "left" else 560)
    # Nearest depth, never RGB Lanczos/bilinear across object depth edges.
    return np.array(frames[..., indices[:, None], x[None, :]], copy=True)


def read_depth(root, spec, ids, frames, eye, needed):
    scale = depth_scale(spec)
    result = np.ones((len(ids), 320, 320), np.float32)
    selected = np.asarray(ids)[needed]
    if not len(selected):
        return result
    if "paths" in spec:
        values = []
        for index in selected:
            path = Path(root) / spec["paths"][int(index)]
            if path.suffix.lower() == ".npy":
                value = np.load(path, mmap_mode="r", allow_pickle=False)
            else:
                import cv2

                value = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if value is None or value.dtype != np.uint16:
                    raise ValueError(f"Depth PNG must be lossless uint16: {path}")
            if value.ndim != 2:
                raise ValueError("Per-frame depth must be a single optical-Z plane")
            values.append(crop_auxiliary(value, eye))
        cropped = np.stack(values)
    else:
        values = np.load(Path(root) / spec["path"], mmap_mode="r", allow_pickle=False)
        if values.ndim != 3 or len(values) != frames:
            raise ValueError("Depth frame count and RGB timestamp count disagree")
        if values.shape[-2:] == (720, 1280):
            indices = np.rint((np.arange(320) + 0.5) * 720 / 320 - 0.5).astype(np.int64)
            x = indices + (0 if eye == "left" else 560)
            cropped = values[selected[:, None, None], indices[None, :, None], x[None, None, :]]
        else:
            cropped = crop_auxiliary(values[selected], eye)
    result[needed] = cropped.astype(np.float32) * scale
    return result
