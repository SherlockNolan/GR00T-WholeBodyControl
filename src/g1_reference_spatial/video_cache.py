"""Opt-in, immutable RGB cache before any stochastic image augmentation.

Cache construction is explicit. A training worker never decodes a full video or
writes a cache on a miss. Different ranks mmap the same uint8 file. The existing
video decoder remains the default when the environment variable is absent.
"""

import hashlib
import json
import os
import tempfile
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np


def source_signature(video_path):
    path = Path(video_path).resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
    }


@lru_cache(maxsize=1)
def torchcodec_version():
    return version("torchcodec")


def cache_paths(video_path, root, *, decoder_version=None):
    signature = source_signature(video_path)
    recipe = {
        "format": 1,
        "source": signature,
        "backend": "torchcodec",
        "backend_version": decoder_version or torchcodec_version(),
        "dimension_order": "NHWC",
        "device": "cpu",
    }
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    directory = Path(root) / key[:2]
    return directory / f"{key}.npy", directory / f"{key}.json", recipe


def _validate_frame_indices(indices, count):
    indices = np.asarray(indices)
    if (
        indices.shape != (count,)
        or indices.dtype.kind not in "iu"
        or not len(indices)
        or indices[0] < 0
        or (indices[1:] <= indices[:-1]).any()
    ):
        raise ValueError("Decoded cache requires sorted, unique source frame indices")
    return indices


def write_cache(
    video_path, root, frames, *, decoder_version=None, frame_indices=None, expected_source=None
):
    """Publish unaugmented uint8 NHWC frames in source index order."""
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("Decoded video cache requires complete uint8 NHWC RGB frames")
    array_path, meta_path, recipe = cache_paths(video_path, root, decoder_version=decoder_version)
    if expected_source is not None and recipe["source"] != expected_source:
        raise RuntimeError("Source video changed during decode")
    if frame_indices is not None:
        frame_indices = _validate_frame_indices(frame_indices, len(frames))
    array_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(Path(video_path).read_bytes()).hexdigest()
    with tempfile.NamedTemporaryFile(dir=array_path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.save(handle, frames, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    if source_signature(video_path) != recipe["source"]:
        temporary.unlink(missing_ok=True)
        raise RuntimeError("Source video changed while publishing decoded cache")
    os.replace(temporary, array_path)
    array_path.chmod(0o444)
    metadata = {
        **recipe,
        "source_sha256": digest,
        "shape": list(frames.shape),
        "dtype": str(frames.dtype),
        "array_bytes": array_path.stat().st_size,
    }
    if frame_indices is not None:
        metadata["frame_indices"] = frame_indices.tolist()
    with tempfile.NamedTemporaryFile(mode="w", dir=meta_path.parent, delete=False) as handle:
        json.dump(metadata, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, meta_path)
    return array_path, metadata


@lru_cache(maxsize=16)
def _open_array(array_path, meta_path):
    metadata = json.loads(Path(meta_path).read_text())
    if Path(array_path).stat().st_size != metadata["array_bytes"]:
        raise ValueError(f"Truncated decoded cache: {array_path}")
    frames = np.load(array_path, mmap_mode="r", allow_pickle=False)
    if list(frames.shape) != metadata["shape"] or frames.dtype != np.uint8:
        raise ValueError(f"Invalid decoded cache shape/dtype: {array_path}")
    indices = metadata.get("frame_indices")
    if indices is not None:
        indices = _validate_frame_indices(indices, len(frames))
    return frames, metadata, indices


def inspect_cached_video(video_path, root, frame_count, frame_indices):
    """Return the byte size of a prepared entry that covers the requested indices."""
    array_path, meta_path, recipe = cache_paths(video_path, root)
    try:
        frames, metadata, cached_indices = _open_array(str(array_path), str(meta_path))
        if any(metadata.get(key) != value for key, value in recipe.items()):
            return None
    except (FileNotFoundError, ValueError, KeyError, EOFError):
        return None
    if frames.shape[1:] != (320, 320, 3):
        return None
    if cached_indices is None:
        return metadata["array_bytes"] if len(frames) == frame_count else None
    if np.array_equal(frame_indices, cached_indices):
        return metadata["array_bytes"]
    return None


def read_cached_frames(video_path, indices, decoder_kwargs=None, *, decoder_version=None):
    root = os.environ.get("GROOT_DECODED_VIDEO_CACHE_ROOT", "")
    if not root:
        return None
    # Other decoder options can change pixel semantics; do not guess compatibility.
    kwargs = decoder_kwargs or {}
    compatible = (
        not (set(kwargs) - {"device", "dimension_order", "num_ffmpeg_threads"})
        and str(kwargs.get("device", "cpu")) == "cpu"
        and kwargs.get("dimension_order", "NHWC") == "NHWC"
    )
    strict = os.environ.get("GROOT_DECODED_VIDEO_CACHE_STRICT", "0") == "1"
    if not compatible:
        if strict:
            raise ValueError("Decoded RGB cache does not support these decoder options")
        return None
    array_path, meta_path, recipe = cache_paths(video_path, root, decoder_version=decoder_version)
    if not array_path.is_file() or not meta_path.is_file():
        if strict:
            raise FileNotFoundError(f"Missing or stale decoded video cache: {video_path}")
        return None
    frames, metadata, cached_indices = _open_array(str(array_path), str(meta_path))
    if any(metadata.get(key) != value for key, value in recipe.items()):
        raise ValueError(f"Decoded cache identity mismatch: {video_path}")
    indices = np.asarray(indices)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
        raise ValueError("Frame indices must be a 1D integer sequence")
    # Advanced indexing returns independent, writable pixels. Augmentations must
    # never mutate the shared mmap (including duplicated history frames).
    indices = indices.astype(np.int64, copy=False)
    if cached_indices is not None:
        positions = np.searchsorted(cached_indices, indices)
        if (positions >= len(cached_indices)).any() or (cached_indices[positions] != indices).any():
            if strict:
                raise IndexError(f"Decoded RGB cache does not cover frame request: {video_path}")
            return None
        indices = positions
    return np.asarray(frames[indices])
