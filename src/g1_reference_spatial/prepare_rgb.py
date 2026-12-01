"""Prepare the unaugmented RGB frames used by Ravenna's training manifest."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from g1_reference_spatial.feedback import save_json
from g1_reference_spatial.geometry import CONTRACT
from g1_reference_spatial.history_geometry import image_indices
from g1_reference_spatial.video import _build_decoder
from g1_reference_spatial.video_cache import (
    inspect_cached_video,
    source_signature,
    torchcodec_version,
    write_cache,
)


def video_jobs(manifest, rows):
    jobs = {}
    for row in rows:
        spec = row["images"]["mono"]
        path = (manifest.parent / spec["path"]).resolve()
        if path.suffix == ".npy":
            continue
        times = np.asarray(spec["timestamps"], np.float64)
        queries = np.asarray(row["query_times"], np.float64)
        ids, valid = image_indices(
            times, queries, frames=CONTRACT.image_frames, period=CONTRACT.image_period
        )
        wanted = queries[:, None] + np.arange(1 - CONTRACT.image_frames, 1) * CONTRACT.image_period
        if not len(queries) or ((~valid) & (wanted >= times[0])).any():
            raise ValueError(f"Missing training RGB history in {path}")
        indices = np.unique(ids)
        previous = jobs.get(path)
        if previous is not None:
            frame_count, previous_indices = previous
            if frame_count != len(times):
                raise ValueError(f"Conflicting training RGB frame counts in {path}")
            indices = np.union1d(previous_indices, indices)
        jobs[path] = len(times), indices
    return [(path, count, indices) for path, (count, indices) in jobs.items()]


def prepare_video(job, *, cache_dir):
    video, frame_count, indices = job
    cached_bytes = inspect_cached_video(video, cache_dir, frame_count, indices)
    if cached_bytes is not None:
        return cached_bytes, True
    signature = source_signature(video)
    decoder = _build_decoder(str(video), {"num_ffmpeg_threads": 1})
    if len(decoder) != frame_count:
        raise ValueError(f"RGB frame count differs from the manifest in {video}")
    frames = decoder.get_frames_at(indices=indices).data.numpy()
    if frames.shape != (len(indices), 320, 320, 3) or frames.dtype != np.uint8:
        raise ValueError(f"Expected native 320x320 uint8 RGB in {video}")
    _, metadata = write_cache(
        video, cache_dir, frames, frame_indices=indices, expected_source=signature
    )
    return metadata["array_bytes"], False


def build_cache(manifest, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = manifest.read_bytes()
        manifest_sha256 = hashlib.sha256(source).hexdigest()
        version = torchcodec_version()
        generation = hashlib.sha256(
            f"1:{manifest}:{manifest_sha256}:{version}:{CONTRACT.version}".encode()
        ).hexdigest()
        cache_dir = output / generation
        cache_dir.mkdir(exist_ok=True)
        rows = [json.loads(line) for line in source.splitlines() if line.strip()]
        if not rows:
            raise ValueError("Empty Ravenna training manifest")
        jobs = video_jobs(manifest, rows)
        frame_count = sum(len(indices) for _, _, indices in jobs)
        print(
            "RAVENNA_RGB_PLAN "
            + json.dumps(
                dict(videos=len(jobs), frames=frame_count, rgb_bytes=frame_count * 320 * 320 * 3)
            ),
            flush=True,
        )
        start = time.monotonic()
        total_bytes = reused = 0
        prepare = partial(prepare_video, cache_dir=cache_dir)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for completed, (nbytes, hit) in enumerate(pool.map(prepare, jobs), 1):
                total_bytes += nbytes
                reused += hit
                if completed == 1 or completed % 25 == 0 or completed == len(jobs):
                    print(
                        "RAVENNA_RGB_PROGRESS "
                        + json.dumps(
                            dict(
                                completed=completed,
                                total=len(jobs),
                                reused=reused,
                                bytes=total_bytes,
                                elapsed_seconds=round(time.monotonic() - start, 2),
                            )
                        ),
                        flush=True,
                    )
        if manifest.read_bytes() != source:
            raise RuntimeError("Training manifest changed during RGB preparation")
        receipt = dict(
            manifest=str(manifest),
            manifest_sha256=manifest_sha256,
            torchcodec_version=version,
            videos=len(jobs),
            frames=frame_count,
            bytes=total_bytes,
        )
        save_json(cache_dir / "READY.json", receipt)
        pending = output / f".ready.{os.getpid()}.pending"
        pending.unlink(missing_ok=True)
        pending.symlink_to(generation, target_is_directory=True)
        pending.replace(output / "ready")
        print("RAVENNA_RGB_READY " + json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    build_cache(args.manifest.resolve(), args.output.resolve(), args.workers)


if __name__ == "__main__":
    main()
