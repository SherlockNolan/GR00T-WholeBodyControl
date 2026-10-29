"""Build a bounded CPU-only cache and compare it with the original decoder.

Reuses get_frames_by_indices from the actual GR00T loader. No model, CUDA,
training, sampler, coordinate, or augmentation changes are performed.
"""

import argparse
import json
import os
from pathlib import Path
import statistics
import time

from gr00t.utils.decoded_video_cache import read_cached_frames, write_cache  # noqa: F401
from gr00t.utils.video_utils import get_frames_by_indices
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--video-key", default="ego_right")
    parser.add_argument("--max-episodes", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Verify all pixels once without repeated benchmark decodes",
    )
    args = parser.parse_args()
    assert args.max_episodes > 0 and args.repeats > 0
    os.environ.pop("GROOT_DECODED_VIDEO_CACHE_ROOT", None)
    os.environ["GROOT_VIDEO_NUM_THREADS"] = "1"
    info = json.loads((args.dataset_path / "meta/info.json").read_text())
    modality = json.loads((args.dataset_path / "meta/modality.json").read_text())
    key = modality["video"][args.video_key].get(
        "original_key", f"observation.images.{args.video_key}"
    )
    episodes = [
        json.loads(s)
        for s in (args.dataset_path / "meta/episodes.jsonl").read_text().splitlines()
        if s.strip()
    ]
    rows = []
    for episode in episodes[: args.max_episodes]:
        # The preceding episode benchmark leaves cache reads enabled.
        os.environ.pop("GROOT_DECODED_VIDEO_CACHE_ROOT", None)
        index = episode["episode_index"]
        video = args.dataset_path / info["video_path"].format(
            episode_chunk=index // info["chunks_size"], video_key=key, episode_index=index
        )
        indices = np.arange(episode["length"], dtype=np.int64)
        # First pass warms decoder imports and publishes only a complete video.
        start, cpu = time.perf_counter(), time.process_time()
        source = get_frames_by_indices(str(video), indices)
        first_wall, first_cpu = time.perf_counter() - start, time.process_time() - cpu
        _, metadata = write_cache(video, args.cache_root, source)
        cold, cold_cpu, warm, warm_cpu = [], [], [], []
        for _ in range(1 if args.build_only else args.repeats):
            os.environ.pop("GROOT_DECODED_VIDEO_CACHE_ROOT", None)
            if args.build_only:
                original = source
                cold.append(first_wall)
                cold_cpu.append(first_cpu)
            else:
                start, cpu = time.perf_counter(), time.process_time()
                original = get_frames_by_indices(str(video), indices)
                cold.append(time.perf_counter() - start)
                cold_cpu.append(time.process_time() - cpu)
            os.environ["GROOT_DECODED_VIDEO_CACHE_ROOT"] = str(args.cache_root)
            os.environ["GROOT_DECODED_VIDEO_CACHE_STRICT"] = "1"
            start, cpu = time.perf_counter(), time.process_time()
            cached = get_frames_by_indices(str(video), indices)
            warm.append(time.perf_counter() - start)
            warm_cpu.append(time.process_time() - cpu)
            np.testing.assert_array_equal(cached, original)
            # History at episode start repeats frame0; out-of-order indices
            # must retain exactly the same ordering and pixels.
            history = np.array([0, 0, min(2, len(indices) - 1), 1, 0])
            np.testing.assert_array_equal(
                get_frames_by_indices(str(video), history), original[history]
            )
        rows.append(
            {
                "episode": index,
                "frames": len(indices),
                "rgb_bytes": source.nbytes,
                "pixel_exact": True,
                "source_sha256": metadata["source_sha256"],
                "decode_wall_ms": 1000 * statistics.median(cold),
                "cache_wall_ms": 1000 * statistics.median(warm),
                "decode_cpu_ms": 1000 * statistics.median(cold_cpu),
                "cache_cpu_ms": 1000 * statistics.median(warm_cpu),
            }
        )
        if len(rows) % 50 == 0:
            print(
                json.dumps({"completed_episodes": len(rows), "video_key": args.video_key}),
                flush=True,
            )
    report = {
        "cpu_only": True,
        "episodes": len(rows),
        "all_pixels_exact": True,
        "decoder_threads": 1,
        "repeats": args.repeats,
        "rows": rows,
        "scope": "episode RGB reads only; not an end-to-end training benchmark",
        "estimated_full_cache_gib": info["total_frames"]
        * source.shape[1]
        * source.shape[2]
        * 3
        / 2**30,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
