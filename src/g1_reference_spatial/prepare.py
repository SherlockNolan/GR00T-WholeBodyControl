#!/usr/bin/env python3
"""Prepare deterministic camera geometry once; keep genuine RGBD mmap sources.

Input JSONL has the existing Workhorse image/depth manifest format, and
`dense_npz` must contain genuine measured six-point poses, hand controls and camera poses. This tool does not
synthesize missing measurements, change camera crops, or touch old statistics.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from g1_reference_spatial.feedback import save_json
from g1_reference_spatial.geometry import CONTRACT, build_sample


CAMERA_LOSS_RECIPE = "rtc15-single-blend-pose-derivatives-v1"


def camera_loss_recipe():
    return {
        "recipe": CAMERA_LOSS_RECIPE,
        "empirical_loss_normalization": False,
        "temporal_scaling": "fixed physical tolerances; all temporal terms share final-total budget",
        "temporal_cap": 0.20,
        "adjacent_rotation_smooth_weight": 0.0,
        "adjacent_rotation_smooth_formula": "mean((1-abs(quat_dot))**2)",
    }


def prepare_statistics(
    data,
    normalizer_type,
    augmentation,
    *,
    manifest,
    calibration,
    calibration_hash,
    output,
    stats_path,
    camera_spatial,
):
    from g1_reference_spatial.history_geometry import (
        FINGER_STATE_NOISE_STD_RAD,
        WRIST_STATE_NOISE_STD_RAD,
    )

    if stats_path.exists():
        raise FileExistsError(
            "Use a fresh preparation directory; do not overwrite run statistics"
        )
    normalizer = normalizer_type.fit(
        data.normalization_samples(),
        **(
            {}
            if camera_spatial
            else dict(
                wrist_state_scale_floor_rad=max(
                    WRIST_STATE_NOISE_STD_RAD, augmentation.wrist_measurement_noise_std_rad
                ),
                finger_state_scale_floor_rad=max(
                    FINGER_STATE_NOISE_STD_RAD, augmentation.finger_measurement_noise_std_rad
                ),
            )
        ),
    )
    stats_path.write_text(json.dumps(normalizer.statistics, indent=2) + "\n")
    if camera_spatial:
        (output / "camera_spatial_loss_normalization.json").write_text(
            json.dumps(camera_loss_recipe())
        )
    # Save the exact calibrated artifact consumed by all inference adapters.
    (output / "camera_parameters.json").write_bytes(calibration.read_bytes())
    (output / "data_contract.json").write_text(
        json.dumps(
            dict(
                manifest=str(manifest.resolve()),
                queries=len(data),
                calibration_sha256=calibration_hash,
                contract=normalizer.statistics["contract"],
                rgb_validation=(
                    "performed by dataset at sample read, "
                    "not claimed by geometry-only preparation"
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Prepared {len(data)} dense camera-frame queries; no training launched")


def _cache_episode(indexed, *, source_root, output, preserve_queries):
    i, row = indexed
    source = (source_root / row["dense_npz"]).resolve()
    with np.load(source, allow_pickle=False) as z:
        episode = dict(z)
    eye = "mono" if "mono" in row["images"] else "left"
    times = np.asarray(row["images"][eye]["timestamps"])
    start = episode["measured_times"][0] - 1e-7
    end = episode["command_times"][-1] - (CONTRACT.horizon - 1) * CONTRACT.action_period + 1e-7
    if preserve_queries:
        queries = np.asarray(row["query_times"])
        if (not np.isin(queries, times).all() or not (np.diff(queries) > 0).all()
                or not np.all((start <= queries) & (queries <= end))):
            raise ValueError("Manifest query grid does not match complete recorded exposures")
    else:
        queries = times[(times >= start) & (times <= end)]
    if not len(queries):
        raise ValueError("No genuine complete-horizon query")
    directory = output / f"geometry_{i:06d}"
    directory.mkdir()
    arrays = {}
    for j, t in enumerate(queries):
        sample = build_sample(episode, float(t))
        if preserve_queries and (
            not sample["state_valid"].all() or not np.isfinite(sample["state"]).all()
            or not np.isfinite(sample["action"]).all()
        ):
            raise ValueError(f"Invalid geometry in {source} at {t}")
        if j == 0:
            arrays = {
                k: np.lib.format.open_memmap(
                    directory / (k + ".npy"),
                    mode="w+",
                    dtype=np.asarray(v).dtype,
                    shape=(len(queries), *np.shape(v)),
                )
                for k, v in sample.items()
            }
        for k, v in sample.items():
            arrays[k][j] = v
    for value in arrays.values():
        value.flush()
    save_json(
        directory / "READY.json",
        dict(
            contract=CONTRACT.to_dict(),
            calibration_sha256=row["calibration_sha256"],
            fields=list(arrays),
            dense_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            queries=len(queries),
        ),
    )
    row.update(
        contract=CONTRACT.version,
        dense_npz=str(source),
        query_times=queries.tolist(),
        geometry_cache=dict(path=directory.name),
    )
    for spec in row["images"].values():
        spec["path"] = str((source_root / spec["path"]).resolve())
        for key in ("depth", "parts"):
            if key in spec and "path" in spec[key]:
                spec[key]["path"] = str(
                    (source_root / spec[key]["path"]).resolve()
                )
        if "depth" in spec and "paths" in spec["depth"]:
            spec["depth"]["paths"] = [
                str((source_root / x).resolve()) for x in spec["depth"]["paths"]
            ]
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preserve-queries", action="store_true", help="Cache the supplied query grid without resampling")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    if args.output.exists():
        raise FileExistsError("Use a new preparation directory")
    source_manifest = args.source_manifest.resolve()
    inputs = [json.loads(line) for line in source_manifest.read_text().splitlines() if line.strip()]
    if not inputs:
        raise ValueError("Empty input manifest")
    args.output.mkdir(parents=True)
    cache = partial(
        _cache_episode, source_root=source_manifest.parent,
        output=args.output.resolve(), preserve_queries=args.preserve_queries,
    )
    if args.workers == 1:
        rows = list(map(cache, enumerate(inputs)))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(cache, enumerate(inputs)))
    (args.output / "manifest.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    print(
        json.dumps(
            dict(
                episodes=len(rows),
                queries=sum(len(r["query_times"]) for r in rows),
                geometry="prepared once via canonical camera-Spatial helper",
            )
        )
    )


if __name__ == "__main__":
    main()
