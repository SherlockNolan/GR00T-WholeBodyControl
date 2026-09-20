#!/usr/bin/env python3
"""Rebuild Spatial-v2 action stats while excluding padded trajectory rows."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from gr00t.data.stats import (
    STATS_FINGERPRINTS_KEY,
    _compute_stats_fingerprint,
)


MASK_AUDIT_KEY = "g1_spatial_v2_action_mask_statistics"
SUPPORTED_SCHEMAS = {
    "g1_groot_spatial_receding_horizon_v2_hand_joints",
    "g1_groot_spatial_receding_horizon_v2_hand_joints_previous40_absolute_v1",
    "g1_groot_spatial_receding_horizon_v2_hand_joints_previous40_residual_v1",
}


def _cell_array(values: pd.Series, *, dtype: np.dtype) -> np.ndarray:
    return np.asarray(
        [np.stack(np.asarray(value).tolist()) for value in values], dtype=dtype
    )


def repair(dataset: Path) -> dict[str, object]:
    info_path = dataset / "meta" / "info.json"
    stats_path = dataset / "meta" / "stats.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    manifest = info.get("g1_spatial_receding_v2", {})
    schema = manifest.get("schema")
    if schema not in SUPPORTED_SCHEMAS:
        raise ValueError(
            f"Unsupported hand-joint Spatial-v2 schema {schema!r} in {dataset}; "
            f"expected one of {sorted(SUPPORTED_SCHEMAS)}"
        )
    if info["features"]["action"]["shape"] != [60, 62]:
        raise ValueError("Spatial-v2 action feature must be [60,62]")

    expected_valid = int(manifest["valid_action_rows"])
    expected_padded = int(manifest["padded_action_rows"])
    temporary = tempfile.NamedTemporaryFile(
        prefix="masked_action_rows.", suffix=".float32", dir=dataset / "meta", delete=False
    )
    temporary_path = Path(temporary.name)
    temporary.close()
    valid_rows = np.memmap(
        temporary_path, mode="w+", dtype=np.float32, shape=(expected_valid, 62)
    )
    cursor = 0
    padded = 0
    try:
        for parquet_path in sorted((dataset / "data").glob("*/*.parquet")):
            frame = pd.read_parquet(
                parquet_path, columns=["action", "g1_spatial_v2_action_valid_mask"]
            )
            action = _cell_array(frame["action"], dtype=np.float32)
            mask = _cell_array(
                frame["g1_spatial_v2_action_valid_mask"], dtype=np.bool_
            )
            if action.shape[1:] != (60, 62) or mask.shape[1:] != (60,):
                raise ValueError(
                    f"Bad action/mask shape in {parquet_path}: {action.shape}, {mask.shape}"
                )
            selected = action[mask]
            if not np.isfinite(selected).all():
                raise FloatingPointError(f"Non-finite valid action in {parquet_path}")
            end = cursor + selected.shape[0]
            valid_rows[cursor:end] = selected
            cursor = end
            padded += int((~mask).sum())
        if cursor != expected_valid or padded != expected_padded:
            raise ValueError(
                f"Mask totals differ from manifest: valid={cursor}/{expected_valid}, "
                f"padded={padded}/{expected_padded}"
            )
        valid_rows.flush()
        # The full collection has tens of millions of float32 rows.  NumPy
        # otherwise accumulates in float32 and drifts badly on near-constant
        # channels, potentially producing a mean outside [min,max].
        mean = np.asarray(valid_rows.mean(axis=0, dtype=np.float64), dtype=np.float64)
        std = np.maximum(
            np.asarray(valid_rows.std(axis=0, dtype=np.float64), dtype=np.float64), 1e-6
        )
        minimum = np.asarray(valid_rows.min(axis=0), dtype=np.float64)
        maximum = np.asarray(valid_rows.max(axis=0), dtype=np.float64)
        q01 = np.empty(62, dtype=np.float64)
        q99 = np.empty(62, dtype=np.float64)
        for channel in range(62):
            q01[channel], q99[channel] = np.quantile(
                np.asarray(valid_rows[:, channel]), [0.01, 0.99]
            )

        stats = (
            json.loads(stats_path.read_text(encoding="utf-8"))
            if stats_path.is_file()
            else {}
        )
        stats["action"] = {
            "min": minimum.tolist(),
            "max": maximum.tolist(),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "q01": q01.tolist(),
            "q99": q99.tolist(),
        }
        stats[MASK_AUDIT_KEY] = {
            "mask_semantics": "valid_rows_only_across_samples_and_horizon",
            "valid_row_count": cursor,
            "padded_row_count": padded,
        }
        fingerprints = stats.get(STATS_FINGERPRINTS_KEY)
        if not isinstance(fingerprints, dict):
            fingerprints = {}
        fingerprints["action"] = _compute_stats_fingerprint(
            "action", info["features"]["action"]
        )
        stats[STATS_FINGERPRINTS_KEY] = fingerprints
        temporary_json = stats_path.with_suffix(".json.tmp")
        temporary_json.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary_json, stats_path)
    finally:
        del valid_rows
        temporary_path.unlink(missing_ok=True)

    return {
        "dataset": str(dataset),
        "valid_action_rows": cursor,
        "padded_action_rows": padded,
        "action_shape": [60, 62],
        "status": "repaired",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(repair(args.dataset_path.expanduser().resolve()), indent=2))


if __name__ == "__main__":
    main()
