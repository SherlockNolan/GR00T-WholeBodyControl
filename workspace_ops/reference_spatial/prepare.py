#!/usr/bin/env python3
"""Prepare deterministic camera geometry once; keep genuine RGBD mmap sources.

Input JSONL has the existing Workhorse image/depth manifest format, and
`dense_npz` must contain genuine measured six-point poses, hand controls and camera poses. This tool does not
synthesize missing measurements, change camera crops, or touch old statistics.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from g1_reference_spatial.feedback import save_json
from g1_reference_spatial.geometry import CONTRACT, build_sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new preparation directory")
    args.output.mkdir(parents=True)
    rows = []
    for i, line in enumerate(args.source_manifest.read_text().splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        source = (args.source_manifest.parent / row["dense_npz"]).resolve()
        with np.load(source, allow_pickle=False) as z:
            episode = dict(z)
        # Use every genuine10Hz image exposure, keeping only complete45-tick GT.
        times = np.asarray(row["images"]["left"]["timestamps"])
        queries = times[
            (times >= episode["measured_times"][0] - 1e-7)
            & (times + 0.88 <= episode["command_times"][-1] + 1e-7)
        ]
        if not len(queries):
            raise ValueError("No genuine complete-horizon query")
        directory = args.output / f"geometry_{i:06d}"
        directory.mkdir()
        arrays = {}
        for j, t in enumerate(queries):
            sample = build_sample(episode, float(t))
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
            spec["path"] = str((args.source_manifest.parent / spec["path"]).resolve())
            for key in ("depth", "parts"):
                if key in spec and "path" in spec[key]:
                    spec[key]["path"] = str(
                        (args.source_manifest.parent / spec[key]["path"]).resolve()
                    )
            if "depth" in spec and "paths" in spec["depth"]:
                spec["depth"]["paths"] = [
                    str((args.source_manifest.parent / x).resolve()) for x in spec["depth"]["paths"]
                ]
        rows.append(row)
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
