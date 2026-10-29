#!/usr/bin/env python3
"""CPU-only admission check for demand-driven previous40 on a real dataset."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace


os.environ.setdefault("G1_SPATIAL_V2_OVERLAP_ENABLED", "1")
os.environ.setdefault("G1_SPATIAL_PREVIOUS_CHUNK_CONDITIONING", "1")
os.environ.setdefault("G1_SPATIAL_ABSOLUTE_PREVIOUS40", "1")
os.environ.setdefault("G1_SPATIAL_VISUAL_HISTORY_FRAMES", "3")
os.environ.setdefault("G1_SPATIAL_IMPORTANCE_GRANULARITY", "query")
os.environ.setdefault("G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY", "0")

from examples.G1Spatial.g1_spatial_receding_v2_config import g1_spatial_receding_v2_config
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
from gr00t.data.demand_previous import publish_demand, requested_jobs
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.query_adaptive import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=int, default=5000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["G1_SPATIAL_FEEDBACK_REQUESTS"] = str(args.output / "requests")
    os.environ["G1_SPATIAL_IMPORTANCE_STATE_PATH"] = str(args.output / "importance.json")
    atomic_json(args.output / "importance.json", {"global_step": args.step, "weights": {}})
    dataset = ShardedSingleStepDataset(
        args.dataset_path,
        EmbodimentTag.NEW_EMBODIMENT,
        g1_spatial_receding_v2_config,
        shard_size=1024,
        episode_sampling_rate=1.0,
        seed=42,
        allow_padding=True,
    )
    schedule = [(0, i) for i in range(min(3, len(dataset)))]
    mixture = SimpleNamespace(
        seed=42,
        epoch=0,
        rank=0,
        worker_id=0,
        curr_shard_index=-1,
        importance_uniform_fraction=0.30,
        datasets=[dataset],
        worker_shard_sampling_schedule=schedule,
    )
    publish_demand(mixture)
    slot = json.loads((args.output / "requests/rank0_worker0.json").read_text())
    requested = requested_jobs(
        args.output / "requests",
        {dataset.query_fingerprint: (None, len(dataset.episode_loader.episode_lengths))},
        {"datasets": {dataset.query_fingerprint: {"entries": {}}}},
        checkpoint_step=0,
    )
    allowed = {int(ep) for _, shard in schedule[:2] for ep, _ in dataset.sharded_episodes[shard]}
    assert requested and all(ep in allowed for _, ep in requested)
    assert len(requested) < len(dataset.episode_loader.episode_lengths)
    report = {
        "schema": "g1_demand_previous_real_dataset_admission_v1",
        "dataset": str(args.dataset_path),
        "episodes": len(dataset.episode_loader.episode_lengths),
        "shards": len(dataset),
        "upcoming_shards": len(schedule[:2]),
        "target_fraction": slot["target_fraction"],
        "prefetch_fraction": slot["prefetch_fraction"],
        "requested_episodes": len(requested),
        "requested_causal_queries": sum(
            min(
                int(dataset.episode_loader.episode_lengths[ep]),
                next(item["through_query"] for item in slot["requests"] if item["episode"] == ep)
                + 1,
            )
            for _, ep in requested
        ),
        "full_dataset_causal_queries": sum(map(int, dataset.episode_loader.episode_lengths)),
    }
    assert report["requested_causal_queries"] < report["full_dataset_causal_queries"]
    atomic_json(args.output / "report.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
