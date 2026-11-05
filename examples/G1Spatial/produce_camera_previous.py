#!/usr/bin/env python3
"""Batch causal model roll-ins for demanded camera-previous30 queries only.

Recorded observations are used; previous ALWAYS comes from preceding model
output in the same0.3s lane, bootstrapped with a masked prefix. No GT previous,
no future query, no physics success claim. Restart from each lane's beginning
when weights change; the cache records the actual producer checkpoint age.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import time

from gr00t.data.camera_spatial_dataset import CameraSpatialDataset, CameraSpatialNormalizer
from gr00t.data.camera_spatial_feedback import (
    CameraPreviousStore,
    FeedbackClockUnavailable,
    exact_future_requests,
    prune_bounded_entries,
    save_json,
)
from gr00t.data.camera_spatial_producer import (
    CausalRollinCache,
    EntryIndex,
    configure_data,
    configure_model_images,
    configure_process_resources,
    future_requests,
    release_data,
    resource_batch_size,
    start_forecaster,
)
from gr00t.policy.g1_camera_spatial_policy import SpatialWorldChunk, aligned_previous
from gr00t.policy.g1_workhorse_runtime import load_camera_calibration
import numpy as np
import torch


def produce(
    model,
    data,
    store,
    requests,
    *,
    checkpoint_step,
    batch_size,
    max_wall_seconds=None,
    progress=None,
    rollin_cache=None,
):
    # Same episode/phase shares a causal history. The three phases correspond
    # to10Hz observations and a0.3s replan, never arbitrary approximate cursors.
    lookups = getattr(data, "_producer_query_lookup", None)
    if lookups is None:
        lookups = {(ep, round(t, 7)): i for i, (ep, t) in enumerate(data.index)}
        data._producer_query_lookup = lookups
    grouped = defaultdict(list)
    deadlines = {}
    for r in requests:
        ep, t = int(r["episode"]), float(r["t0"])
        if (ep, round(t, 7)) not in lookups:
            raise ValueError("Foreign demand query")
        if t < 0.3 - 1e-7:
            continue
        tick = int(round(t / 0.1))
        if abs(tick * 0.1 - t) > 1e-6:
            raise ValueError("Demand is not a genuine10Hz exposure")
        grouped[(ep, tick % 3)].append(tick)
        if "needed_step" in r:
            key = (ep, tick)
            deadlines[key] = min(deadlines.get(key, r["needed_step"]), r["needed_step"])
    lanes = []
    if rollin_cache is not None:
        rollin_cache.begin(checkpoint_step)
    for (ep, phase), demanded in grouped.items():
        tick, chunk = (
            rollin_cache.predecessor(ep, phase, min(demanded))
            if rollin_cache is not None
            else (phase, None)
        )
        lanes.append(dict(ep=ep, tick=tick, targets=set(demanded), end=max(demanded), chunk=chunk))
    commits = 0
    started = time.monotonic()
    inference_queries = 0
    data_seconds = collate_seconds = inference_seconds = 0.0
    while lanes:
        batch_started = time.monotonic()
        group, lanes = lanes[:batch_size], lanes[batch_size:]
        features, samples, active = [], [], []
        feature_indices = []
        for lane in group:
            ep, tick = lane["ep"], lane["tick"]
            if deadlines:
                try:
                    current = store.training_step()
                except FeedbackClockUnavailable:
                    return commits
                lane["targets"] = {
                    x for x in lane["targets"] if deadlines.get((ep, x), current) >= current - 4
                }
                if not lane["targets"]:
                    continue
                lane["end"] = max(lane["targets"])
            if tick > lane["end"]:
                continue
            t = tick * 0.1
            sample = data.geometry(lookups[(ep, round(t, 7))])
            if tick in lane["targets"]:
                if lane["chunk"] is None:
                    raise ValueError("Cannot claim a causal model prefix without predecessor")
                store.commit(ep, t, lane["chunk"], checkpoint_step=checkpoint_step)
                commits += 1
                lane["targets"].remove(tick)
            if tick == lane["end"]:
                continue  # Generate only predecessor, never the demanded future.
            feature_indices.append(lookups[(ep, round(t, 7))])
            samples.append(sample)
            active.append(lane)
        if feature_indices:
            items = (
                list(data._producer_executor.map(data.__getitem__, feature_indices))
                if hasattr(data, "_producer_executor")
                else [data[i] for i in feature_indices]
            )
        else:
            items = []
        for item, sample, lane in zip(items, samples, active):
            for key in (
                "action",
                "action_mask",
                "camera_previous_reference",
                "camera_previous_source",
                "camera_feedback_requested",
                "camera_feedback_query_index",
                "camera_feedback_gt_valid",
            ):
                item.pop(key, None)
            previous, valid = aligned_previous(lane["chunk"], sample)
            item.update(camera_previous=previous, camera_previous_valid=valid)
            features.append(item)
        data_seconds += time.monotonic() - batch_started
        advanced = []
        if features:
            collate_started = time.monotonic()
            inputs = model.collator(features)["inputs"]
            collate_seconds += time.monotonic() - collate_started
            inference_started = time.monotonic()
            with (
                torch.inference_mode(),
                torch.autocast(
                    device_type=model.device.type,
                    dtype=torch.bfloat16,
                    enabled=model.device.type == "cuda",
                ),
            ):
                prediction = model.get_action(inputs).action_pred.float().cpu().numpy()
            inference_seconds += time.monotonic() - inference_started
            inference_queries += len(features)
            for lane, sample, action in zip(active, samples, prediction):
                try:
                    lane["chunk"] = SpatialWorldChunk.from_action(
                        data.normalizer.denormalize("action", action),
                        observation_time=sample["observation_time"],
                        camera_position=sample["anchor_position"],
                        camera_quaternion=sample["anchor_quaternion"],
                    )
                except ValueError as error:
                    # A bad initial/model prediction is never published as
                    # valid feedback. Retain demand for retry with newer weights;
                    # other lanes and the learner keep running.
                    print(
                        json.dumps(
                            dict(
                                rejected_prediction=True,
                                episode=lane["ep"],
                                tick=lane["tick"],
                                checkpoint_step=checkpoint_step,
                                reason=str(error),
                            )
                        ),
                        flush=True,
                    )
                    continue
                if rollin_cache is not None:
                    rollin_cache.put(lane["ep"], lane["tick"], lane["chunk"])
                lane["tick"] += 3
                advanced.append(lane)
        lanes = advanced + lanes
        elapsed = time.monotonic() - started
        if progress is not None:
            progress(
                dict(
                    elapsed_seconds=elapsed,
                    committed=commits,
                    inference_queries=inference_queries,
                    remaining_lanes=len(lanes),
                    data_seconds=data_seconds,
                    collate_seconds=collate_seconds,
                    inference_seconds=inference_seconds,
                )
            )
        if max_wall_seconds is not None and elapsed >= max_wall_seconds:
            break
        # Check age between batches; don't finish an already expired full roll-in.
        try:
            age = store.training_step() - checkpoint_step
        except FeedbackClockUnavailable:
            break
        if not 0 <= age <= store.max_age:
            break
    return commits


def ready_checkpoint(root, current_step):
    candidates = []
    for path in root.glob("checkpoint-*"):
        try:
            step = int(path.name.split("-")[-1])
            if not 0 <= current_step - step <= 6500:
                continue
            if not (path / "CAMERA_RUNTIME_READY.json").is_file():
                continue  # Artifacts are written by post-save callback.
            if (path / "model.safetensors.index.json").exists():
                index = json.loads((path / "model.safetensors.index.json").read_text())
                complete = all((path / n).is_file() for n in set(index["weight_map"].values()))
            else:
                complete = (path / "model.safetensors").is_file()
            if complete:
                candidates.append((step, path))
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            continue
    return max(candidates, default=(None, None))


def plan_query_pool(index, *, size, seed, min_lanes=32):
    """A bounded random future-query bank, spread over whole causal phase lanes.

    Randomize episode/phase, then query time within those lanes. No task/stage
    labels or error scores are used. Only selected query overlaps are committed.
    Whole causal roll-ins are still required to construct every model previous.
    """
    lanes = defaultdict(list)
    for i, (ep, t) in enumerate(index):
        if t >= 0.3 - 1e-7:
            lanes[(ep, int(round(t / 0.1)) % 3)].append(i)
    rng = np.random.default_rng(seed)
    keys = list(lanes)
    order = rng.permutation(len(keys))
    candidates = []
    for n, j in enumerate(order):
        candidates.extend(lanes[keys[j]])
        if len(candidates) >= size and n + 1 >= min(min_lanes, len(keys)):
            break
    indices = rng.choice(candidates, size=min(size, len(candidates)), replace=False)
    return [int(i) for i in indices]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--request-budget", type=int, default=120000)
    p.add_argument("--demand-lookahead-steps", type=int, default=4096)
    p.add_argument("--world-size", type=int)
    p.add_argument("--memory-fraction", type=float)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    configure_process_resources()
    if args.memory_fraction is not None:
        if not 0 < args.memory_fraction <= 1:
            p.error("memory-fraction must be in(0,1]")
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    if args.batch_size < 1 or args.request_budget < 1:
        p.error("Positive batch and budget required")
    profile = json.loads((args.run / "feedback_profile.json").read_text())
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != profile["manifest_sha256"]:
        raise ValueError("Producer dataset differs from learner manifest")
    store = CameraPreviousStore(
        profile["root"], namespace=profile["namespace"], control_root=profile.get("control_root")
    )
    start_forecaster(args, profile)
    model, loaded_step, data = None, None, None
    rollin_cache = CausalRollinCache(max_states=327680)
    pool_size = int(profile.get("query_pool_size", 0))
    exact_demand = bool(profile.get("exact_future_demand", False))
    if exact_demand and pool_size:
        raise ValueError("Exact-demand producer cannot build a ready-query pool")
    flat_index = (
        [
            (ep, float(t))
            for ep, row in enumerate(
                json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()
            )
            for t in row["query_times"]
        ]
        if pool_size
        else None
    )
    while True:
        try:
            current_step = store.training_step()
        except FeedbackClockUnavailable:
            time.sleep(0.1)
            continue
        step, checkpoint = ready_checkpoint(args.run, current_step)
        pending = []
        planned_indices = None
        if checkpoint and pool_size:
            pool_path = store.root / "READY_QUERY_POOL.json"
            published_step = (
                json.loads(pool_path.read_text())["checkpoint_step"] if pool_path.exists() else -1
            )
            if published_step != step:
                planned_indices = plan_query_pool(flat_index, size=pool_size, seed=20261105 + step)
                pending = [
                    dict(episode=flat_index[i][0], t0=flat_index[i][1]) for i in planned_indices
                ]
                save_json(
                    store.root / "QUERY_PLAN.json",
                    dict(namespace=store.namespace, checkpoint_step=step, indices=planned_indices),
                )
        elif checkpoint:
            if exact_demand:
                requests = future_requests(
                    store, current_step, exact_future_requests(store, current_step)
                )
                limit = max(
                    1024,
                    int(
                        4
                        * 0.1
                        * int(profile["global_query_pairs"])
                        * int(profile["lookahead_steps"])
                    )
                    + 1,
                )
                if time.monotonic() - getattr(store, "_last_prune", 0) > 120:
                    store._last_prune = time.monotonic()
                    prune_bounded_entries(
                        store,
                        keep_keys={store.key(r["episode"], r["t0"]) for r in requests},
                        max_entries=max(limit, 2 * len(requests)),
                    )
                    if hasattr(store, "_entry_index"):
                        store._entry_index.reconcile()
            else:
                requests = [
                    json.loads(path.read_text())
                    for path in sorted(
                        (store.root / "requests").glob("*.json"),
                        key=lambda x: x.stat().st_mtime,
                        reverse=True,
                    )
                ]
            for r in requests:
                if r["namespace"] != store.namespace:
                    raise ValueError("Foreign request namespace")
                if not hasattr(store, "_entry_index"):
                    store._entry_index = EntryIndex(store)
                needed = store._entry_index.needed(r, current_step, step)
                if needed:
                    pending.append(r)
                if len(pending) >= args.request_budget:
                    break
        if pending:
            if loaded_step != step:
                if loaded_step is not None:
                    release_data(data)
                from gr00t.data.camera_spatial_resume import restore_saved_backbone_precision
                from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
                from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

                del model
                torch.cuda.empty_cache()
                model = Gr00tN1d7.from_pretrained(
                    str(checkpoint), local_files_only=True, torch_dtype=torch.float32
                )
                restore_saved_backbone_precision(model, checkpoint)
                model = model.cuda().eval()
                model.action_head.float()
                processor = Gr00tN1d7Processor.from_pretrained(
                    str(checkpoint), local_files_only=True
                )
                normalizer = CameraSpatialNormalizer(
                    json.loads((checkpoint / "camera_spatial_normalization.json").read_text())
                )
                _, sha = load_camera_calibration(checkpoint / "camera_parameters.json")
                if (
                    sha != profile["calibration_sha256"]
                    or normalizer.fingerprint() != profile["normalization_sha256"]
                ):
                    raise ValueError("Producer calibration/statistics differ from learner")
                data = CameraSpatialDataset(
                    args.manifest,
                    calibration_sha256=sha,
                    processor=processor,
                    normalizer=normalizer,
                )
                if model.config.g1_camera_spatial_normalization_sha256 != normalizer.fingerprint():
                    raise ValueError("Producer normalization differs from checkpoint")
                if json.loads((checkpoint / "feedback_profile.json").read_text()) != profile:
                    raise ValueError("Producer checkpoint namespace differs")
                configure_model_images(model, processor)
                configure_data(data, workers=int(os.environ.get("CAMERA_PRODUCER_WORKERS", "8")))
                loaded_step = step

            def progress(value):
                save_json(
                    store.root / "PRODUCER_PROGRESS.json",
                    dict(at=time.time(), checkpoint_step=step, demands=len(pending), **value),
                )

            count = produce(
                model,
                data,
                store,
                pending,
                checkpoint_step=step,
                batch_size=resource_batch_size(args.batch_size),
                progress=progress,
                rollin_cache=rollin_cache,
                max_wall_seconds=float(os.environ.get("CAMERA_PRODUCER_SLICE_SECONDS", "10")),
            )
            if planned_indices is not None and count == len(pending):
                save_json(
                    store.root / "READY_QUERY_POOL.json",
                    dict(
                        namespace=store.namespace,
                        checkpoint_step=step,
                        indices=planned_indices,
                        at=time.time(),
                    ),
                )
            print(
                json.dumps(dict(checkpoint_step=step, demands=len(pending), committed=count)),
                flush=True,
            )
        if args.once:
            return
        time.sleep(0.1 if exact_demand and pending else 5 if pending else 2 if exact_demand else 15)


if __name__ == "__main__":
    main()
