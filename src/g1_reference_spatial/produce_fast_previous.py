#!/usr/bin/env python3
"""Batch causal model roll-ins for demanded camera-previous30 queries only.

Recorded observations are used; previous ALWAYS comes from preceding model
output in the same0.3s lane, bootstrapped with a masked prefix. No GT previous,
no future query, no physics success claim. Restart from each lane's beginning
when weights change; the cache records the actual producer checkpoint age.
"""

import argparse
import os
from contextlib import nullcontext

os.environ.setdefault("GROOT_VLM_FEATURES_ONLY", "1")
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g1_reference_spatial.dataset import CameraSpatialDataset, CameraSpatialNormalizer
from g1_reference_spatial.feedback import (
    CameraPreviousStore,
    FeedbackClockUnavailable,
    exact_future_requests,
    save_json,
)
from g1_reference_spatial.policy import SpatialWorldChunk, aligned_previous
from g1_reference_spatial.producer import (
    configure_model_images,
    configure_process_resources,
    resource_batch_size,
    start_forecaster,
)
from g1_reference_spatial.producer_fast import (
    CausalRollinCache,
    EntryIndex,
    build_world_chunks_batch,
    configure_data,
    future_requests,
    release_data,
)
from g1_reference_spatial.profile import MODEL_PREVIOUS_FRACTION
from g1_reference_spatial.runtime import load_camera_calibration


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
    started = time.monotonic()
    memo = getattr(data, "_feature_memo", None)
    if lookups is None:
        lookups = {(ep, round(t, 7)): i for i, (ep, t) in enumerate(data.index)}
        data._producer_query_lookup = lookups
    # Reuse actual same-checkpoint model outputs before scheduling ANY replay.
    if rollin_cache is not None:
        rollin_cache.begin(checkpoint_step)
    cached_commits = 0
    fresh_requests = []
    for offset in range(0, len(requests), batch_size):
        try:
            clock = store.training_step()
        except FeedbackClockUnavailable:
            return cached_commits
        if not 0 <= clock - checkpoint_step <= store.max_age:
            return cached_commits
        ready = []
        for r in requests[offset : offset + batch_size]:
            if r.get("needed_step", clock) < clock - 4:
                continue
            ep, t0 = int(r["episode"]), float(r["t0"])
            if (ep, round(t0, 7)) not in lookups:
                raise ValueError("Foreign demand query")
            if t0 < 0.3 - 1e-7:
                continue
            tick = int(round(t0 * 10))
            if abs(tick * 0.1 - t0) > 1e-6:
                raise ValueError("Demand is not a genuine10Hz exposure")
            chunk = (
                rollin_cache.get(int(r["episode"]), tick - 3) if rollin_cache is not None else None
            )
            if chunk is None:
                fresh_requests.append(r)
            else:
                ready.append((r, chunk))

        def commit_ready(item):
            r, chunk = item
            return store.commit(r["episode"], r["t0"], chunk, checkpoint_step=checkpoint_step)

        if hasattr(data, "_producer_executor"):
            list(data._producer_executor.map(commit_ready, ready))
        else:
            for item in ready:
                commit_ready(item)
        cached_commits += len(ready)
    requests = fresh_requests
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
    if rollin_cache is not None and os.environ.get("CAMERA_QUERY_SAMPLING_PROFILE"):
        from g1_reference_spatial.cohort_order import prioritize_cohort

        lanes = prioritize_cohort(rollin_cache, lanes, batch_size)
    commits = cached_commits
    inference_queries = 0
    rejected_predictions = 0
    data_seconds = collate_seconds = inference_seconds = 0.0
    while lanes:
        batch_started = time.monotonic()
        group, lanes = lanes[:batch_size], lanes[batch_size:]
        index = getattr(store, "_entry_index", None)
        if index is not None:

            def seed_lane(lane):
                return index.seed(
                    lane["ep"],
                    lane["tick"] % 3,
                    before=min(lane["targets"]),
                    after=lane["tick"],
                    checkpoint=checkpoint_step,
                )

            seeds = (
                list(data._producer_executor.map(seed_lane, group))
                if hasattr(data, "_producer_executor")
                else [seed_lane(lane) for lane in group]
            )
            for lane, seed in zip(group, seeds):
                if seed is not None:
                    lane["tick"], lane["chunk"] = seed
                    if (
                        rollin_cache is not None
                        and rollin_cache.get(lane["ep"], seed[0] - 3) is None
                    ):
                        rollin_cache.put(lane["ep"], seed[0] - 3, seed[1])
        features, samples, active = [], [], []
        reused = []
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
            if tick in lane["targets"]:
                if lane["chunk"] is None:
                    raise ValueError("Cannot claim a causal model prefix without predecessor")
                store.commit(ep, t, lane["chunk"], checkpoint_step=checkpoint_step)
                commits += 1
                lane["targets"].remove(tick)
            if tick == lane["end"]:
                continue  # Generate only predecessor, never the demanded future.
            if (
                index is not None
                and index.seed_candidate(
                    ep,
                    tick % 3,
                    before=min(lane["targets"]),
                    after=tick,
                    checkpoint=checkpoint_step,
                )
                is not None
            ):
                reused.append(lane)
                continue
            cached = rollin_cache.get(ep, tick) if rollin_cache is not None else None
            if cached is not None:
                lane["chunk"] = cached
                lane["tick"] += 3
                reused.append(lane)
                continue
            feature_indices.append(lookups[(ep, round(t, 7))])
            samples.append(data.geometry(lookups[(ep, round(t, 7))]))
            active.append(lane)
        if feature_indices and memo is not None:
            from g1_reference_spatial.feature_memo import prepare_features

            items, feature_hits = prepare_features(data, feature_indices, memo)
        elif feature_indices and hasattr(data, "_prefetch"):
            items = data._prefetch.take_many(feature_indices)
        elif feature_indices:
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
            # The CURRENT measured camera-heading anchor is immutable.
            # Only the causal world previous is transported into that frame.
            previous, valid = aligned_previous(lane["chunk"], sample)
            item.update(camera_previous=previous, camera_previous_valid=valid)
            features.append(item)
        data_seconds += time.monotonic() - batch_started
        advanced = reused
        if features:
            collate_started = time.monotonic()
            inputs = model.collator(features)["inputs"] if memo is None else None
            collate_seconds += time.monotonic() - collate_started
            if hasattr(data, "_prefetch"):
                # Immutable observations only: model previous/anchor is still
                # bound in the causal consumer above, never in these workers.
                for offset in (3, 6):
                    for lane in active:
                        following = lane["tick"] + offset
                        if following < lane["end"] and (
                            rollin_cache is None or rollin_cache.get(lane["ep"], following) is None
                        ):
                            next_index = lookups[(lane["ep"], round(following * 0.1, 7))]
                            if memo is None or next_index not in memo.lengths:
                                data._prefetch.schedule(next_index)
            inference_started = time.monotonic()
            with (
                torch.inference_mode(),
                torch.autocast(
                    device_type=model.device.type,
                    dtype=torch.bfloat16,
                    enabled=model.device.type == "cuda",
                ),
            ):
                if memo is None:
                    vision = getattr(model, "_vision_memo", None)
                    with (
                        vision.observations(data, feature_indices)
                        if vision is not None
                        else nullcontext()
                    ):
                        prediction = model.get_action(inputs).action_pred.float().cpu().numpy()
                else:
                    from g1_reference_spatial.feature_memo import predict

                    prediction = (
                        predict(model, data, feature_indices, features, feature_hits, memo)
                        .float()
                        .cpu()
                        .numpy()
                    )
            inference_seconds += time.monotonic() - inference_started
            inference_queries += len(features)
            chunks, errors = build_world_chunks_batch(
                data.normalizer.denormalize("action", prediction),
                samples,
                [item["camera_previous"] for item in features],
                [item["camera_previous_valid"] for item in features],
                chunk_type=SpatialWorldChunk,
            )
            for lane, chunk, error in zip(active, chunks, errors):
                if error is not None:
                    rejected_predictions += 1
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
                lane["chunk"] = chunk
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
                    cached_commits=cached_commits,
                    feature_memo=memo.report() if memo is not None else {},
                    vision_memo=model._vision_memo.report()
                    if hasattr(model, "_vision_memo")
                    else {},
                    rope_index=model._rope_index_cpu.report()
                    if hasattr(model, "_rope_index_cpu")
                    else {},
                    inference_queries=inference_queries,
                    rejected_predictions=rejected_predictions,
                    gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30
                    if model.device.type == "cuda"
                    else 0,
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
    if progress is not None:
        progress(
            dict(
                elapsed_seconds=time.monotonic() - started,
                committed=commits,
                cached_commits=cached_commits,
                feature_memo=memo.report() if memo is not None else {},
                vision_memo=model._vision_memo.report() if hasattr(model, "_vision_memo") else {},
                rope_index=model._rope_index_cpu.report()
                if hasattr(model, "_rope_index_cpu")
                else {},
                inference_queries=inference_queries,
                rejected_predictions=rejected_predictions,
                gpu_peak_gib=torch.cuda.max_memory_allocated() / 2**30
                if model.device.type == "cuda"
                else 0,
                remaining_lanes=len(lanes),
                data_seconds=data_seconds,
                collate_seconds=collate_seconds,
                inference_seconds=inference_seconds,
            )
        )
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
    if (Path(__file__).parent / "DO_NOT_START_TRAINING").exists():
        raise RuntimeError("Owner architecture review pending; no producer may start")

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
    from g1_reference_spatial.feature_memo import FrozenFeatureMemo

    feature_memo = (
        FrozenFeatureMemo(
            Path(os.environ["CAMERA_FROZEN_FEATURE_ROOT"]),
            store.namespace,
            disk_gib=1024,
            ram_gib=16,
        )
        if os.environ.get("CAMERA_FROZEN_FEATURE_ROOT")
        else None
    )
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
                        * MODEL_PREVIOUS_FRACTION
                        * int(profile["global_query_pairs"])
                        * int(profile["lookahead_steps"])
                    )
                    + 1,
                )
                if not hasattr(store, "_entry_index"):
                    store._entry_index = EntryIndex(store)
                if time.monotonic() - getattr(store, "_last_prune", 0) > 120:
                    store._last_prune = time.monotonic()
                    # Restore the verified Nov5/6 producer's indexed trim;
                    # avoid stat/sort/reconcile of100k NAS files every120s.
                    store._entry_index.trim(
                        {store.key(r["episode"], r["t0"]) for r in requests},
                        max(limit, 2 * len(requests)),
                    )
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
                from g1_reference_spatial.native import load_model

                for name in ("_vision_memo", "_last_hidden_only", "_rope_index_cpu"):
                    optimization = getattr(model, name, None)
                    if optimization is not None:
                        optimization.close()
                del model
                torch.cuda.empty_cache()
                model, processor = load_model(checkpoint)
                model = model.cuda().eval()
                model.action_head.float()
                if os.environ.get("CAMERA_ROPE_INDEX_CPU", "0") == "1":
                    from g1_reference_spatial.rope_index_cpu import RopeIndexCPU

                    model._rope_index_cpu = RopeIndexCPU(
                        model.backbone.model.model,
                        Path(os.environ["CAMERA_PRODUCER_RESOURCE_FILE"]).parent
                        / "ROPE_INDEX_CANARY_VERIFIED.json",
                    )
                if os.environ.get("CAMERA_LAST_HIDDEN_ONLY", "0") == "1":
                    from g1_reference_spatial.last_hidden_only import LastHiddenOnly

                    model._last_hidden_only = LastHiddenOnly(
                        model.backbone,
                        Path(os.environ["CAMERA_PRODUCER_RESOURCE_FILE"]).parent
                        / "LAST_HIDDEN_CANARY_VERIFIED.json",
                    )
                if os.environ.get("CAMERA_VISION_MEMO", "0") == "1":
                    from g1_reference_spatial.vision_memo import VisionMemo

                    model._vision_memo = VisionMemo(
                        model.backbone.model.model,
                        max_bytes=int(os.environ.get("CAMERA_VISION_MEMO_GIB", "3")) * 2**30,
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
                if (
                    model.config.g1_reference_spatial_normalization_sha256
                    != normalizer.fingerprint()
                ):
                    raise ValueError("Producer normalization differs from checkpoint")
                if json.loads((checkpoint / "feedback_profile.json").read_text()) != profile:
                    raise ValueError("Producer checkpoint namespace differs")
                configure_model_images(model, processor)
                configure_data(data, workers=int(os.environ.get("CAMERA_PRODUCER_WORKERS", "8")))
                if feature_memo is not None:
                    feature_memo.begin(model, model.collator.processor)
                    data._feature_memo = feature_memo
                loaded_step = step

            last_progress = {}

            def progress(value):
                last_progress.update(value)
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
            with (store.root / "SERVICE_METRICS.jsonl").open("a") as metrics:
                metrics.write(
                    json.dumps(dict(at=time.time(), checkpoint_step=step, **last_progress)) + "\n"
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
