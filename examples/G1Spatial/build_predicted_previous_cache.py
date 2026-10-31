#!/usr/bin/env python3
"""Generate detached, causal previous40 from complete model prediction chains.

Run in a separate process on a permitted GPU. Episodes are committed atomically;
training can consume completed episodes while the remainder is generated.
"""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.predicted_previous import _action_array, _align_previous_prediction, _to_observation
from gr00t.data.query_adaptive import atomic_json, dataset_fingerprint
from gr00t.policy.gr00t_policy import Gr00tPolicy
import numpy as np
import torch


KEYS = (
    "g1_spatial_previous_chunk_aligned_action",
    "g1_spatial_previous_chunk_valid_mask",
    "g1_spatial_previous_chunk_available",
)


def wait_for_safe_batch_admission():
    """Pause tensor-batch growth through transient host pressure."""
    import subprocess

    healthy_samples = 0
    last_report = 0.0
    while healthy_samples < 3:
        try:
            row = (
                subprocess.run(
                    ["vmstat", "1", "2"], text=True, capture_output=True, check=True, timeout=10
                )
                .stdout.splitlines()[-1]
                .split()
            )
            cpu = 100 - int(row[14])
            runnable = int(row[0])
            blocked = int(row[1])
            load = os.getloadavg()[0]
            healthy = cpu < 60 and runnable < 96 and blocked < 8 and load < 96
        except (subprocess.SubprocessError, IndexError, ValueError):
            cpu = runnable = blocked = load = None
            healthy = False
        healthy_samples = healthy_samples + 1 if healthy else 0
        if not healthy and time.monotonic() - last_report >= 60:
            print(
                json.dumps(
                    {
                        "event": "batch_admission_wait",
                        "cpu_percent": cpu,
                        "runnable": runnable,
                        "blocked": blocked,
                        "load_1m": load,
                    }
                ),
                flush=True,
            )
            last_report = time.monotonic()
        if healthy_samples < 3:
            time.sleep(5 if healthy else 10)


def build(args, checkpoint):
    from gr00t.data.predicted_previous import validate_cache_state_contract

    # A checkpoint must have all indexed weight shards and processor metadata.
    index = checkpoint / "model.safetensors.index.json"
    files = (
        sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if index.exists()
        else ["model.safetensors"]
    )
    signature = {
        "path": str(checkpoint.resolve()),
        "config": hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
        "weights": [
            (f, (checkpoint / f).stat().st_size, (checkpoint / f).stat().st_mtime_ns) for f in files
        ],
        "seed": args.seed,
        "denoising_steps": args.denoising_steps,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    generation = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT, model_path=str(checkpoint), device=args.device
    )
    if not policy.model.action_head.config.g1_spatial_absolute_previous40:
        raise ValueError("Cache requires dense absolute previous40 checkpoint")
    if getattr(policy.model.action_head.config, "g1_spatial_rtc_enabled", False):
        raise ValueError(
            "RTC prediction prefixes require --rolling --requests-path; dataset-wide generation is disabled"
        )
    policy.model.action_head.num_inference_timesteps = args.denoising_steps
    policy.model.action_head.config.g1_spatial_project_quat_actions = True
    policy.model.action_head.config.g1_spatial_project_quat_each_denoising_step = True
    configs = deepcopy(policy.modality_configs)
    for key in KEYS:
        if key not in configs["action"].metadata_keys:
            raise ValueError(f"Checkpoint lacks {key}")
    manifest = {
        "schema": "g1_predicted_previous_v1",
        "generation": generation,
        "checkpoint": signature,
        "complete": True,
        "denoising_steps": args.denoising_steps,
        "datasets": {},
    }
    jobs = []
    for dataset in args.dataset_path:
        validate_cache_state_contract(policy.model.action_head.config, configs, dataset)
        fingerprint = dataset_fingerprint(dataset)
        if fingerprint in manifest["datasets"]:
            raise ValueError("Duplicate dataset fingerprint")
        episodes = [
            json.loads(s) for s in (dataset / "meta/episodes.jsonl").read_text().splitlines()
        ]
        loader = LeRobotEpisodeLoader(str(dataset), configs)
        order = np.random.default_rng(args.seed).permutation(len(episodes))
        manifest["datasets"][fingerprint] = {"episodes": [], "total_episodes": len(episodes)}
        jobs.append((fingerprint, loader, episodes, order))
    args.output.mkdir(parents=True, exist_ok=True)
    # Uniformly interleave datasets and randomized episodes, with no phase rules.
    for order_index in range(max(len(j[3]) for j in jobs)):
        if args.episodes_per_dataset is not None and order_index >= args.episodes_per_dataset:
            break
        for fingerprint, loader, episodes, order in jobs:
            if order_index >= len(order):
                continue
            episode = int(order[order_index])
            path = args.output / generation / fingerprint / f"episode_{episode:06d}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            tr = loader[episode]
            length = len(tr)
            previous = np.zeros((length, 40, 62), np.float32)
            mask = np.zeros((length, 40), np.float32)
            available = np.zeros((length, 1), np.float32)
            steps = np.asarray(tr["g1_spatial_v2_query_control_step"], dtype=np.int64)
            if len(steps) > 1 and not np.all(np.diff(steps) == 20):
                raise ValueError("Feedback cache requires consecutive 20-tick queries")
            last = None
            lastmask = None
            oldroot = oldyaw = None
            for step in range(length):
                sd = extract_step_data(
                    tr, step, configs, EmbodimentTag.NEW_EMBODIMENT, allow_padding=True
                )
                root = np.asarray(sd.metadata["g1_spatial_v2_query_root_xyz"], np.float32).reshape(
                    3
                )
                yaw = float(
                    np.asarray(sd.metadata["g1_spatial_v2_query_root_heading_yaw"]).reshape(-1)[0]
                )
                if last is not None:
                    previous[step], mask[step] = _align_previous_prediction(
                        last, oldroot, oldyaw, root, yaw
                    )
                    mask[step] = lastmask[20:60]
                    available[step] = float(mask[step].any())
                for key, values in zip(KEYS, (previous, mask, available)):
                    sd.metadata[key] = values[step]
                torch.manual_seed(args.seed + episode * 1000 + step)
                with torch.inference_mode():
                    action, _ = policy.get_action(_to_observation(sd, configs))
                last = _action_array(action)
                oldroot = root
                oldyaw = yaw
                lastmask = np.asarray(
                    sd.metadata["g1_spatial_v2_action_valid_mask"], np.float32
                ).reshape(60)
                if not np.isfinite(last).all():
                    raise FloatingPointError("Non-finite cache prediction")
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
            os.close(fd)
            try:
                np.savez_compressed(
                    tmp,
                    previous=previous,
                    mask=mask,
                    available=available,
                    fingerprint=np.asarray(fingerprint),
                )
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            manifest["datasets"][fingerprint]["episodes"].append(episode)
            atomic_json(args.output / "manifest.json", manifest)
            print(
                json.dumps(
                    {
                        "generation": generation,
                        "dataset": fingerprint,
                        "episode": episode,
                        "queries": length,
                    }
                ),
                flush=True,
            )
    del policy
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def rolling(args):
    from gr00t.data.self_forcing_anchor import CONTRACT, check_manifest, enabled

    forcing = enabled()
    if forcing and not args.requests_path:
        raise ValueError("Self-forcing requires a new demand-cache namespace")
    import gc

    from gr00t.data.rolling_previous import (
        commit_episode,
        latest_ready_checkpoint,
        run_episode_batch,
        upgrade_manifest,
    )

    checkpoint = latest_ready_checkpoint(args.watch_checkpoints, args.model_path)
    policy = None
    loaded = None
    commits = 0
    current_batch = args.initial_batch_size if args.ramp_batch else args.batch_size
    tuning = {}
    tuning_done = not args.autotune_batch
    best_batch = current_batch
    best_rate = 0.0
    plateaus = 0
    rng = np.random.default_rng(args.seed)
    catalog = []
    # Loaders are constructed once after processor configuration is available.
    jobs = None
    while True:
        newest = latest_ready_checkpoint(args.watch_checkpoints, checkpoint)
        if loaded != newest:
            if policy is not None:
                del policy
                gc.collect()
                torch.cuda.empty_cache()
            checkpoint = newest
            index = checkpoint / "model.safetensors.index.json"
            files = (
                sorted(set(json.loads(index.read_text())["weight_map"].values()))
                if index.exists()
                else ["model.safetensors"]
            )
            checkpoint_step = int(checkpoint.name.split("-")[-1])
            if args.bootstrap_step_zero and checkpoint.resolve() == args.model_path.resolve():
                # A bootstrap from another experiment can have a numerically
                # larger step than every checkpoint in this new run. Treat its
                # freshness as step zero so the new policy can refresh it.
                checkpoint_step = 0
            signature = {
                "path": str(checkpoint.resolve()),
                "step": checkpoint_step,
                "config": hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
                "weights": [
                    (f, (checkpoint / f).stat().st_size, (checkpoint / f).stat().st_mtime_ns)
                    for f in files
                ],
                "seed": args.seed,
                "denoising_steps": args.denoising_steps,
                "generator_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                    + Path(__file__)
                    .parents[2]
                    .joinpath("gr00t/data/rolling_previous.py")
                    .read_bytes()
                ).hexdigest(),
                "batch_size": args.batch_size,
            }
            if forcing:
                signature["self_forcing_anchor"] = CONTRACT
                signature["self_forcing_code_sha256"] = hashlib.sha256(
                    Path(__file__)
                    .parents[2]
                    .joinpath("gr00t/data/self_forcing_anchor.py")
                    .read_bytes()
                ).hexdigest()
            generation = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[
                :24
            ]
            policy = Gr00tPolicy(
                embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                model_path=str(checkpoint),
                device=args.device,
            )
            if not policy.model.action_head.config.g1_spatial_absolute_previous40:
                raise ValueError("Rolling cache requires absolute previous40 checkpoint")
            rtc = bool(getattr(policy.model.action_head.config, "g1_spatial_rtc_enabled", False))
            if rtc and (
                not args.requests_path
                or getattr(policy.model.action_head.config, "g1_spatial_query_anchor_source", None)
                != "reference_pelvis"
            ):
                raise ValueError(
                    "RTC prefixes require demand-only generation and reference-pelvis dataset anchors"
                )
            policy.model.action_head.num_inference_timesteps = args.denoising_steps
            policy.model.action_head.config.g1_spatial_project_quat_actions = True
            policy.model.action_head.config.g1_spatial_project_quat_each_denoising_step = True
            configs = deepcopy(policy.modality_configs)
            if not all(k in configs["action"].metadata_keys for k in KEYS):
                raise ValueError("Rolling checkpoint missing previous40 inputs")
            from gr00t.data.predicted_previous import validate_cache_state_contract

            for dataset in args.dataset_path:
                validate_cache_state_contract(policy.model.action_head.config, configs, dataset)
            if jobs is None:
                jobs = {}
                for dataset in args.dataset_path:
                    fingerprint = dataset_fingerprint(dataset)
                    if fingerprint in jobs:
                        raise ValueError("Duplicate dataset fingerprint")
                    episodes = [
                        json.loads(line)
                        for line in (dataset / "meta/episodes.jsonl").read_text().splitlines()
                    ]
                    jobs[fingerprint] = (LeRobotEpisodeLoader(str(dataset), configs), len(episodes))
                if not args.requests_path:
                    for i in range(max(total for loader, total in jobs.values())):
                        for fingerprint, (loader, total) in jobs.items():
                            if i < total:
                                catalog.append((fingerprint, i))
                    # Legacy full-cache mode only. Demand mode never enumerates
                    # the dataset as an inference backlog.
                    orders = {
                        fp: rng.permutation(total).tolist() for fp, (loader, total) in jobs.items()
                    }
                    catalog = [(fp, orders[fp][i]) for fp, i in catalog]
            args.output.mkdir(parents=True, exist_ok=True)
            manifest_path = args.output / "manifest.json"
            if manifest_path.exists():
                manifest = upgrade_manifest(json.loads(manifest_path.read_text()))
                check_manifest(manifest)
                if set(manifest["datasets"]) != set(jobs):
                    raise ValueError("Rolling dataset identity changed")
                if manifest.get("denoising_steps") != args.denoising_steps:
                    raise ValueError("Cache denoising settings changed")
                if forcing and not rtc:
                    from gr00t.data.demand_previous import previous40_cache_contract

                    if manifest.get("previous_conditioning") != previous40_cache_contract():
                        raise ValueError("Previous40 condition-token cache mode mismatch")
                    if manifest.get("feedback_requests_path") != str(args.requests_path.resolve()):
                        raise ValueError("Previous40 cache belongs to another request namespace")
                if rtc:
                    from gr00t.data.demand_previous import rtc_cache_contract

                    if manifest.get("rtc_prefix_conditioning") != rtc_cache_contract():
                        raise ValueError(
                            "Historical previous cache cannot bootstrap RTC prefix injection; use a fresh root"
                        )
                    if manifest.get("feedback_requests_path") != str(args.requests_path.resolve()):
                        raise ValueError("RTC cache belongs to another training request namespace")
            else:
                manifest = {
                    "schema": "g1_predicted_previous_v2",
                    "generation": generation,
                    "checkpoint": signature,
                    "complete": True,
                    "denoising_steps": args.denoising_steps,
                    "datasets": {
                        fp: {"episodes": [], "entries": {}, "total_episodes": total}
                        for fp, (loader, total) in jobs.items()
                    },
                }
                if rtc:
                    from gr00t.data.demand_previous import rtc_cache_contract

                    manifest["rtc_prefix_conditioning"] = rtc_cache_contract()
                    manifest["feedback_requests_path"] = str(args.requests_path.resolve())
                if forcing:
                    manifest["self_forcing_anchor"] = dict(CONTRACT)
                    manifest["feedback_requests_path"] = str(args.requests_path.resolve())
                    if not rtc:
                        from gr00t.data.demand_previous import previous40_cache_contract

                        manifest["previous_conditioning"] = previous40_cache_contract()
                atomic_json(manifest_path, manifest)
            if args.requests_path:
                manifest["feedback_policy"] = dict(
                    mode="upcoming_shards", latest_checkpoint_step=signature["step"]
                )
                atomic_json(manifest_path, manifest)
            loaded = checkpoint
            print(
                json.dumps(
                    {
                        "event": "model_loaded",
                        "checkpoint_step": signature["step"],
                        "batch_size": current_batch,
                        "coverage_episodes": sum(
                            len(d["episodes"]) for d in manifest["datasets"].values()
                        ),
                    }
                ),
                flush=True,
            )
        # Prefer ungenerated and older episodes; never reset completed coverage.
        from itertools import zip_longest

        missing = [
            item for item in catalog if str(item[1]) not in manifest["datasets"][item[0]]["entries"]
        ]
        stale = [
            item
            for item in catalog
            if str(item[1]) in manifest["datasets"][item[0]]["entries"]
            and manifest["datasets"][item[0]]["entries"][str(item[1])]["checkpoint_step"]
            < signature["step"]
        ]
        stale.sort(
            key=lambda item: manifest["datasets"][item[0]]["entries"][str(item[1])][
                "checkpoint_step"
            ]
        )
        # Expand coverage and refresh old predictions together, so missing
        # episodes cannot starve already committed entries of new model feedback.
        pending = [
            item for pair in zip_longest(missing, stale) for item in pair if item is not None
        ]
        if args.requests_path:
            from gr00t.data.demand_previous import requested_jobs

            request_details = requested_jobs(
                args.requests_path,
                jobs,
                manifest,
                signature["step"],
                details=True,
                ignore_other_datasets=args.ignore_other_datasets,
            )
            pending = list(request_details)
            # One divergent lane must not kill or starve other independent chains.
            # Retry that episode only after a new checkpoint is admitted.
            from gr00t.data.rolling_previous import unrejected_jobs

            pending = unrejected_jobs(pending, manifest, signature["step"])
        if args.autotune_batch and not tuning_done:
            # Repeat the same representative episode prefix for each size;
            # this makes the two measurements comparable and independent of coverage.
            pending = catalog[:current_batch]
        if not pending:
            if not args.watch_checkpoints:
                return
            time.sleep(min(args.poll_seconds, 5) if args.requests_path else args.poll_seconds)
            continue
        block = pending[: args.refresh_episodes]
        if args.requests_path:
            # Bound service latency as well as lane count: a full 128-lane
            # group can outlive the lookahead window on long trajectories.
            query_budget_limit = int(os.environ.get("G1_SPATIAL_FEEDBACK_QUERY_BUDGET", "6000"))
            if query_budget_limit < 1:
                raise ValueError("G1_SPATIAL_FEEDBACK_QUERY_BUDGET must be positive")
            bounded = []
            query_budget = 0
            for fp, ep in block:
                length = min(
                    int(jobs[fp][0].episode_lengths[ep]),
                    request_details[(fp, ep)]["through_query"] + 1,
                )
                if bounded and query_budget + length > query_budget_limit:
                    break
                bounded.append((fp, ep))
                query_budget += length
            block = bounded
        for start in range(0, len(block), current_batch):
            selected = block[start : start + current_batch]
            if args.max_commits is not None:
                selected = selected[: args.max_commits - commits]
            if not selected:
                return
            query_limits = (
                {item: request_details[item]["through_query"] for item in selected}
                if args.requests_path
                else None
            )
            signature = dict(
                signature,
                batch_size=current_batch,
                selected_episodes=selected,
                query_limits=[(*item, query_limits[item]) for item in selected]
                if query_limits
                else None,
            )
            generation = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[
                :24
            ]
            if args.requests_path:
                print(
                    json.dumps(
                        {
                            "event": "demand_batch_started",
                            "checkpoint_step": signature["step"],
                            "live_jobs": len(pending),
                            "selected_episodes": len(selected),
                            "causal_queries": sum(
                                min(
                                    int(jobs[fp][0].episode_lengths[ep]), query_limits[(fp, ep)] + 1
                                )
                                for fp, ep in selected
                            ),
                        }
                    ),
                    flush=True,
                )
            batch_started = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            batch = [(fp, ep, jobs[fp][0][ep]) for fp, ep in selected]
            load_seconds = time.monotonic() - batch_started

            def commit(fp, ep, previous, mask, available, query_anchors=None, through_query=None):
                nonlocal commits
                commit_episode(
                    args.output,
                    manifest,
                    signature,
                    generation,
                    fp,
                    ep,
                    previous,
                    mask,
                    available,
                    through_query=through_query
                    if through_query is not None
                    else (query_limits[(fp, ep)] if query_limits else None),
                    query_anchors=query_anchors,
                )
                commits += 1
                print(
                    json.dumps(
                        {
                            "event": "episode_committed",
                            "generation": generation,
                            "checkpoint_step": signature["step"],
                            "dataset": fp,
                            "episode": ep,
                            "queries": min(len(previous), through_query + 1)
                            if through_query is not None
                            else (
                                min(len(previous), query_limits[(fp, ep)] + 1)
                                if query_limits
                                else len(previous)
                            ),
                            "partial_prefix": through_query is not None,
                            "stored_queries": len(previous),
                            "coverage_episodes": sum(
                                len(d["episodes"]) for d in manifest["datasets"].values()
                            ),
                        }
                    ),
                    flush=True,
                )

            def on_invalid(record):
                record = dict(record, checkpoint_step=signature["step"], at=time.time())
                key = f"{signature['step']}:{record['dataset']}:{record['episode']}"
                manifest.setdefault("rejected_self_forcing", {})[key] = record
                atomic_json(args.output / "manifest.json", manifest)
                print(json.dumps(dict(event="lane_rejected", **record)), flush=True)

            metrics = run_episode_batch(
                policy,
                configs,
                batch,
                args.seed,
                extract_step_data,
                _to_observation,
                _align_previous_prediction,
                EmbodimentTag.NEW_EMBODIMENT,
                commit,
                query_limits=query_limits,
                on_invalid=on_invalid if forcing else None,
            )
            total_seconds = time.monotonic() - batch_started
            metrics.update(
                load_seconds=load_seconds,
                total_seconds=total_seconds,
                end_to_end_queries_per_second=metrics["queries"] / total_seconds,
                gpu_peak_allocated_mib=torch.cuda.max_memory_allocated() / 1048576,
                gpu_peak_reserved_mib=torch.cuda.max_memory_reserved() / 1048576,
            )
            print(
                json.dumps(
                    {
                        "event": "batch_complete",
                        "batch_size": len(batch),
                        "checkpoint_step": signature["step"],
                        **metrics,
                        "queries_per_second": metrics["queries"] / metrics["seconds"],
                    }
                ),
                flush=True,
            )
            del batch
            if args.max_commits is not None and commits >= args.max_commits:
                return
            if args.autotune_batch and not tuning_done and len(selected) == current_batch:
                samples = tuning.setdefault(current_batch, [])
                samples.append(metrics)
                if len(samples) >= 2:
                    rate = sum(m["queries"] for m in samples) / sum(
                        m["total_seconds"] for m in samples
                    )
                    gain = rate / best_rate - 1 if best_rate else None
                    if rate > best_rate:
                        if gain is not None:
                            plateaus = plateaus + 1 if gain < 0.03 else 0
                        best_batch = current_batch
                        best_rate = rate
                    else:
                        plateaus += 1
                    peak = max(m["gpu_peak_reserved_mib"] for m in samples)
                    next_batch = min(args.batch_size, current_batch * 2)
                    # Conservative memory extrapolation before admitting a larger tensor batch.
                    predicted_peak = peak * (next_batch / current_batch) * 1.25
                    stop = next_batch == current_batch or plateaus >= 2 or predicted_peak >= 90000
                    result = dict(
                        event="batch_search",
                        tested_batch=current_batch,
                        rate=rate,
                        gain=gain,
                        best_batch=best_batch,
                        best_rate=best_rate,
                        plateaus=plateaus,
                        predicted_next_peak_mib=predicted_peak,
                        complete=stop,
                        samples={
                            str(k): {
                                "queries": sum(m["queries"] for m in v),
                                "total_seconds": sum(m["total_seconds"] for m in v),
                                "gpu_peak_reserved_mib": max(m["gpu_peak_reserved_mib"] for m in v),
                            }
                            for k, v in tuning.items()
                        },
                    )
                    atomic_json(args.output.parent / "batch_search.json", result)
                    print(json.dumps(result), flush=True)
                    if stop:
                        tuning_done = True
                        current_batch = best_batch
                        print(
                            json.dumps(
                                dict(
                                    event="batch_selected", batch_size=current_batch, rate=best_rate
                                )
                            ),
                            flush=True,
                        )
                    else:
                        wait_for_safe_batch_admission()
                        current_batch = next_batch
                        print(
                            json.dumps(dict(event="batch_admitted", batch_size=current_batch)),
                            flush=True,
                        )
                    break
            if args.ramp_batch and not args.autotune_batch and current_batch < args.batch_size:
                # A single context; measure healthy host samples before enlarging tensors.
                wait_for_safe_batch_admission()
                next_batch = min(args.batch_size, current_batch * 2)
                free, total = torch.cuda.mem_get_info()
                reserved = torch.cuda.memory_reserved()
                predicted = reserved * (next_batch / current_batch) * 1.15
                # Leave8GiB beyond current co-tenant allocations, cap this
                # producer at110GiB. Stay at the last healthy measured batch.
                if predicted > min(110 * 1024**3, free + reserved - 8 * 1024**3):
                    args.batch_size = current_batch
                    print(
                        json.dumps({"event": "batch_ramp_memory_cap", "batch_size": current_batch}),
                        flush=True,
                    )
                else:
                    current_batch = next_batch
                print(
                    json.dumps({"event": "batch_admitted", "batch_size": current_batch}), flush=True
                )
                # Recalculate the remaining selection after changing batch size.
                break
            # New checkpoint admission happens at the group boundary; each episode
            # completes under one model, and old per-episode entries remain usable.
            if latest_ready_checkpoint(args.watch_checkpoints, checkpoint) != checkpoint:
                break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--requests-path", type=Path)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--dataset-path", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--denoising-steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--episodes-per-dataset", type=int)
    p.add_argument(
        "--watch-checkpoints",
        type=Path,
        help="After bootstrap, poll this training output for newly completed checkpoints",
    )
    p.add_argument(
        "--bootstrap-step-zero",
        action="store_true",
        help="Rank an external bootstrap checkpoint below this run's checkpoints",
    )
    p.add_argument("--poll-seconds", type=int, default=30)
    p.add_argument("--rolling", action="store_true")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--refresh-episodes", type=int, default=32)
    p.add_argument("--max-commits", type=int)
    p.add_argument("--ramp-batch", action="store_true")
    p.add_argument("--autotune-batch", action="store_true")
    p.add_argument("--initial-batch-size", type=int, default=1)
    p.add_argument(
        "--ignore-other-datasets",
        action="store_true",
        help="Allow disjoint generator lanes to share a demand request directory",
    )
    args = p.parse_args()
    if (
        args.denoising_steps < 1
        or args.poll_seconds < 1
        or (args.episodes_per_dataset is not None and args.episodes_per_dataset < 1)
    ):
        raise ValueError("Invalid cache generation limits")
    torch.set_num_threads(2)
    if (
        args.batch_size < 1
        or not 1 <= args.initial_batch_size <= args.batch_size
        or args.refresh_episodes < args.batch_size
    ):
        raise ValueError("Invalid rolling batch limits")
    from gr00t.data.self_forcing_anchor import enabled

    if enabled() and (not args.rolling or not args.requests_path):
        raise ValueError("Self-forcing requires rolling demand generation")
    if args.rolling:
        rolling(args)
        return
    build(args, args.model_path)
    seen = {str(args.model_path.resolve())}
    while args.watch_checkpoints:
        candidates = sorted(
            args.watch_checkpoints.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[-1])
        )
        ready = []
        for path in candidates:
            state = path / "trainer_state.json"
            if str(path.resolve()) in seen or not state.exists():
                continue
            try:
                data = json.loads(state.read_text())
                if data["global_step"] != int(path.name.split("-")[-1]):
                    continue
                if not (path / "config.json").exists() or not (
                    (path / "processor_config.json").exists()
                    or (path / "processor/processor_config.json").exists()
                ):
                    continue
                sizes = [
                    (f.name, f.stat().st_size, f.stat().st_mtime_ns)
                    for f in path.glob("*.safetensors")
                ]
                if not sizes:
                    continue
                time.sleep(2)
                if sizes != [
                    (f.name, f.stat().st_size, f.stat().st_mtime_ns)
                    for f in path.glob("*.safetensors")
                ]:
                    continue
                ready.append(path)
            except (ValueError, KeyError, OSError, json.JSONDecodeError):
                continue
        if ready:
            build(args, ready[-1])
            seen.update(str(p.resolve()) for p in ready)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
