"""Queue complete Ravenna checkpoints and evaluate them in parallel environments."""

import argparse
import errno
import fcntl
import hashlib
import json
import math
import os
import random
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from itertools import zip_longest
from pathlib import Path
from urllib.parse import urlsplit

from evaluate import (
    REPO,
    gpu_samples,
    launch_policy,
    read_json,
    run,
    save_json,
    start_policy,
    stop_process,
    terminate_on_signal,
    wait_for_policy,
)
from isaac_client import renderer_command, renderer_environment

TIME_LIMIT_S = (90, 180, 250, 340, 420)
TRACKER_14490_SHA = "fb210583679bf024a89e9085b2c4274af3c75fc2ffc27fab6ea71766c3f81e3d"
TRACKER_53000_SHA = "262ee005f26ee455fd1cefb78318a52e911626d70efb6060ff02705cf76efdd7"
TRACKER_53000_DATA_SHA = "0fe41022f748da04fb8ebe9b16685be4704f1ae90fecebd97de3552c997a4bf7"
PATH_ARGS = ("collection", "packed", "scalegen", "scalegen_python", "isaac_python",
             "render_materials", "cosmos", "lowlevel")


def atomic_json(path, data):
    temporary = path.with_name(f".{path.name}.tmp")
    save_json(temporary, data)
    temporary.replace(path)


def validation_suite(packed, seed):
    groups = defaultdict(list)
    with (packed / "manifest.val.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            folder = (packed / item["dense_npz"]).parent
            source = read_json(folder / "episode.json")
            lamps, trays = int(source["lamp_count"]), int(source["tray_count"])
            groups[lamps, trays].append({
                "episode": item["episode_id"], "lamps": lamps, "trays": trays,
                "duration": TIME_LIMIT_S[lamps - 1],
            })
    if set(groups) != {(lamps, trays) for lamps in range(1, 6) for trays in (1, 2)}:
        raise ValueError("Expected all ten Ravenna validation strata")
    rng = random.Random(seed)
    regular, full = [], []
    for group in sorted(groups):
        scenes = sorted(groups[group], key=lambda row: row["episode"])
        full.extend(scenes)
        regular.extend(rng.sample(scenes, k=3))
    return {"seed": seed, "regular": regular, "full": full}


def fixed_rollouts(suite, total):
    """Cover the held-out scenes before sampling an additional seeded rollout."""
    rng = random.Random(suite["seed"])
    groups = defaultdict(list)
    for case in suite["full"]:
        groups[case["lamps"], case["trays"]].append(case)
    strata = list(groups.values())
    rng.shuffle(strata)
    for group in strata:
        rng.shuffle(group)
    scenes = [case for batch in zip_longest(*strata) for case in batch if case is not None]
    seeds = rng.sample(range(1, 2**32), total)
    rollouts = []
    for index, seed in enumerate(seeds):
        repeat, position = divmod(index, len(scenes))
        rollouts.append(scenes[position] | {"repeat": repeat, "seed": seed})
    return rollouts


def case_id(case):
    if "seed" in case:
        return f"{case['episode']}-seed-{case['seed']}"
    return case["episode"]


def tracker_problem(path):
    if path.name == "model_14490.onnx":
        checksums = {path: TRACKER_14490_SHA}
        config = path.parent / "config.yaml"
    else:
        checksums = {
            path: TRACKER_53000_SHA,
            path.with_suffix(".onnx.data"): TRACKER_53000_DATA_SHA,
        }
        config = path.parent.parent / "config.yaml"
    files = (*checksums, path.with_suffix(".onnx.abi.json"), config)
    missing = [str(file) for file in files if not file.is_file()]
    if missing:
        return f"Waiting for the evaluation tracker files: {', '.join(missing)}"
    for file, expected in checksums.items():
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                return f"Evaluation tracker SHA-256 mismatch: {file}"
    return None


def checkpoint_files(checkpoint):
    required = [
        checkpoint / name for name in (
            "CAMERA_RUNTIME_READY.json", "config.json", "processor_config.json",
            "camera_parameters.json", "camera_spatial_normalization.json",
        )
    ]
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        shards = set(read_json(index)["weight_map"].values())
        if not shards or any(Path(name).name != name for name in shards):
            raise ValueError(f"Invalid shard layout in {checkpoint}")
        required += [index, *(checkpoint / path for path in sorted(shards))]
    else:
        required.append(checkpoint / "model.safetensors")
    if any(not path.is_file() or path.stat().st_size == 0 for path in required):
        return None
    return sorted(set(required).union(
        path for path in checkpoint.glob("*.json") if path.name != "trainer_state.json"
    ))


def snapshot_checkpoint(source, destination):
    if destination.is_dir():
        return
    files = checkpoint_files(source)
    if files is None:
        raise FileNotFoundError(f"Checkpoint is incomplete: {source}")
    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        staged.mkdir()
        for file in files:
            target = staged / file.name
            try:
                os.link(file, target)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copy2(file, target)
        staged.replace(destination)


def assign_scenes(cases, gpus, envs_per_gpu):
    slots = [(gpu, env) for env in range(envs_per_gpu) for gpu in gpus]
    assignments = {slot: [] for slot in slots}
    scenes = {slot: set() for slot in slots}
    seconds = dict.fromkeys(slots, 0)
    ordered = sorted(cases, key=lambda row: (-row["duration"], row["episode"], row.get("repeat", 0)))
    for case in ordered:
        available = [slot for slot in slots if case["episode"] not in scenes[slot]]
        slot = min(available, key=lambda item: (len(assignments[item]), seconds[item]))
        assignments[slot].append(case)
        scenes[slot].add(case["episode"])
        seconds[slot] += case["duration"]
    for assigned in assignments.values():
        assigned.sort(key=lambda row: row.get("repeat", 0))
    return assignments


@contextmanager
def resident_renderer(args, attempt):
    log_path = attempt / "logs" / "isaac.log"
    with tempfile.TemporaryDirectory(prefix="ravenna-isaac-") as temp, log_path.open("w") as log:
        path = Path(temp) / "render.sock"
        env = renderer_environment(attempt / "isaac-data")
        env["PYTHONPATH"] = str(args.scalegen / "src")
        child = subprocess.Popen(
            renderer_command(args.isaac_python, args.render_materials, args.gpu)
            + ["--listen", str(path)],
            cwd=attempt, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            yield child, {"socket": str(path), "log": str(log_path)}
        finally:
            stop_process(child)


def worker(plan_path):
    plan = read_json(plan_path)
    args = argparse.Namespace(**plan["args"])
    for name in (*PATH_ARGS, "checkpoint"):
        if getattr(args, name) is not None:
            setattr(args, name, Path(getattr(args, name)))
    attempt = plan_path.parent
    queue = Path(plan["round"]) / "cases"
    locks = queue / ".scene-locks"
    locks.mkdir(parents=True, exist_ok=True)
    shared_port = plan.get("policy_port")
    policy = nullcontext(shared_port) if shared_port is not None else start_policy(
        args, attempt / "logs" / "policy.log"
    )
    with resident_renderer(args, attempt) as (renderer, endpoint):
        with policy as port:
            if shared_port is not None:
                wait_for_policy(None, port, args.timeout)
            deadline = time.monotonic() + args.timeout
            while not Path(endpoint["socket"]).is_socket():
                if renderer.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Resident Isaac renderer startup failed. See {endpoint['log']}")
                time.sleep(0.5)
            lane = plan.get("policy_session")
            print(f"GPU {args.gpu} environment {lane} ready for {len(plan['scenes'])} rollouts", flush=True)
            for case in plan["scenes"]:
                case_root = queue / case_id(case)
                case_root.mkdir(parents=True, exist_ok=True)
                args.episode, args.duration = case["episode"], case["duration"]
                output = case_root / Path(plan.get("attempt", attempt.parent.name)).name
                try:
                    # A scene may appear in the suite twice, with different
                    # seeds. Keep the two physical resets out of concurrent slots.
                    with (locks / f"{args.episode}.lock").open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        print(
                            f"GPU {args.gpu} env {lane}: {case_id(case)} "
                            f"seed={case.get('seed')} duration={args.duration}s",
                            flush=True,
                        )
                        run(
                            args, output=output, resident_policy_port=port, resident_renderer=endpoint,
                            policy_session=lane, evaluation_seed=case.get("seed"),
                        )
                    report = read_json(output / "metrics" / "result.json")
                    if report["lamps_total"] != case["lamps"]:
                        raise ValueError("Physical scorer and validation manifest lamp counts differ")
                    atomic_json(case_root / "result.json", report | {
                        "rollout": case_id(case), "evaluation_seed": case.get("seed"),
                        "gpu": args.gpu, "environment": lane,
                    })
                except Exception:
                    output.mkdir(parents=True, exist_ok=True)
                    (output / "infra-error.log").write_text(traceback.format_exc())
                    if renderer.poll() is not None:
                        raise


class EvalMemoryLow(RuntimeError):
    pass


def require_gpu_memory(gpus, minimum):
    if not minimum:
        return
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    available = dict(tuple(map(int, row.split(","))) for row in output.splitlines())
    low = {gpu: available[gpu] for gpu in gpus if available[gpu] < minimum}
    if low:
        raise EvalMemoryLow(f"Eval paused with free GPU memory {low} MiB, below {minimum} MiB")


def run_workers(args, destination, model, cases, heartbeat=None):
    attempt = destination / f"attempt-{secrets.token_hex(4)}"
    (attempt / "metrics").mkdir(parents=True)
    options = {
        name: str(value) if (value := getattr(args, name)) is not None else None
        for name in PATH_ARGS
    }
    options.update(checkpoint=str(model), timeout=args.timeout, render_device_index=None)
    assignments = {
        slot: scenes for slot, scenes in assign_scenes(cases, args.gpus, args.envs_per_gpu).items()
        if scenes
    }
    active_gpus = sorted({gpu for gpu, _ in assignments})
    save_json(attempt / "schedule.json", [
        {"gpu": gpu, "environment": env, "rollouts": scenes}
        for (gpu, env), scenes in assignments.items()
    ])
    require_gpu_memory(active_gpus, args.min_free_mib)
    with ExitStack() as stack:
        lock = stack.enter_context((args.run_dir / "metrics/evaluation/.ravenna-gpus.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stack.enter_context(gpu_samples(attempt))
        policies = {}
        workers = []
        try:
            for gpu in active_gpus:
                log_dir = attempt / f"gpu-{gpu}" / "logs"
                log_dir.mkdir(parents=True)
                policy_args = argparse.Namespace(
                    gpu=gpu, checkpoint=model, cosmos=args.cosmos,
                )
                policies[gpu] = stack.enter_context(launch_policy(
                    policy_args, log_dir / "policy.log", shared=True,
                ))
            for (gpu, env), scenes in assignments.items():
                slot = attempt / f"gpu-{gpu}" / f"env-{env}"
                (slot / "logs").mkdir(parents=True)
                config = slot / "plan.json"
                save_json(config, {
                    "args": options | {"gpu": gpu}, "round": str(destination),
                    "attempt": str(attempt), "scenes": scenes,
                    "policy_port": policies[gpu][1], "policy_session": env,
                })
                stream = stack.enter_context((slot / "logs" / "worker.log").open("w"))
                process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "worker", str(config)],
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                )
                stack.callback(stop_process, process, 30)
                workers.append((gpu, env, process))
            print(f"Started {len(workers)} environments on {len(policies)} GPUs in {attempt}", flush=True)
            next_check = time.monotonic() + args.poll_seconds
            while any(process.poll() is None for _, _, process in workers):
                require_gpu_memory(active_gpus, args.min_free_mib)
                for gpu, env, process in workers:
                    if process.poll() is None and policies[gpu][0].poll() is not None:
                        process.terminate()
                if heartbeat is not None and time.monotonic() >= next_check:
                    heartbeat()
                    next_check = time.monotonic() + args.poll_seconds
                time.sleep(2)
        finally:
            # Release all evaluation GPU allocations together on a stop or memory limit.
            for process in [item[2] for item in workers] + [item[0] for item in policies.values()]:
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
        for gpu, env, process in workers:
            if process.returncode:
                print(f"GPU {gpu} environment {env} exited with code {process.returncode}", flush=True)
    return attempt


def run_round(args, work, channel, checkpoint, cases):
    destination = work / checkpoint.name
    destination.mkdir(exist_ok=True)
    model = destination / checkpoint.name
    snapshot_checkpoint(checkpoint, model)
    missing = [
        case for case in cases
        if not (destination / "cases" / case_id(case) / "result.json").is_file()
    ]
    if missing:
        run_workers(
            args, destination, model, missing,
            heartbeat=lambda: pending_checkpoints(args, work, channel),
        )
    return destination


def aggregate_metrics(destination, cases):
    completed = []
    faults = 0
    for case in cases:
        root = destination / "cases" / case_id(case)
        path = root / "result.json"
        if path.is_file():
            completed.append((case, read_json(path)))
        faults += sum(1 for _ in root.glob("attempt-*/infra-error.log"))
    metrics = {
        "scenes_completed": len(completed), "scenes_requested": len(cases),
        "infrastructure_failed_attempts": faults,
    }
    if len(completed) != len(cases):
        return metrics, False
    successes = sum(report["success"] for _, report in completed)
    lamps_placed = sum(report["lamps_placed"] for _, report in completed)
    lamps_total = sum(report["lamps_total"] for _, report in completed)
    metrics.update(
        successes=successes, success_rate=successes / len(cases),
        policy_action_rejections=sum(report.get("policy_rejection") is not None for _, report in completed),
        lamps_placed=lamps_placed, lamps_total=lamps_total,
        lamp_placement_rate=lamps_placed / lamps_total,
    )
    groups = defaultdict(list)
    for case, report in completed:
        groups[case["lamps"], case["trays"]].append(report["success"])
    for (lamps, trays), outcomes in sorted(groups.items()):
        metrics[f"success_rate/{lamps}_lamps_{trays}_trays"] = sum(outcomes) / len(outcomes)
    return metrics, True


def watch(args):
    work = args.output_root / args.run_dir.name
    work.mkdir(parents=True, exist_ok=True)
    channel = args.run_dir / "metrics" / "evaluation"
    channel.mkdir(parents=True, exist_ok=True)
    with (channel / ".ravenna-watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watch_locked(args, work, channel)


def pending_checkpoints(args, work, channel):
    pending = {}
    for parent in (args.run_dir, work):
        for path in parent.glob("checkpoint-*"):
            match = re.fullmatch(r"checkpoint-(\d+)", path.name)
            if match is None or (step := int(match[1])) < args.min_step:
                continue
            if (channel / f"closed_loop-{step}.json").is_file():
                continue
            destination = work / path.name / path.name
            if (destination / "CAMERA_RUNTIME_READY.json").is_file():
                pending[step] = destination
            elif parent == args.run_dir and (path / "CAMERA_RUNTIME_READY.json").is_file():
                destination.parent.mkdir(exist_ok=True)
                try:
                    snapshot_checkpoint(path, destination)
                except FileNotFoundError:
                    continue
                print(f"Queued checkpoint {step} in {destination}", flush=True)
                pending[step] = destination
    return pending


def swanlab_target(url):
    parsed = urlsplit(url)
    match = re.fullmatch(r"/@([^/]+)/([^/]+)/runs/([a-zA-Z0-9]+)", parsed.path)
    if parsed.scheme != "https" or parsed.hostname != "swanlab.cn" or match is None:
        raise argparse.ArgumentTypeError("Expected a SwanLab Cloud run URL")
    return match.groups()


def publish_after_training(args, work, channel):
    if args.swanlab_run_url is None:
        return
    final = args.run_dir / "final" / "CAMERA_RUNTIME_READY.json"
    # The current training process owns the run until its final save and flush.
    if not final.is_file() or time.time() - final.stat().st_mtime < 120:
        return
    log = channel.parent / "evaluation.jsonl"
    logged = set()
    if log.is_file():
        with log.open() as stream:
            for line in stream:
                row = json.loads(line)
                if "closed_loop/success_rate" in row:
                    logged.add(row["step"])
    pending = {}
    for path in channel.glob("closed_loop-*.json"):
        step = int(path.stem.removeprefix("closed_loop-"))
        if step not in logged:
            pending[step] = {f"closed_loop/{key}": value for key, value in read_json(path).items()}
    if not pending:
        return

    import swanlab

    for name in ("NO_PROXY", "no_proxy"):
        bypass = os.getenv(name, "").split(",") + ["swanlab.cn", ".swanlab.cn"]
        os.environ[name] = ",".join(dict.fromkeys(item for item in bypass if item))
    workspace, project, run_id = args.swanlab_run_url
    run = swanlab.init(
        mode="online", on_online_error="raise", workspace=workspace, project=project,
        id=run_id, resume="must", name=args.run_dir.name,
        log_dir=str(work / "metrics" / "swanlab"),
    )
    try:
        run.define_metric("closed_loop/*", section_name="Closed-Loop Task Performance")
        for step, metrics in sorted(pending.items()):
            run.log(metrics, step=step)
    finally:
        run.finish()
    with log.open("a") as stream:
        for step, metrics in sorted(pending.items()):
            stream.write(json.dumps({"step": step, **metrics}, allow_nan=False) + "\n")
    print(f"Logged evaluation steps {sorted(pending)} to SwanLab after training", flush=True)


def watch_locked(args, work, channel):
    suite_path = work / "suite.json"
    if suite_path.is_file():
        suite = read_json(suite_path)
        if suite["seed"] != args.seed:
            raise ValueError(f"A validation suite already exists with seed {suite['seed']}")
    else:
        suite = validation_suite(args.packed, args.seed)
        atomic_json(suite_path, suite)
    topology = {
        "gpus": args.gpus, "envs_per_gpu": args.envs_per_gpu,
        "parallel_envs": len(args.gpus) * args.envs_per_gpu,
        "tracker": str(args.lowlevel),
    }
    fixed = None
    if args.rollouts_per_env is not None:
        if args.rollouts_per_env > len(suite["full"]):
            raise ValueError("There must be enough held-out scenes for distinct resets per environment")
        fixed = fixed_rollouts(suite, topology["parallel_envs"] * args.rollouts_per_env)
        topology.update(
            rollouts_per_env=args.rollouts_per_env, rollouts=len(fixed),
            unique_scenes=len({case["episode"] for case in fixed}),
        )
        atomic_json(work / "rollouts.json", {"seed": args.seed, **topology, "cases": fixed})
    last_problem = None
    tracker_verified = False
    print(f"Watching {args.run_dir} on GPUs {args.gpus}, {args.envs_per_gpu} envs per GPU.", flush=True)
    while True:
        checkpoints = pending_checkpoints(args, work, channel)
        try:
            publish_after_training(args, work, channel)
        except Exception:
            traceback.print_exc()
        if not tracker_verified:
            problem = tracker_problem(args.lowlevel)
            if problem is not None:
                if problem != last_problem:
                    print(problem, flush=True)
                    last_problem = problem
                atomic_json(work / "status.json", {
                    "status": "waiting_for_tracker", "detail": problem,
                    "pending_steps": sorted(checkpoints), **topology,
                })
                time.sleep(args.poll_seconds)
                continue
            tracker_verified = True
            print(f"Evaluation tracker verified: {args.lowlevel}", flush=True)
        if not checkpoints:
            atomic_json(work / "status.json", {"status": "waiting_for_checkpoint", **topology})
            time.sleep(args.poll_seconds)
            continue
        step = min(checkpoints)
        checkpoint = checkpoints[step]
        cases = fixed if fixed is not None else suite["full" if step in args.full_step else "regular"]
        atomic_json(work / "status.json", {
            "status": "evaluating", "step": step, "rollouts": len(cases), **topology,
        })
        try:
            round_dir = run_round(args, work, channel, checkpoint, cases)
            metrics, complete = aggregate_metrics(round_dir, cases)
            (round_dir / "metrics").mkdir(exist_ok=True)
            atomic_json(round_dir / "metrics" / "summary.json", metrics)
            print(f"Checkpoint {step}: {metrics['scenes_completed']}/{len(cases)} valid scenes", flush=True)
            if complete:
                if fixed is not None:
                    unique, _ = aggregate_metrics(round_dir, [case for case in fixed if not case["repeat"]])
                    metrics |= {f"unique/{key}": value for key, value in unique.items()}
                    atomic_json(round_dir / "metrics" / "summary.json", metrics)
                elif step in args.full_step:
                    regular, _ = aggregate_metrics(round_dir, suite["regular"])
                    metrics = regular | {f"full/{key}": value for key, value in metrics.items()}
                atomic_json(channel / f"closed_loop-{step}.json", metrics)
                shutil.rmtree(round_dir / checkpoint.name)
                continue
        except EvalMemoryLow as exc:
            print(exc, flush=True)
            atomic_json(work / "status.json", {
                "status": "waiting_for_gpu_memory", "step": step, "detail": str(exc), **topology,
            })
        except Exception:
            traceback.print_exc()
        time.sleep(args.poll_seconds)


def main():
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, terminate_on_signal)
    if len(sys.argv) == 3 and sys.argv[1] == "worker":
        worker(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run_dir", *PATH_ARGS):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=name != "cosmos")
    parser.add_argument("--gpus", nargs="+", type=int, default=[6, 7])
    parser.add_argument("--envs-per-gpu", type=int, choices=(1, 2), default=1)
    parser.add_argument("--rollouts-per-env", type=int, help="Build a fixed suite of this size per environment")
    parser.add_argument("--min-free-mib", type=int, default=8192, help="Free GPU memory reserved for training")
    parser.add_argument("--min-step", type=int, default=10_000)
    parser.add_argument("--full-step", type=int, action="append", default=[50_000])
    parser.add_argument("--poll-seconds", type=float, default=60)
    parser.add_argument("--timeout", type=float, default=1800, help="Per-scene wall-time limit")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--swanlab-run-url", type=swanlab_target, help="Publish late eval metrics after training")
    parser.add_argument("--output-root", type=Path, default=REPO / "outputs" / "ravenna-eval")
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("Select distinct nonnegative GPU indices")
    if args.rollouts_per_env is not None and args.rollouts_per_env < 1:
        parser.error("Rollouts per environment must be positive")
    if args.min_free_mib < 0:
        parser.error("Reserved GPU memory must be nonnegative")
    if not all(math.isfinite(value) and value > 0 for value in (args.poll_seconds, args.timeout)):
        parser.error("Poll and timeout intervals must be positive")
    if not args.run_dir.is_dir():
        parser.error(f"Training run directory is missing: {args.run_dir}")
    for name in ("run_dir", "output_root", *PATH_ARGS):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.absolute())
    watch(args)


if __name__ == "__main__":
    main()
