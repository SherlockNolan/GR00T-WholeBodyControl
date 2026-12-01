"""Portable current-profile closed-loop suite. Default: preflight only, no GPU."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

from checkpoint import digest, read
from prepare_runtime import prepare
from suite import validate

HERE = Path(__file__).resolve().parent


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["checkpoint", "suite", "runtime-repo", "workspace", "policy-python", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--weights", type=Path, help="Pi0.5 native foundation directory")
    p.add_argument("--tokenizer", type=Path, help="Pi0.5 native SentencePiece file")
    p.add_argument(
        "--vlm-assets", type=Path, help="Relocated GR00T/Psi0 native config/processor directory"
    )
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sim-gpu", type=int, default=1)
    p.add_argument("--port", type=int, default=7967)
    p.add_argument("--worker-port", type=int, default=7968)
    p.add_argument("--duration-s", type=float, default=90)
    p.add_argument("--timeout-s", type=float, default=1800)
    p.add_argument("--run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--render", action="store_true")
    p.add_argument("--admitted", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    for name in [
        "checkpoint",
        "suite",
        "runtime_repo",
        "workspace",
        "policy_python",
        "output",
        "weights",
        "tokenizer",
        "vlm_assets",
    ]:
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    if (
        args.port == args.worker_port
        or min(args.port, args.worker_port) < 1024
        or max(args.port, args.worker_port) > 65535
    ):
        p.error("Choose distinct unprivileged loopback ports")
    suite = validate(read(args.suite))
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "coordinator.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(
        G1_EVAL_WORKSPACE=str(args.workspace), G1_EVAL_POLICY_PYTHON=str(args.policy_python)
    )
    runtime = prepare(args.runtime_repo, args.output / "runtime_code")
    os.environ["G1_EVAL_RUNTIME_REPO"] = str(runtime)
    os.environ["G1_EVAL_SCORER_ROBOT_REPO"] = str(HERE / "scoring_runtime")
    os.environ["G1_EVAL_SCORER"] = str(HERE / "score.py")
    os.environ["G1_EVAL_SCORE_IN_SUBPROCESS"] = "1"
    candidate = args.output / ".native_policy_candidate.json"
    inspect_cmd = [
        str(args.policy_python),
        str(HERE / "worker.py"),
        "--checkpoint",
        str(args.checkpoint),
        "--inspect-output",
        str(candidate),
    ]
    subprocess.run(inspect_cmd, check=True)
    metadata = read(candidate)
    if metadata["backbone"] == "pi05" and (args.weights is None or args.tokenizer is None):
        raise ValueError("Pi0.5 preflight requires --weights and --tokenizer")
    identity = dict(
        suite_sha256=digest(args.suite),
        native_bindings=metadata["bindings"],
        backbone=metadata["backbone"],
        runtime_hashes=read(HERE / "runtime_hashes.json"),
        duration_s=args.duration_s,
        scoring_sha256=digest(HERE / "score.py"),
        evaluator_sha256=digest(HERE / "case_eval.py"),
        adapter_sha256=digest(HERE / "native_policy.py"),
    )
    identity["evaluation_source"] = {
        str(p.relative_to(HERE)): digest(p)
        for p in HERE.rglob("*.py")
        if "tests" not in p.relative_to(HERE).parts
    }
    repo = HERE.parents[1]
    native_roots = {
        "gr00t": ["gr00t"],
        "psi0": ["src/psi"],
        "pi05": ["src/openpi/models_pytorch", "scripts/g1_pi05_parity"],
    }[metadata["backbone"]]
    identity["native_source"] = {
        str(p.relative_to(repo)): digest(p)
        for part in native_roots
        for p in (repo / part).rglob("*.py")
    }
    for key in ["weights", "tokenizer"]:
        path = getattr(args, key)
        if path:
            path = path / "model.safetensors" if path.is_dir() else path
            identity[key] = dict(path=str(path), sha256=digest(path))
    if args.vlm_assets:
        if not (args.vlm_assets / "config.json").is_file():
            raise FileNotFoundError("VLM config.json is missing")
        identity["vlm_assets"] = {
            str(p): digest(p)
            for p in args.vlm_assets.rglob("*")
            if p.is_file() and p.suffix in (".json", ".txt", ".model", ".jinja", ".tiktoken")
        }
    identity_path = args.output / "eval_identity.json"
    if identity_path.exists() and read(identity_path) != identity:
        candidate.unlink()
        raise ValueError(
            "Output belongs to another checkpoint/config/suite; use a new output directory"
        )
    candidate.replace(args.output / "native_policy.json")
    save(identity_path, identity)
    camera_paths = {k: v["path"] for k, v in suite["camera_profiles"].items()}
    save(args.output / "stereo_profiles.json", camera_paths)
    commands = []
    for row in suite["cases"]:
        cmd = [
            sys.executable,
            str(HERE / "case_eval.py"),
            "--camera-profile",
            camera_paths["ego_left"],
            "--stereo-camera-profiles",
            str(args.output / "stereo_profiles.json"),
            "--prepared-manifest",
            row["prepared_manifest"]["path"],
            "--model",
            str(args.checkpoint),
            "--lowlevel",
            suite["lowlevel"]["path"],
            "--output",
            str(args.output / "cases" / row["case_id"]),
            "--seeds",
            str(row["seed"]),
            "--scene-id",
            row["scene_id"],
            "--policy-metadata",
            str(args.output / "native_policy.json"),
            "--worker-port",
            str(args.worker_port),
            "--gpu",
            str(args.gpu),
            "--sim-gpu",
            str(args.sim_gpu),
            "--port",
            str(args.port),
            "--duration-s",
            str(args.duration_s),
            "--timeout-s",
            str(args.timeout_s),
        ]
        for key in ["weights", "tokenizer", "vlm_assets"]:
            if getattr(args, key):
                cmd += ["--" + key.replace("_", "-"), str(getattr(args, key))]
        commands.append((row, cmd))
    save(
        args.output / "commands.json",
        [dict(case_id=row["case_id"], argv=cmd) for row, cmd in commands],
    )
    # Every scene receives the same CPU contract/ABI check before any GPU process.
    if not args.admitted:
        for row, cmd in commands:
            env = case_environment(row, suite)
            subprocess.run(cmd, env=env, check=True)
        save(
            args.output / "preflight.json",
            dict(
                passed=True,
                cases=len(commands),
                backbone=metadata["backbone"],
                current_profile=metadata["profile"],
                gpu_jobs_started=False,
                identity=identity,
            ),
        )
        if not args.run:
            return
        from guard_shared_export_gpu import host_load, overloaded

        for _ in range(3):
            health = host_load()
            if overloaded(health) or health["cpu_percent"] >= 60:
                raise RuntimeError("Evaluation admission deferred: shared host is not healthy")
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--admitted"]
        for gpu in sorted(set([args.gpu, args.sim_gpu])):
            command = [
                sys.executable,
                str(HERE / "guard_shared_export_gpu.py"),
                "--gpu",
                str(gpu),
                "--host-load-guard",
                "--status",
                str(args.output / f"guard_gpu{gpu}.json"),
                "--",
                *command,
            ]
        fcntl.flock(lock, fcntl.LOCK_UN)
        subprocess.run(command, check=True)
        return
    if not args.run:
        raise ValueError("Internal admission flag requires --run")
    results = []
    for row, cmd in commands:
        if args.resume:
            cmd += ["--resume"]
        if args.render:
            cmd += ["--render"]
        subprocess.run([*cmd, "--run"], env=case_environment(row, suite), check=True)
        score = read(args.output / "cases" / row["case_id"] / f"seed_{row['seed']}" / "score.json")
        score["case_id"] = row["case_id"]
        results.append(score)
        counts = {}
        for r in results:
            stat = counts.setdefault(str(r["task_id"]), dict(completed=0, successes=0))
            stat["completed"] += 1
            stat["successes"] += int(r["success"])
        summary = dict(
            completed=len(results),
            expected=len(commands),
            complete=len(results) == len(commands),
            successes=sum(int(r["success"]) for r in results),
            runtime_valid=sum(int(r["runtime_valid"]) for r in results),
            tasks=counts,
            cases=results,
            identity=identity,
        )
        summary["success_rate"] = summary["successes"] / len(results)
        save(args.output / "summary.json", summary)
        if not score["runtime_valid"]:
            raise RuntimeError(
                "Runtime-invalid case; remaining cases not admitted, see per-case artifacts"
            )


def case_environment(row, suite):
    env = os.environ.copy()
    # Remove stale task-specific scoring overrides inherited from earlier jobs.
    for key in list(env):
        if key.startswith("G1_EVAL_OPEN_CONTAINER_PROFILE"):
            env.pop(key)
    for task, record in suite.get("scoring_profiles", {}).items():
        env["G1_EVAL_OPEN_CONTAINER_PROFILE_TASK" + str(task)] = record["path"]
    env.update(
        G1_EVAL_TASK_ID=str(row["task_id"]),
        G1_EVAL_TASK_SEMANTIC=row["task_semantic"],
        G1_EVAL_REQUIRE_VALID_FIRST_CASE="1",
        G1_EVAL_EXPECTED_RUNTIME_PROFILE=read(row["prepared_manifest"]["path"])[
            "mujoco_runtime_profile"
        ],
        G1_EVAL_EXPECTED_CONTACT_PROFILE=read(row["prepared_manifest"]["path"])[
            "physical_contact_profile"
        ],
    )
    return env


if __name__ == "__main__":
    main()
