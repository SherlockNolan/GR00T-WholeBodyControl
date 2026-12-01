"""Parameterize the proven resident-policy queue with immutable prepared scenes.

One lane owns one policy and one simulator at a time. Multiple independent lanes
may use disjoint output roots/ports and an explicitly partitioned suite.
"""

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

from prepare_runtime import prepare
from runtime_contract import create_manifest, validate_camera_profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "suite",
        "model",
        "lowlevel",
        "robot-base",
        "workspace",
        "policy-python",
        "physics-python",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--policy-gpu", type=int, required=True)
    parser.add_argument("--sim-gpu", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--duration-s", type=float, default=90.0)
    parser.add_argument(
        "--run", action="store_true", help="Default writes preflights without GPU jobs"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lease = (output / "coordinator.lock").open("a")
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    suite = json.loads(args.suite.read_text())
    rows = suite["cases"]
    if not rows or len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Need nonempty unique case_id values")
    for row in rows:
        if Path(row["case_id"]).name != row["case_id"]:
            raise ValueError("case_id must be a single filename component")
        prepared = json.loads(Path(row["prepared_manifest"]).read_text())
        for field in (
            "initial_motion_file",
            "scene_mjcf_path",
            "scene_metadata_path",
            "task_plan_file",
        ):
            if not Path(prepared[field]).is_file():
                raise FileNotFoundError(prepared[field])
    runtime = prepare(args.robot_base, output / "runtime_code")
    cameras = {k: Path(v).resolve() for k, v in suite["stereo_profiles"].items()}
    camera_values = {key: json.loads(path.read_text()) for key, path in cameras.items()}
    validate_camera_profiles(args.model, camera_values)
    stereo_file = output / "stereo_profiles.json"
    stereo_file.write_text(
        json.dumps({key: str(path) for key, path in cameras.items()}, indent=2) + "\n"
    )
    manifest_file = output / "runtime_manifest.json"
    if not manifest_file.exists():
        create_manifest(args.model, args.lowlevel, manifest_file)
    env = os.environ.copy()
    env.update(
        G1_EVAL_RUNTIME_REPO=str(runtime),
        G1_EVAL_WORKSPACE=str(args.workspace.resolve()),
        GROOT_SPATIAL_REPO=str(here.parents[1]),
        G1_EVAL_POLICY_PYTHON=str(args.policy_python.resolve()),
        G1_EVAL_EXTRA_PYTHONPATH=str(here),
        G1_EVAL_SCORE_IN_SUBPROCESS="1",
        G1_EVAL_REQUIRE_VALID_FIRST_CASE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        G1_EVAL_PERSISTENT_CAMERA_SCALE="1",
    )
    env["PYTHONPATH"] = (
        f"{here}:{runtime}:{runtime}/humanoidverse/isaac_utils:{here.parents[1]}:"
        f"{here.parents[1] / 'src'}"
    )
    env["PATH"] = str(args.physics_python.resolve().parent) + ":" + env.get("PATH", "")
    commands = []
    for row in rows:
        prepared = json.loads(Path(row["prepared_manifest"]).read_text())
        case_env = env.copy()
        case_env.update(
            G1_EVAL_EXPECTED_CONTACT_PROFILE=prepared["physical_contact_profile"],
            G1_EVAL_EXPECTED_RUNTIME_PROFILE=prepared["mujoco_runtime_profile"],
            G1_EVAL_TASK_ID=str(row["task_id"]),
            G1_EVAL_TASK_SEMANTIC=row["task_semantic"],
        )
        if row.get("open_container_profile"):
            case_env["G1_EVAL_OPEN_CONTAINER_PROFILE_TASK" + str(row["task_id"])] = str(
                Path(row["open_container_profile"]).resolve()
            )
        command = [
            str(args.physics_python.resolve()),
            str(here / "evaluate.py"),
            "--camera-profile",
            str(cameras["ego_left"]),
            "--stereo-camera-profiles",
            str(stereo_file),
            "--prepared-manifest",
            str(Path(row["prepared_manifest"]).resolve()),
            "--model",
            str(args.model.resolve()),
            "--lowlevel",
            str(args.lowlevel.resolve()),
            "--runtime-manifest",
            str(manifest_file),
            "--output",
            str(output / "cases" / row["case_id"]),
            "--seeds",
            str(row["policy_seed"]),
            "--scene-id",
            row["case_id"],
            "--gpu",
            str(args.policy_gpu),
            "--sim-gpu",
            str(args.sim_gpu),
            "--port",
            str(args.port),
            "--duration-s",
            str(args.duration_s),
        ]
        if args.resume:
            command.append("--resume")
        subprocess.run(command, env=case_env, check=True)
        commands.append((row, command, case_env))
    if not args.run:
        print(f"{len(commands)} CPU preflights completed; use --run to execute this suite")
        return
    server = None
    with (output / "policy.log").open("ab", buffering=0) as log:
        try:
            policy_env = dict(env, CUDA_VISIBLE_DEVICES=str(args.policy_gpu))
            policy_env["G1_CAMERA_SPATIAL_DEBUG_DIR"] = str(output / "policy_rejections")
            server = subprocess.Popen(
                [
                    str(args.policy_python.resolve()),
                    "-u",
                    "-m",
                    "g1_reference_spatial.serve",
                    "--model-path",
                    str(args.model.resolve()),
                    "--port",
                    str(args.port),
                ],
                env=policy_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + 900
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Resident policy exited; see policy.log")
                try:
                    with socket.create_connection(("127.0.0.1", args.port), timeout=0.2):
                        break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Policy startup timeout")
                    time.sleep(1)
            results = []
            for row, command, case_env in commands:
                subprocess.run([*command, "--run"], env=case_env, check=True)
                score = json.loads(
                    (
                        output
                        / "cases"
                        / row["case_id"]
                        / f"seed_{row['policy_seed']}"
                        / "score.json"
                    ).read_text()
                )
                results.append({**score, "case_id": row["case_id"], "task_id": row["task_id"]})
                summary = dict(
                    completed=len(results),
                    requested=len(commands),
                    runtime_invalid=sum(not row["runtime_valid"] for row in results),
                    evaluation_invalid=sum(
                        not row.get("evaluation_valid", row["runtime_valid"]) for row in results
                    ),
                    policy_invalid_predictions=sum(
                        row.get("policy_invalid_prediction", False) for row in results
                    ),
                    successes=sum(bool(row["success"]) for row in results),
                    cases=results,
                )
                summary["success_rate"] = summary["successes"] / len(results)
                (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                if not score.get("evaluation_valid", score["runtime_valid"]):
                    raise RuntimeError(
                        "Invalid physical/control-chain case; inspect artifacts before continuing"
                    )
        finally:
            if server is not None and server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


if __name__ == "__main__":
    main()
