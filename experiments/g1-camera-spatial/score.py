#!/usr/bin/env python3
"""Score multi-seed Spatial VLA rollouts with their authored physical contracts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

WORKSPACE = Path(os.environ.get("G1_EVAL_WORKSPACE", Path(__file__).resolve().parents[3]))
CURRENT_ROBOT_REPO = WORKSPACE / "vla-humanoid"
COLLECTION_ROBOT_REPO = WORKSPACE / "collection_scaleup_20260908" / "vla-humanoid"
ROBOT_REPO = (
    CURRENT_ROBOT_REPO
    if (CURRENT_ROBOT_REPO / "humanoidverse" / "task_generation" / "physical_success.py").is_file()
    else COLLECTION_ROBOT_REPO
)
ROBOT_REPO = Path(os.environ.get("G1_EVAL_SCORER_ROBOT_REPO", str(ROBOT_REPO)))
# Current collection gate correction in a private copy; base scorer stays intact.
_private_scoring_root = Path(__file__).resolve().parent / "scoring_runtime"
if _private_scoring_root.is_dir():
    ROBOT_REPO = _private_scoring_root
sys.path.insert(0, str(ROBOT_REPO))

from humanoidverse.task_generation.physical_success import (  # noqa: E402
    evaluate_compiled_task_replay,
)


def _latest_rollout_pair(directory: Path) -> tuple[Path | None, Path | None, int]:
    """Select the final complete rollout attempt from a retrying case.

    A case can legitimately auto-reset and retry while retaining every earlier
    rollout.  ``actual_replay.*`` is overwritten by the final attempt, so the
    matching rollout is the latest timestamped stem shared by NPZ and JSON.
    """

    npz_by_stem = {path.stem: path for path in directory.glob("*.npz")}
    json_by_stem = {path.stem: path for path in directory.glob("*.json")}
    complete_stems = sorted(npz_by_stem.keys() & json_by_stem.keys())
    if not complete_stems:
        return None, None, 0
    final_stem = complete_stems[-1]
    return npz_by_stem[final_stem], json_by_stem[final_stem], len(complete_stems)


def _score_case(case_dir: Path, audit_output: Path | None = None) -> dict[str, Any]:
    case = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    returncode_path = case_dir / "returncode.txt"
    returncode = int(returncode_path.read_text().strip()) if returncode_path.is_file() else None
    rollout_npz, rollout_json, rollout_attempt_count = _latest_rollout_pair(case_dir / "rollout")
    required = {
        "actual_replay_npz": case_dir / "actual_replay.npz",
        "actual_replay_mjb": case_dir / "actual_replay.mjb",
        "task_plan": case_dir / "runtime" / "interactive_task_segments.runtime.json",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if rollout_npz is None:
        missing.append("complete_rollout_npz")
    if rollout_json is None:
        missing.append("complete_rollout_json")

    audit: dict[str, Any]
    if missing:
        audit = {"available": False, "reason": "missing_artifacts", "missing": missing}
    else:
        if int(case["task_id"]) == 7:
            profile_script = (
                WORKSPACE / "experiments/agent_diverse_skills_20261010/audit_floor_box.py"
            )
            extra = [] if audit_output is None else ["--output-dir", str(audit_output)]
            subprocess.run(
                [
                    sys.executable,
                    str(ROBOT_REPO / "scripts/audit_g1_task7_floor_box.py"),
                    str(case_dir),
                    "--source-audit-script",
                    str(profile_script),
                    "--execution-mode",
                    "vla_closed_loop",
                    *extra,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            audit = json.loads(
                ((audit_output or case_dir) / "task7_acceptance_vla_closed_loop.json").read_text()
            )
            audit.update(available=True, passed=bool(audit["accepted"]))
        else:
            audit = evaluate_compiled_task_replay(case_dir, verify_completion=True)

    replay_finite = False
    replay_steps = 0
    initialization_audit = None
    if required["actual_replay_npz"].is_file():
        with np.load(required["actual_replay_npz"], allow_pickle=False) as replay:
            qpos = np.asarray(replay["qpos"], dtype=np.float64)
            replay_steps = int(len(qpos))
            replay_finite = bool(qpos.ndim == 2 and len(qpos) and np.isfinite(qpos).all())
            if case.get("robot_spawn_variant") and replay_finite:
                from scipy.spatial.transform import Rotation

                expected = case["expected_robot_spawn"]
                expected_yaw = Rotation.from_quat(
                    np.array(expected["quaternion_wxyz"])[[1, 2, 3, 0]]
                ).as_euler("xyz")[2]
                actual_yaw = Rotation.from_quat(qpos[0, 3:7][[1, 2, 3, 0]]).as_euler("xyz")[2]
                xy_error = float(np.linalg.norm(qpos[0, :2] - np.array(expected["xyz"][:2])))
                yaw_error = float(
                    abs(
                        np.arctan2(
                            np.sin(actual_yaw - expected_yaw), np.cos(actual_yaw - expected_yaw)
                        )
                    )
                )
                initialization_audit = {
                    "actual_first_xyz": qpos[0, :3].tolist(),
                    "actual_first_yaw_rad": float(actual_yaw),
                    "xy_error_m": xy_error,
                    "yaw_error_rad": yaw_error,
                    "passed": bool(xy_error <= 0.05 and yaw_error <= np.deg2rad(3)),
                }

    runtime_log = case_dir / "runtime.log"
    runtime_text = (
        runtime_log.read_text(encoding="utf-8", errors="replace") if runtime_log.is_file() else ""
    )
    rollout_metadata: dict[str, Any] = {}
    if rollout_json is not None:
        rollout_metadata = json.loads(rollout_json.read_text(encoding="utf-8"))
    vla_submit_count = int(rollout_metadata.get("vla_submit_count", 0) or 0)
    vla_receive_count = int(rollout_metadata.get("vla_receive_count", 0) or 0)
    fail_closed = "[g1-vla-v2] fail-closed:" in runtime_text
    control_chain_valid = bool(vla_submit_count > 0 and vla_receive_count > 0 and not fail_closed)
    observation_quality = {
        "discarded_frames": runtime_text.count("Discarded corrupt GR00T ego frame"),
        "stale_frame_fallbacks": runtime_text.count("Reusing the previous valid GR00T ego frame"),
        "missing_valid_frames": runtime_text.count("No valid GR00T ego frame is available"),
    }
    observations_valid = not (
        observation_quality["stale_frame_fallbacks"] or observation_quality["missing_valid_frames"]
    )
    initialization_valid = initialization_audit is None or initialization_audit["passed"]
    selected_profile = os.environ.get(
        "G1_EVAL_OPEN_CONTAINER_PROFILE_TASK" + str(case["task_id"]),
        os.environ.get("G1_EVAL_OPEN_CONTAINER_PROFILE"),
    )
    if selected_profile and audit.get("available") and replay_finite:
        import mujoco
        from humanoidverse.task_generation.layout_majority_geometry import evaluate_majority
        from humanoidverse.task_generation.open_container_majority import SCHEMA

        profile = json.loads(Path(selected_profile).read_text())
        if profile["schema"] != SCHEMA:
            raise ValueError("Unknown explicit evaluation profile")
        terminal = audit["terminal_check"]
        frame = terminal.get("containment_frame")
        if frame not in ("world", "object"):
            raise ValueError("Unknown declared opening frame")
        opening_body = terminal.get("containment_body") if frame == "object" else None
        if frame == "object" and not opening_body:
            raise ValueError("Missing physical opening body")
        bounds = terminal["required_bounds_containment_frame"]
        model = mujoco.MjModel.from_binary_path(str(required["actual_replay_mjb"]))
        data = mujoco.MjData(model)
        data.qpos[:] = qpos[-1]
        mujoco.mj_forward(model, data)
        majority = evaluate_majority(
            model=model,
            data=data,
            replay_qpos=qpos,
            object_body=profile["object_body"],
            container_body=profile["container_body"],
            lower=bounds["min"],
            upper=bounds["max"],
            minimum_fraction=profile["minimum_fraction"],
            window=profile["terminal_window_frames"],
            maximum_displacement=profile["maximum_displacement_m"],
            tolerance_m=profile["floor_tolerance_m"],
            opening_body=opening_body,
        )
        legacy = audit
        audit = dict(
            available=True,
            passed=bool(
                majority["passed"]
                and all(c["passed"] for c in legacy.get("persistent_terminal_checks", []))
                and "auto_reset" not in str(rollout_metadata.get("finalize_reason", ""))
            ),
            scoring_profile=SCHEMA,
            terminal_check=majority,
            legacy_full_object_audit=legacy,
            read_only_replay_evaluation=True,
            physics_steps=0,
        )
        (case_dir / "majority_placement_v1.json").write_text(json.dumps(audit, indent=2) + "\n")
    success = bool(
        returncode == 0
        and replay_finite
        and observations_valid
        and control_chain_valid
        and initialization_valid
        and audit.get("available") is True
        and audit.get("passed") is True
    )
    # A native mathematical-reference guard is a model failure, not a reason
    # to discard the remaining benchmark scenes. Keep runtime_valid unchanged.
    reference_errors = [
        "Reference angular step exceeds90deg/20ms",
        "Reference linear step exceeds1m/20ms",
        "Invalid/divergent camera-Spatial reference",
    ]
    policy_error = next(
        (
            text
            for text in reference_errors
            if "fail-closed:" in runtime_text and text in runtime_text
        ),
        None,
    )
    preflight_path = case_dir.parent / "preflight.json"
    preflight_valid = (
        preflight_path.exists() and json.loads(preflight_path.read_text()).get("passed") is True
    )
    policy_invalid_prediction = bool(
        policy_error
        and replay_finite
        and preflight_valid
        and observations_valid
        and initialization_valid
    )
    native_runtime_valid = bool(
        returncode == 0
        and replay_finite
        and observations_valid
        and control_chain_valid
        and initialization_valid
    )
    return {
        **case,
        "case_dir": str(case_dir.resolve()),
        "returncode": returncode,
        "rollout_npz": None if rollout_npz is None else str(rollout_npz.resolve()),
        "rollout_json": None if rollout_json is None else str(rollout_json.resolve()),
        "rollout_attempt_count": rollout_attempt_count,
        "actual_replay_npz": str(required["actual_replay_npz"].resolve()),
        "actual_replay_mjb": str(required["actual_replay_mjb"].resolve()),
        "replay_steps": replay_steps,
        "replay_finite": replay_finite,
        "physical_success": audit,
        "observation_quality": observation_quality,
        "initialization_audit": initialization_audit,
        "observations_valid": observations_valid,
        "control_chain": {
            "vla_submit_count": vla_submit_count,
            "vla_receive_count": vla_receive_count,
            "fail_closed": fail_closed,
            "valid": control_chain_valid,
        },
        "runtime_valid": bool(
            returncode == 0
            and replay_finite
            and observations_valid
            and control_chain_valid
            and initialization_valid
        ),
        "evaluation_valid": bool(native_runtime_valid or policy_invalid_prediction),
        "policy_invalid_prediction": policy_invalid_prediction,
        "policy_failure_reason": policy_error if policy_invalid_prediction else None,
        "success": bool(success and not policy_invalid_prediction),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_roots", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-cases-per-task", type=int, default=5)
    parser.add_argument(
        "--expected-cases-by-task",
        type=json.loads,
        help="Optional JSON task-to-count map for an explicitly selected scene subset.",
    )
    parser.add_argument(
        "--audit-output-root",
        type=Path,
        help="Store task-specific scoring evidence separately from archived cases.",
    )
    parser.add_argument(
        "--task-ids",
        nargs="+",
        default="1 2 3 4 5 6",
        help="Space-separated one-based task IDs expected in this evaluation.",
    )
    args = parser.parse_args()
    expected_task_ids = [
        int(value)
        for value in (
            " ".join(args.task_ids) if isinstance(args.task_ids, list) else args.task_ids
        ).split()
    ]
    if not expected_task_ids or len(set(expected_task_ids)) != len(expected_task_ids):
        raise ValueError(f"invalid --task-ids: {args.task_ids!r}")
    if any(task_id not in range(1, 8) for task_id in expected_task_ids):
        raise ValueError(f"task IDs must be in 1..7: {expected_task_ids}")
    expected_counts = (
        {int(k): int(v) for k, v in args.expected_cases_by_task.items()}
        if args.expected_cases_by_task is not None
        else {t: args.expected_cases_per_task for t in expected_task_ids}
    )
    if set(expected_counts) != set(expected_task_ids) or any(
        v < 1 for v in expected_counts.values()
    ):
        raise ValueError(f"Invalid expected task counts: {expected_counts}")

    rows: list[dict[str, Any]] = []
    for eval_root in args.eval_roots:
        root = eval_root.expanduser().resolve()
        for task_dir in sorted(root.glob("task[1-7]")):
            seed_dirs = sorted(task_dir.glob("seed_*"))
            if not seed_dirs and (task_dir / "case.json").is_file():
                seed_dirs = [task_dir]
            for case_dir in seed_dirs:
                if (case_dir / "case.json").is_file():
                    audit_output = None
                    if args.audit_output_root:
                        case_info = json.loads((case_dir / "case.json").read_text())
                        audit_output = (
                            args.audit_output_root
                            / task_dir.name
                            / case_dir.name
                            / f"attempt_{case_info.get('attempt_index', 1)}"
                        )
                    rows.append(_score_case(case_dir, audit_output=audit_output))
                    print(f"scored {len(rows)}: {case_dir}", file=sys.stderr, flush=True)

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["task_id"])].append(row)
    if set(grouped) != set(expected_task_ids):
        raise RuntimeError(
            f"expected task IDs {sorted(expected_task_ids)}, found {sorted(grouped)}"
        )

    tasks = []
    examples = []
    for task_id in sorted(expected_task_ids):
        task_rows = sorted(grouped[task_id], key=lambda row: (int(row["seed"]), row["case_dir"]))
        if len(task_rows) != expected_counts[task_id]:
            raise RuntimeError(
                f"task {task_id} expected exactly {expected_counts[task_id]} cases, "
                f"found {len(task_rows)}"
            )
        successes = [row for row in task_rows if row["success"]]
        failures = [row for row in task_rows if not row["success"]]
        tasks.append(
            {
                "task_id": task_id,
                "prompt": task_rows[0]["prompt"],
                "num_cases": len(task_rows),
                "num_success": len(successes),
                "num_runtime_invalid": sum(not row["runtime_valid"] for row in task_rows),
                "success_rate": len(successes) / len(task_rows),
                "cases": task_rows,
            }
        )
        if successes:
            examples.append({"task_id": task_id, "kind": "success", "case": successes[0]})
        if failures:
            examples.append({"task_id": task_id, "kind": "failure", "case": failures[0]})

    total_success = sum(task["num_success"] for task in tasks)
    result = {
        "schema": "g1_spatial_v2_six_task_five_seed_closed_loop_summary_v1",
        "scoring_profile": "g1_closed_loop_physical_completion_v2",
        "success_definition": (
            "Authored g1_physical_success_contract_v1 evaluated read-only on the actual MuJoCo "
            "replay with actual component geometry, release/support verification, grasp contact and lift, "
            "and upper sliding-drawer closure/declared hold; Task7 retains its calibrated physical profile. "
            "The rollout must also exit normally, contain finite qpos, execute and receive VLA "
            "requests without fail-closed, and have no stale-image fallback."
        ),
        "num_cases": len(rows),
        "num_success": total_success,
        "success_rate": total_success / len(rows),
        "tasks": tasks,
        "selected_examples": examples,
    }
    output = args.output.expanduser().resolve()
    if os.environ.get("G1_EVAL_OPEN_CONTAINER_PROFILE"):
        result["scoring_profile"] = "g1_open_container_majority_xy_v1"
        result["success_definition"] = (
            "Owner-selected bottle majority (>50% actual visible mesh XY projected area inside the unchanged basket opening), released, basket-supported, stable; finite replay, normal control-chain execution and no stale-frame fallback. Legacy full-object audits are preserved per case."
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# GR00T Spatial v2 six-task closed-loop evaluation",
        "",
        "| Task | Success | Rate |",
        "|---:|---:|---:|",
    ]
    for task in tasks:
        lines.append(
            f"| {task['task_id']} | {task['num_success']}/{task['num_cases']} | "
            f"{task['success_rate']:.0%} |"
        )
    lines.extend(
        [
            f"| **Overall** | **{total_success}/{len(rows)}** | **{result['success_rate']:.0%}** |",
            "",
            "Success is scored from each task's authored physical contract on the actual replay, "
            "not from the recorder's scripted-state-machine flag.",
        ]
    )
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
