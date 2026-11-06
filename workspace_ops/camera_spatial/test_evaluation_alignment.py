"""Run exact scorer/summary branches with small recorded-case fixtures."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from g1_camera_spatial.geometry import CONTRACT

P = Path(__file__).resolve().parent


def score_fixture(case_dir):
    import os

    tree = ast.parse((P / "score.py").read_text())
    functions = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ["_latest_rollout_pair", "_score_case"]
    ]
    ns = dict(Path=Path, Any=Any, np=np, json=json, os=os)
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<actual-scorer>", "exec"), ns)
    return ns["_score_case"](case_dir)


def make_case(tmp_path, runtime_text):
    folder = tmp_path / "case" / "seed_1"
    folder.mkdir(parents=True)
    (folder / "case.json").write_text(json.dumps(dict(task_id=1, task_semantic="left_box")))
    (folder / "returncode.txt").write_text("0")
    (folder / "runtime.log").write_text(runtime_text)
    (folder.parent / "preflight.json").write_text(json.dumps(dict(passed=True)))
    qpos = np.zeros((2, 7))
    qpos[:, 3] = 1
    np.savez(folder / "actual_replay.npz", qpos=qpos)
    return folder


def test_guarded_model_failure_remains_failed_benchmark_outcome(tmp_path):
    folder = make_case(
        tmp_path,
        "[g1-vla-v2] fail-closed: Workhorse RuntimeError: Reference angular step exceeds90deg/20ms",
    )
    result = score_fixture(folder)
    assert not result["runtime_valid"] and not result["success"]
    assert result["evaluation_valid"] and result["policy_invalid_prediction"]
    assert "90deg" in result["policy_failure_reason"]


@pytest.mark.parametrize("fault", ["preflight", "observations", "nonfinite", "infrastructure"])
def test_model_failure_label_cannot_hide_infrastructure_or_observation_faults(tmp_path, fault):
    message = "[g1-vla-v2] fail-closed: Reference angular step exceeds90deg/20ms"
    folder = make_case(tmp_path, message)
    if fault == "preflight":
        (folder.parent / "preflight.json").unlink()
    elif fault == "observations":
        (folder / "runtime.log").write_text(message + "\nNo valid GR00T ego frame is available")
    elif fault == "nonfinite":
        np.savez(folder / "actual_replay.npz", qpos=np.full((2, 7), np.nan))
    else:
        (folder / "runtime.log").write_text("[g1-vla-v2] fail-closed: Transport timeout")
    result = score_fixture(folder)
    assert not result["evaluation_valid"] and not result["success"]
    assert not result["policy_invalid_prediction"]


def test_history_metadata_uses_the_actual_training_contract():
    tree = ast.parse((P / "evaluate.py").read_text())
    assignment = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Tuple)
            and any(isinstance(e, ast.Name) and e.id == "STATE_HISTORY" for e in t.elts)
            for t in n.targets
        )
    )
    ns = dict(CONTRACT=CONTRACT)
    exec(
        compile(
            ast.Module(body=[assignment], type_ignores=[]), "<actual-history-metadata>", "exec"
        ),
        ns,
    )
    assert (ns["STATE_HISTORY"], ns["STATE_DIM"]) == (3, 85)
    shape = next(
        k.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        for k in n.keywords
        if k.arg == "input_rgb_shape"
    )
    assert eval(compile(ast.Expression(shape), "<actual-image-metadata>", "eval"), ns) == [
        1,
        3,
        2,
        320,
        320,
        3,
    ]


def test_suite_summary_accepts_existing_task_id_and_retains_guarded_failures():
    tree = ast.parse((P / "run_suite.py").read_text())
    append = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "append"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "results"
    )
    row = dict(case_id="fixed_scene", task_id=1)
    score = dict(
        task_id=1,
        success=False,
        runtime_valid=False,
        evaluation_valid=True,
        policy_invalid_prediction=True,
    )
    item = eval(
        compile(ast.Expression(append.args[0]), "<actual-append>", "eval"),
        dict(row=row, score=score),
    )
    assert item["task_id"] == 1 and not item["success"]
    summary = next(
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "summary" for t in n.targets)
    )
    result = eval(
        compile(ast.Expression(summary), "<actual-summary>", "eval"),
        dict(results=[item], commands=[1]),
    )
    assert result["completed"] == 1 and result["successes"] == 0
    assert result["runtime_invalid"] == 1 and result["evaluation_invalid"] == 0


def test_rotated_opening_uses_object_frame_and_retains_physical_gates():
    path = P / "scoring_runtime/humanoidverse/task_generation/layout_majority_geometry.py"
    tree = ast.parse(path.read_text())
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate_majority"
    )
    angle = 0.7
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    positions = np.array([[2.0, 3.0, 0.1], [2.0, 3.0, 0]])

    class Data:
        def __init__(self):
            self.xpos = positions.copy()
            self.xmat = np.stack([rotation, rotation]).reshape(2, 9)
            self.qpos = np.zeros(1)

    model = SimpleNamespace(body=lambda name: SimpleNamespace(id=0 if name == "object" else 1))
    data = Data()
    gate = dict(released_and_supported=True, stable=True)
    local = np.array([[-0.05, -0.05, 0], [0.05, -0.05, 0], [0.05, 0.05, 0], [-0.05, 0.05, 0]])

    def fraction(points, lower, upper):
        return float(
            (
                (points[:, :2] >= np.asarray(lower)[:2]).all(1)
                & (points[:, :2] <= np.asarray(upper)[:2]).all(1)
            ).all()
        )

    ns = dict(
        np=np,
        mujoco=SimpleNamespace(MjData=lambda m: Data(), mj_forward=lambda m, d: None),
        SCHEMA="test",
        visible_points_local=lambda *a: local,
        released_supported_stability=lambda **kwargs: gate,
        projected_fraction=fraction,
    )
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<actual-opening-geometry>", "exec"), ns)
    args = dict(
        model=model,
        data=data,
        replay_qpos=np.zeros((2, 1)),
        object_body="object",
        container_body="bin",
        lower=[-0.2, -0.2, 0],
        upper=[0.2, 0.2, 0.5],
        window=2,
    )
    assert not ns["evaluate_majority"](**args)["geometry_passed"]
    assert ns["evaluate_majority"](**args, opening_body="bin")["passed"]
    gate["stable"] = False
    assert not ns["evaluate_majority"](**args, opening_body="bin")["passed"]
