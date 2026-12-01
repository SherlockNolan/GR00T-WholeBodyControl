"""Execute actual controller methods without importing robot/GPU dependencies."""

import ast
import sys
from concurrent.futures import Future, wait
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

P = Path(__file__).resolve().parent


def method(path, class_name, name):
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


def execute(node, namespace):
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), "<actual-runtime-method>", "exec"),
        namespace,
    )
    return namespace[node.name]


def test_pre_routing_and_repeated_ticks_submit_only_actual_queries():
    step = execute(
        method(P / "controller.py", "CameraSpatialController", "step"), dict(np=np, wait=wait)
    )
    x = SimpleNamespace(
        closed=False,
        last_observed_step=-1,
        last_submitted_step=-1,
        pending=None,
        config=SimpleNamespace(wait_for_boundary_response=True, timeout_ms=1000),
        buffer=SimpleNamespace(_rows=False),
    )
    robot = SimpleNamespace(timer=0, _ref_pid=-2, _stop_requested=False)
    submitted, activated = [], []
    x._check_robot_contract = lambda r: None
    x._observe = lambda r, s: setattr(x, "last_observed_step", s)

    def submit(r, s):
        submitted.append(s)
        x.pending = Future()
        x.pending.set_result(1)
        x.last_submitted_step = s

    def collect(r, s):
        activated.append((x.last_submitted_step, s))
        x.pending = None

    x._submit_query = submit
    x._collect_query = collect

    def fail(r, e):
        raise AssertionError(e)

    x._fail_closed = fail
    for _ in range(3):
        step(x, robot)
    assert submitted == [] and x.last_observed_step == -1
    robot._ref_pid = 0
    for tick in [0, 0, 1, 15, 15, 16, 30]:
        robot.timer = tick
        step(x, robot)
    assert submitted == [0, 15, 30]
    assert activated == [(0, 15), (15, 30)]


def test_actual_collect_refuses_activation_before15_ticks():
    collect = execute(
        method(P / "controller.py", "CameraSpatialController", "_collect_query"),
        dict(np=np, WorldChunk=lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    future = Future()
    future.set_result(
        (
            dict(
                observation_time=0.0,
                positions=np.zeros((45, 6, 3)),
                quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (45, 6, 1)),
                controls=np.zeros((45, 20)),
            ),
            {},
        )
    )
    x = SimpleNamespace(pending=future, request=dict(step=0))
    with pytest.raises(AssertionError):
        collect(x, SimpleNamespace(), 0)


def test_handshake_reset_preserves_explicit_case_seed():
    seeds = []
    reset = execute(
        method(P / "serve.py", "Policy", "reset"),
        dict(
            seed_everything=seeds.append,
            SpatialCameraHistory=list,
            CONTRACT=SimpleNamespace(version="test"),
        ),
    )
    policy = SimpleNamespace(policy=SimpleNamespace(history=None, committed_chunk=1))
    assert reset(policy, {"evaluation_seed": 2026110600}) == reset(policy, None)
    assert seeds == [2026110600, 2026110600]


def test_camera_flag_routes_to_camera_controller(monkeypatch):
    import os

    path = (
        P / "runtime_overlay/humanoidverse/deploy_gripper/groot_spatial_vla_receding_v2_control.py"
    )
    factory = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "make_controller_from_env"
    )
    factory.returns = None
    marker = object()
    monkeypatch.setenv("G1_CAMERA_SPATIAL_ENABLED", "1")
    monkeypatch.delenv("G1_WORKHORSE_ENABLED", raising=False)
    monkeypatch.setitem(
        sys.modules, "controller", SimpleNamespace(make_controller_from_env=lambda: marker)
    )
    make = execute(factory, dict(os=os))
    assert make() is marker
