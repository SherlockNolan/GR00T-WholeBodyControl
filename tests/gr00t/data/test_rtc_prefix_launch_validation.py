"""Exercise actual RTC admission code without importing a backbone or starting jobs."""

import ast
import json
import os
from pathlib import Path
import subprocess

import pytest


SOURCE = Path(__file__).resolve().parents[3] / "gr00t/experiment/launch_finetune.py"


def validate(overrides):
    tree = ast.parse(SOURCE.read_text())
    block = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Name)
        and n.test.id == "use_g1_spatial_rtc"
    )
    env = dict(
        G1_SPATIAL_RTC_PREFIX_STEPS=20,
        G1_SPATIAL_RTC_PREDICTED_PREFIX=False,
        G1_SPATIAL_FEEDBACK_FRACTION=0,
        G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY=0,
    )
    env.update(overrides)
    namespace = dict(
        use_g1_spatial_rtc=True,
        use_g1_spatial_absolute_previous40=True,
        use_g1_spatial_residual_previous40=False,
        env_bool=lambda k, d: env.get(k, d),
        env_int=lambda k, d: int(env.get(k, d)),
        env_float=lambda k, d: float(env.get(k, d)),
    )
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(SOURCE), "exec"), namespace)


def test_explicit_rtc_prediction_prefix_is_admitted():
    validate({"G1_SPATIAL_RTC_PREDICTED_PREFIX": True, "G1_SPATIAL_FEEDBACK_FRACTION": 0.12})


def test_historical_demonstration_rtc_remains_supported():
    validate({})


@pytest.mark.parametrize(
    "overrides",
    [
        {"G1_SPATIAL_FEEDBACK_FRACTION": 0.12},
        {
            "G1_SPATIAL_RTC_PREDICTED_PREFIX": True,
            "G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY": 0.12,
        },
        {"G1_SPATIAL_FEEDBACK_FRACTION": -1},
        {"G1_SPATIAL_FEEDBACK_FRACTION": 1.01},
        {"G1_SPATIAL_RTC_PREFIX_STEPS": 40},
    ],
)
def test_legacy_or_invalid_injection_is_rejected(overrides):
    with pytest.raises(ValueError):
        validate(overrides)


def test_final_entrypoint_selects_run_bound_prediction_prefixes(tmp_path):
    repo = SOURCE.parents[2]
    binary_dir = tmp_path / ".pixi/envs/groot/bin"
    binary_dir.mkdir(parents=True)
    python = binary_dir / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    capture = tmp_path / "capture.json"
    torchrun = binary_dir / "torchrun"
    torchrun.write_text(
        "#!/usr/bin/python3\nimport os,json,sys\nfrom pathlib import Path\n"
        'Path(os.environ["RTC_CAPTURE"]).write_text(json.dumps({"argv":sys.argv,"env":dict(os.environ)}))\n'
    )
    torchrun.chmod(0o755)
    env = dict(
        os.environ,
        WORK_ROOT=str(tmp_path),
        TRAIN_DATASET=str(tmp_path / "data"),
        TRAIN_BASE_MODEL=str(tmp_path / "pretrained"),
        RUN_OVERRIDE="test_rtc12",
        CUDA_VISIBLE_DEVICES="0,1,2,3",
        TRAIN_VIDEO_KEYS="ego_left,ego_right",
        RTC_CAPTURE=str(capture),
    )
    subprocess.run(
        ["bash", str(repo / "examples/G1Spatial/finetune_final_version.sh")],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    actual = json.loads(capture.read_text())["env"]
    assert actual["G1_SPATIAL_RTC_ENABLED"] == actual["G1_SPATIAL_RTC_PREDICTED_PREFIX"] == "1"
    assert actual["G1_SPATIAL_FEEDBACK_FRACTION"] == "0.12"
    assert actual["G1_SPATIAL_FEEDBACK_MAX_AGE"] == "6500"
    assert actual["G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY"] == "0"
    assert actual["G1_SPATIAL_VIDEO_KEYS"] == "ego_left,ego_right"
    assert actual["GLOBAL_BATCH_SIZE"] == "132"
    assert actual["G1_SPATIAL_FEEDBACK_REQUESTS"] == str(
        tmp_path / "runs/test_rtc12/feedback_requests"
    )
