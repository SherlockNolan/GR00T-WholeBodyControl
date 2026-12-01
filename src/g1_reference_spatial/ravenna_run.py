"""Resolve Ravenna launcher settings and record the effective rank-zero training run."""

from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tomllib


SETTINGS = {
    "gpu_ids": ("GPU_IDS", str),
    "global_query_pairs": ("GLOBAL_PAIRS", int),
    "max_steps": ("MAX_STEPS", int),
    "save_steps": ("SAVE_STEPS", int),
    "learning_rate": ("LEARNING_RATE", float),
    "weight_decay": ("WEIGHT_DECAY", float),
    "data_workers": ("DATA_WORKERS", int),
    "pack_workers": ("PACK_WORKERS", int),
    "prep_workers": ("PREP_WORKERS", int),
    "logging_steps": ("LOGGING_STEPS", int),
    "swanlab_project": ("SWANLAB_PROJECT", str),
}


def resolved_settings(path: Path) -> dict[str, str]:
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    if set(config) != set(SETTINGS):
        missing = sorted(SETTINGS.keys() - config.keys())
        extra = sorted(config.keys() - SETTINGS.keys())
        raise ValueError(f"Invalid Ravenna config keys: missing={missing}, unknown={extra}")
    resolved = {}
    for name, (env_name, value_type) in SETTINGS.items():
        value = config[name]
        if type(value) is not value_type:
            raise ValueError(f"{name} must be {value_type.__name__}")
        override = os.environ.get(env_name)
        if override is not None:
            value = value_type(override)
        if value_type is str:
            valid = bool(value.strip()) and value.isprintable()
        else:
            minimum = 0 if name in {"data_workers", "weight_decay"} else 1
            valid = math.isfinite(value) and (value > 0 if name == "learning_rate" else value >= minimum)
        if not valid:
            raise ValueError(f"Invalid {name}: {value!r}")
        resolved[env_name] = str(value)
    return resolved


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str) + "\n")
    temporary.replace(path)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


def _source_state(repo: Path, output: Path) -> dict:
    scope = ["gr00t", "src", "scripts", "experiments", "configs", "pyproject.toml", "uv.lock"]
    revision = _git(repo, "rev-parse", "HEAD").strip()
    changes = _git(repo, "diff", "--binary", "HEAD", "--", *scope)
    untracked = _git(repo, "ls-files", "-z", "--others", "--exclude-standard", "--", *scope)
    for name in filter(None, untracked.split("\0")):
        if Path(name).suffix not in {".py", ".sh", ".json", ".toml", ".yaml", ".yml"}:
            continue
        patch = subprocess.run(
            ["git", "-C", str(repo), "diff", "--no-index", "--binary", "--", "/dev/null", name],
            capture_output=True,
            text=True,
        )
        if patch.returncode != 1:
            patch.check_returncode()
        changes += patch.stdout
    if changes:
        output.mkdir(exist_ok=True)
        (output / "training_checkout.patch").write_text(changes)
    return {"commit": revision, "dirty": bool(changes)}


def _dependency_versions() -> dict[str, str]:
    versions = {}
    for name in ("torch", "transformers", "swanlab"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "unavailable"
    return versions


@contextmanager
def record_training(args):
    """Record configuration and source once, after torchrun has resolved rank and arguments."""
    repo = Path(os.environ["RAVENNA_REPO"])
    config = Path(os.environ["RAVENNA_CONFIG"])
    run = args.output.resolve()
    packed = Path(os.environ["RAVENNA_PACKED_DIR"])
    environment = {
        key: os.environ[key]
        for key in (
            "CUDA_VISIBLE_DEVICES",
            "WORLD_SIZE",
            "RAVENNA_PACKED_DIR",
            "COLLECTION_DIR",
            "PREPARED_FROM",
            "GROOT_BACKBONE_INIT_CONFIG_MODEL",
            "GROOT_BACKBONE_PROCESSOR_MODEL",
            "GROOT_DECODED_VIDEO_CACHE_ROOT",
            "GROOT_DECODED_VIDEO_CACHE_STRICT",
            "RAVENNA_WORKER_IPC_LIB",
            "CAMERA_PREVIOUS_QUOTA_PROFILE",
            "CAMERA_PREVIOUS_CONSUMER_CAP_FILE",
            "SWANLAB_MODE",
            "SWANLAB_LOG_DIR",
            "WANDB_MODE",
        )
        if key in os.environ
    }
    inputs = {}
    for key in ("CAMERA_PREVIOUS_QUOTA_PROFILE", "CAMERA_PREVIOUS_CONSUMER_CAP_FILE"):
        if key in environment:
            path = Path(environment[key])
            inputs[key] = {"path": path, "sha256": sha256(path.read_bytes()).hexdigest()}
    if args.resume_from_checkpoint:
        checkpoint = args.resume_from_checkpoint.resolve()
        index = checkpoint / "model.safetensors.index.json"
        inputs["resume_checkpoint"] = {"path": checkpoint}
        if index.is_file():
            inputs["resume_checkpoint"]["weight_index_sha256"] = sha256(index.read_bytes()).hexdigest()
    # JSON is a subset of YAML and avoids needing a YAML dependency at startup.
    effective = {
        "training": vars(args),
        "environment": environment,
        "launcher": {
            "pack_workers": int(os.environ["PACK_WORKERS"]),
            "prep_workers": int(os.environ["PREP_WORKERS"]),
        },
    }
    _write_json(run / "config.yaml", effective)
    metadata = {
        "run_id": run.name,
        "experiment_name": "ravenna-gr00t",
        "operation": "train",
        "seed": 42,
        "config_variant": config,
        "config_variant_sha256": sha256(config.read_bytes()).hexdigest(),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "run_dir": run,
        "packed_dataset": packed,
        "prepared_from": environment.get("PREPARED_FROM"),
        "base_model": args.base_model,
        "launch_arguments": [sys.executable, *sys.argv],
        "python_version": platform.python_version(),
        "versions": _dependency_versions(),
        "source": _source_state(repo, run / "source"),
        "inputs": inputs,
    }
    meta_path = run / "metadata.json"
    _write_json(meta_path, metadata)
    try:
        yield
    except BaseException as exc:
        metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        raise
    else:
        metadata["status"] = "succeeded"
    finally:
        metadata["ended_at"] = datetime.now(timezone.utc).isoformat()
        _write_json(meta_path, metadata)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "settings":
        sys.exit("Usage: python -m g1_reference_spatial.ravenna_run settings CONFIG")
    try:
        for key, value in resolved_settings(Path(sys.argv[2])).items():
            print(f"{key}={value}")
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
