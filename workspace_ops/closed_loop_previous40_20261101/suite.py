"""Freeze and check the same scene/seed/camera/tracker cohort for every backbone."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from checkpoint import digest, read

SCHEMA = "g1_current_previous40_closed_loop_suite_v1"


def freeze(description):
    """Input paths are explicit absolute paths. Never synthesize or alter scenes."""
    result = json.loads(json.dumps(description))
    if result.get("schema") != SCHEMA:
        raise ValueError("Unknown suite schema")
    for record in [
        result["lowlevel"],
        *result["camera_profiles"].values(),
        *result.get("scoring_profiles", {}).values(),
    ]:
        path = Path(record["path"]).expanduser().resolve()
        record.update(path=str(path), sha256=digest(path))
    if set(result["camera_profiles"]) != {"ego_left", "ego_right"}:
        raise ValueError("Two explicitly calibrated eye profiles required")
    abi = Path(result["lowlevel"]["path"] + ".abi.json")
    result["lowlevel"]["abi_sha256"] = digest(abi)
    tracker = Path(result["lowlevel"]["path"])
    config = next(
        (
            p
            for p in [tracker.parent / "config.yaml", tracker.parent.parent / "config.yaml"]
            if p.is_file()
        ),
        None,
    )
    if config is None:
        raise FileNotFoundError(
            "Matching original low-level config.yaml is required beside the ONNX"
        )
    result["lowlevel"]["training_config_path"] = str(config.resolve())
    result["lowlevel"]["training_config_sha256"] = digest(config)
    identities = set()
    case_ids = set()
    for row in result["cases"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", row["case_id"]) or row["case_id"] in case_ids:
            raise ValueError("Unsafe or duplicate case_id")
        case_ids.add(row["case_id"])
        if int(row["task_id"]) not in range(1, 7):
            raise ValueError(
                "This current-profile evaluator supports authored tasks1-6; no implicit task7 scorer"
            )
        if (
            not isinstance(row["seed"], int)
            or not isinstance(row["scene_id"], str)
            or not row["scene_id"]
        ):
            raise ValueError("Explicit scene_id and integer seed required")
        if not row.get("task_semantic"):
            raise ValueError("Explicit task_semantic required")
        key = (row["task_id"], row["scene_id"], row["seed"])
        if key in identities:
            raise ValueError("Duplicate scene/seed case")
        identities.add(key)
        p = Path(row["prepared_manifest"]["path"]).expanduser().resolve()
        prepared = read(p)
        for name in [
            "scene_mjcf_path",
            "scene_metadata_path",
            "task_plan_file",
            "initial_motion_file",
            "source_scene_mjcf_path",
        ]:
            q = Path(prepared[name])
            if not q.is_absolute():
                raise ValueError("Prepared scene paths must be absolute")
        row["prepared_manifest"] = dict(path=str(p), sha256=digest(p))
        row["source_bindings"] = {
            prepared[k]: digest(prepared[k])
            for k in [
                "scene_mjcf_path",
                "scene_metadata_path",
                "task_plan_file",
                "initial_motion_file",
                "source_scene_mjcf_path",
            ]
        }
    if not case_ids:
        raise ValueError("Empty suite")
    return result


def validate(frozen):
    actual = freeze(frozen)
    if actual != frozen:
        raise ValueError("Suite source/camera/tracker hash changed; create a new explicit suite")
    return frozen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Refusing to overwrite a frozen suite")
    frozen = freeze(read(a.input))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(frozen, indent=2) + "\n")


if __name__ == "__main__":
    main()
