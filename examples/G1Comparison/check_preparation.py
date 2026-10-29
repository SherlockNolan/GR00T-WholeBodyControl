#!/usr/bin/env python3
"""Static/offline GR00T comparison readiness check; never opens a dataset."""

from __future__ import annotations

import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main() -> int:
    failures = []
    reports = {}
    for name in ("gr00t_native", "gr00t_spatial"):
        config = json.loads((HERE / f"{name}.json").read_text(encoding="utf-8"))
        raw_model_path = os.environ.get(config["base_model_env"])
        model_path = Path(raw_model_path).expanduser() if raw_model_path else None
        checks = {
            "model_config": model_path is not None and (model_path / "config.json").is_file(),
            "model_index": model_path is not None
            and (model_path / "model.safetensors.index.json").is_file(),
            "source": (REPO / "gr00t/model/gr00t_n1d7/gr00t_n1d7.py").is_file(),
        }
        if name == "gr00t_spatial":
            checks["spatial_head"] = (REPO / "gr00t/model/modules/g1_spatial_ref_head.py").is_file()
            checks["shape"] = (
                config["state_history_length"],
                config["state_dim"],
                config["action_horizon"],
                config["action_dim"],
            ) == (5, 79, 15, 50)
            checks["group_width"] = sum(config["action_groups"].values()) == 50
        else:
            checks["sonic_tag"] = config["embodiment_tag"] == "UNITREE_G1_SONIC"
        reports[name] = checks
        failures.extend(f"{name}:{key}" for key, ok in checks.items() if not ok)
    print(json.dumps(reports, indent=2))
    if failures:
        print("FAILED " + ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
