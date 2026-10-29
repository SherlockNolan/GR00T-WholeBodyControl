#!/usr/bin/env python3
"""Dependency-light 60x62 Spatial v2 head/loss smoke test."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import types

import torch


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    sys.modules.setdefault("gr00t", types.ModuleType("gr00t"))
    sys.modules.setdefault("gr00t.model", types.ModuleType("gr00t.model"))
    sys.modules.setdefault("gr00t.model.modules", types.ModuleType("gr00t.model.modules"))
    _load(
        "gr00t.model.modules.embodiment_conditioned_mlp",
        root / "gr00t/model/modules/embodiment_conditioned_mlp.py",
    )
    module = _load(
        "gr00t.model.modules.g1_spatial_receding_v2_head",
        root / "gr00t/model/modules/g1_spatial_receding_v2_head.py",
    )
    decoder = module.G1SpatialRecedingV2ActionDecoder(
        num_categories=4,
        input_dim=32,
        hidden_dim=32,
        action_groups=module.V2_ACTION_GROUPS,
    )
    conditioner = module.G1SpatialRecedingV2Conditioner(79, 32, 32)
    output = decoder(torch.randn(2, 65, 32), torch.tensor([1, 2]))
    condition = conditioner(torch.randn(2, 5, 79))
    action = torch.zeros(2, 60, 62)
    action[..., 21:42:4] = 1.0
    losses = module.g1_spatial_receding_v2_physics_losses(
        action, module.V2_ACTION_GROUPS, torch.ones_like(action)
    )
    expected = {
        "future_heading_xy_world_z_key_pos": [2, 60, 18],
        "future_heading_key_rot": [2, 60, 6, 3],
        "extra_control_target": [2, 60, 20],
    }
    actual = {key: list(value.shape) for key, value in output.items()}
    assert actual == expected
    assert list(condition.shape) == [2, 5, 32]
    assert all(torch.isfinite(value) for value in losses.values())
    print(
        json.dumps(
            {
                "decoded_shapes": actual,
                "condition_shape": list(condition.shape),
                "losses": {key: float(value) for key, value in losses.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
