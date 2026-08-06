#!/usr/bin/env python3

import json
from pathlib import Path
import sys
import types
import importlib.util

import torch


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


repo_root = Path(__file__).resolve().parents[2]
sys.modules.setdefault("gr00t", types.ModuleType("gr00t"))
sys.modules.setdefault("gr00t.model", types.ModuleType("gr00t.model"))
sys.modules.setdefault("gr00t.model.modules", types.ModuleType("gr00t.model.modules"))
load_module(
    "gr00t.model.modules.embodiment_conditioned_mlp",
    repo_root / "gr00t/model/modules/embodiment_conditioned_mlp.py",
)
g1_head = load_module(
    "gr00t.model.modules.g1_spatial_ref_head",
    repo_root / "gr00t/model/modules/g1_spatial_ref_head.py",
)


def main() -> None:
    action_dim = 80
    action_horizon = 15
    groups = g1_head.parse_action_groups(
        {
            "future_dif_local_key_pos": 18,
            "future_local_key_pos": 18,
            "future_local_key_rot": 24,
            "extra_control_target_q": 20,
        },
        action_dim,
    )
    decoder = g1_head.G1SpatialActionDecoder(
        num_categories=32,
        input_dim=32,
        hidden_dim=64,
        action_groups=groups,
    )
    conditioner = g1_head.G1SpatialConditioner(
        condition_dim=122,
        hidden_dim=64,
        output_dim=32,
        zero_init=True,
    )
    x = torch.randn(2, action_horizon, 32)
    cat_ids = torch.tensor([10, 10], dtype=torch.long)
    condition = torch.randn(2, 122)
    action = decoder(x + conditioner(condition).unsqueeze(1), cat_ids)
    weights = g1_head.build_group_loss_weight(
        groups,
        {
            "future_dif_local_key_pos": 1.0,
            "future_local_key_pos": 1.0,
            "future_local_key_rot": 0.5,
            "extra_control_target_q": 1.0,
        },
    )
    summary = {
        "action_shape": list(action.shape),
        "loss_weight_shape": list(weights.shape),
        "groups": groups,
    }
    assert action.shape == (2, action_horizon, action_dim)
    assert weights.shape == (action_dim,)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
