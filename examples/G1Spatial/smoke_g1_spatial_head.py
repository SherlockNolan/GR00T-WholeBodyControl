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
    action_dim = 62
    action_horizon = 15
    groups = g1_head.parse_action_groups(
        {
            "future_heading_xy_world_z_key_pos": 18,
            "future_heading_key_rot": 24,
            "extra_control_target": 20,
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
        condition_dim=79,
        hidden_dim=64,
        output_dim=32,
        max_history_length=5,
        zero_init=False,
    )
    x = torch.randn(2, action_horizon, 32)
    cat_ids = torch.tensor([10, 10], dtype=torch.long)
    condition = torch.randn(2, 5, 79)
    condition_tokens = conditioner(condition)
    decoded = decoder(x + condition_tokens[:, -1:, :], cat_ids)
    physical_action = torch.randn(2, action_horizon, action_dim)
    projected = g1_head.project_quat_group_in_action(physical_action, groups)
    quat_slice = g1_head.action_group_slices(groups)["future_heading_key_rot"]
    quat = projected[..., quat_slice].reshape(2, action_horizon, 6, 4)
    weights = g1_head.build_group_loss_weight(
        groups,
        {
            "future_heading_xy_world_z_key_pos": 1.0,
            "future_heading_key_rot": 0.5,
            "extra_control_target": 1.0,
        },
    )
    summary = {
        "decoded_shapes": {key: list(value.shape) for key, value in decoded.items()},
        "projected_action_shape": list(projected.shape),
        "quat_norm_max_error": float((quat.norm(dim=-1) - 1.0).abs().max().item()),
        "loss_weight_shape": list(weights.shape),
        "condition_shape": list(condition.shape),
        "condition_token_shape": list(condition_tokens.shape),
        "groups": groups,
    }
    assert decoded["future_heading_xy_world_z_key_pos"].shape == (2, action_horizon, 18)
    assert decoded["future_heading_key_rot"].shape == (2, action_horizon, 18)
    assert decoded["extra_control_target"].shape == (2, action_horizon, 20)
    assert projected.shape == physical_action.shape
    assert torch.allclose(quat.norm(dim=-1), torch.ones_like(quat[..., 0]), atol=1e-5)
    assert condition_tokens.shape == (2, 5, 32)
    assert weights.shape == (action_dim,)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
