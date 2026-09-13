#!/usr/bin/env python3
"""Exercise a finite masked Spatial v2 training forward/backward."""

from __future__ import annotations

import json
import os

import torch
from transformers.feature_extraction_utils import BatchFeature

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead


def main() -> None:
    tracker_horizon = int(
        os.environ.get("G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON", "10")
    )
    if tracker_horizon not in (10, 20, 30):
        raise ValueError("tracker horizon must be 10, 20 or 30")
    action_horizon = 60 + tracker_horizon - 10
    valid_rows = action_horizon - 8
    config = Gr00tN1d7Config(
        max_state_dim=80,
        max_action_dim=62,
        action_horizon=action_horizon,
        state_history_length=5,
        hidden_size=128,
        input_embedding_dim=192,
        backbone_embedding_dim=256,
        use_g1_spatial_ref_head=True,
        use_g1_spatial_receding_v2_head=True,
        g1_spatial_previous_chunk_conditioning=True,
        g1_spatial_previous_chunk_dropout_prob=0.0,
        g1_spatial_condition_dim=79,
        g1_spatial_condition_state_start=0,
        g1_spatial_condition_state_end=79,
        g1_spatial_action_groups={
            "future_heading_xy_world_z_key_pos": 18,
            "future_heading_key_rot": 24,
            "extra_control_target": 20,
        },
        g1_spatial_action_group_order=[
            "future_heading_xy_world_z_key_pos",
            "future_heading_key_rot",
            "extra_control_target",
        ],
        g1_spatial_action_loss_weights={
            "future_heading_xy_world_z_key_pos": 1.0,
            "future_heading_key_rot": 0.5,
            "extra_control_target": 1.0,
        },
        g1_spatial_require_full_horizon_supervision=False,
        g1_spatial_reference_step_s=0.02,
        g1_spatial_flow_loss_weight=0.0,
        g1_spatial_physics_loss_weight=0.05,
        g1_spatial_temporal_accel_loss_weight=1e-6,
        g1_spatial_keypoint_position_loss_weight=1.0,
        g1_spatial_rotation_flow_loss_weight=1.0,
        g1_spatial_rotation_geodesic_loss_weight=0.1,
        g1_spatial_extra_control_loss_weight=1.0,
        state_dropout_prob=0.0,
        use_alternate_vl_dit=True,
        use_vlln=True,
        attn_dropout=0.0,
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": 2,
            "num_attention_heads": 4,
            "attention_head_dim": 48,
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "output_dim": 128,
            "interleave_self_attention": True,
        },
    )
    head = Gr00tN1d7ActionHead(config).train()
    state = torch.zeros(2, 5, 80)
    state[..., 50:71:4] = 1.0
    action = torch.zeros(2, action_horizon, 62)
    action[..., 21:42:4] = 1.0
    time = torch.arange(action_horizon, dtype=torch.float32) * 0.02
    action[:, :, 0] = 0.1 * time
    action[:, 30:, 49] = 1.0
    mask = torch.ones_like(action)
    mask[:, valid_rows:] = 0.0
    backbone = BatchFeature(
        data={
            "backbone_features": torch.randn(2, 32, 256),
            "backbone_attention_mask": torch.ones(2, 32, dtype=torch.bool),
            "image_mask": torch.zeros(2, 32, dtype=torch.bool),
        }
    )
    inputs = BatchFeature(
        data={
            "state": state,
            "action": action,
            "action_mask": mask,
            "embodiment_id": torch.zeros(2, dtype=torch.long),
            "g1_spatial_action_target": action.clone(),
            "g1_spatial_action_offset": torch.zeros(2, 62),
            "g1_spatial_action_scale": torch.ones(2, 62),
            "g1_spatial_previous_chunk_aligned_action": action.clone(),
            "g1_spatial_previous_chunk_valid_mask": torch.cat(
                (
                    torch.ones(2, action_horizon - 20),
                    torch.zeros(2, 20),
                ),
                dim=1,
            ),
            "g1_spatial_previous_chunk_available": torch.ones(2, 1),
        }
    )
    output = head(backbone, inputs)
    loss = output["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    finite_gradients = all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in head.parameters()
    )
    assert finite_gradients
    previous_gradient = head.g1_spatial_previous_chunk_segment_embedding.grad
    assert previous_gradient is not None and torch.isfinite(previous_gradient).all()
    metrics = output["loss_metrics"]
    assert metrics["mask/g1_supervised_horizon_steps"].item() == action_horizon
    assert output["action_mask"][:, valid_rows:].sum().item() == 0
    print(
        json.dumps(
            {
                "status": "ok",
                "loss": float(loss.detach()),
                "action_horizon": action_horizon,
                "valid_rows_per_sample": valid_rows,
                "finite_gradients": finite_gradients,
                "metric_keys": sorted(metrics),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
