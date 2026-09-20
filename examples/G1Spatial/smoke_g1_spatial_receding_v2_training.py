#!/usr/bin/env python3
"""Exercise a finite masked Spatial v2 training forward/backward."""

from __future__ import annotations

import json
import os

import torch
from transformers.feature_extraction_utils import BatchFeature

from examples.G1Spatial.benchmark_g1_spatial_latency import load_action_head_classes


def main() -> None:
    # Load the head without importing the complete dataset/policy package.  A
    # numerical smoke test should not depend on optional Albumentations or
    # LeRobot runtime packages.
    Gr00tN1d7Config, Gr00tN1d7ActionHead = load_action_head_classes()
    from gr00t.model.modules.g1_spatial_receding_v2_head import (
        finalize_receding_v2_action_output,
    )
    residual_previous40 = os.environ.get(
        "G1_SPATIAL_RESIDUAL_PREVIOUS40", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}
    absolute_previous40 = os.environ.get(
        "G1_SPATIAL_ABSOLUTE_PREVIOUS40", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}
    if residual_previous40 and absolute_previous40:
        raise ValueError("residual and absolute previous40 modes are mutually exclusive")
    overlap40_condition = residual_previous40 or absolute_previous40
    tracker_horizon = int(
        os.environ.get("G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON", "10")
    )
    if tracker_horizon not in (10, 20, 30):
        raise ValueError("tracker horizon must be 10, 20 or 30")
    action_horizon = 60 + tracker_horizon - 10
    if overlap40_condition and action_horizon != 60:
        raise ValueError("previous40 smoke test requires H60/tracker10")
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
        g1_spatial_previous_chunk_noise_probability=(1.0 if overlap40_condition else 0.0),
        g1_spatial_previous_chunk_clean_prob=(0.0 if overlap40_condition else 1.0),
        g1_spatial_previous_position_noise_std_m=(0.02 if overlap40_condition else 0.0),
        g1_spatial_previous_position_noise_clip_m=(0.06 if overlap40_condition else 0.0),
        g1_spatial_previous_rotation_noise_std_rad=(0.05 if overlap40_condition else 0.0),
        g1_spatial_previous_rotation_noise_clip_rad=(0.15 if overlap40_condition else 0.0),
        g1_spatial_previous_wrist_noise_std_rad=(0.02 if overlap40_condition else 0.0),
        g1_spatial_previous_wrist_noise_clip_rad=(0.06 if overlap40_condition else 0.0),
        g1_spatial_previous_hand_joint_noise_std_rad=(
            0.03 if overlap40_condition else 0.0
        ),
        g1_spatial_previous_hand_joint_noise_clip_rad=(
            0.10 if overlap40_condition else 0.0
        ),
        g1_spatial_residual_previous40=residual_previous40,
        g1_spatial_absolute_previous40=absolute_previous40,
        g1_spatial_previous_chunk_horizon=40 if overlap40_condition else 0,
        g1_spatial_previous_chunk_abi=(
            "aligned_overlap40_right_trivialized_so3_residual_v2"
            if residual_previous40
            else (
                "aligned_overlap40_absolute_output_v1"
                if absolute_previous40
                else ""
            )
        ),
        g1_spatial_rotation_residual_convention=(
            "right_trivialized_xyzw" if residual_previous40 else ""
        ),
        g1_spatial_absolute_action_output=overlap40_condition,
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
        g1_spatial_rotation_flow_loss_weight=(0.0 if residual_previous40 else 1.0),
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
    device = torch.device(os.environ.get("G1_SPATIAL_SMOKE_DEVICE", "cpu"))
    head = Gr00tN1d7ActionHead(config).to(device).train()
    state = torch.zeros(2, 5, 80, device=device)
    state[..., 50:71:4] = 1.0
    action = torch.zeros(2, action_horizon, 62, device=device)
    action[..., 21:42:4] = 1.0
    time = torch.arange(action_horizon, dtype=torch.float32, device=device) * 0.02
    action[:, :, 0] = 0.1 * time
    action[:, 30:, 49] = 1.0
    mask = torch.ones_like(action)
    mask[:, valid_rows:] = 0.0
    backbone = BatchFeature(
        data={
            "backbone_features": torch.randn(2, 32, 256, device=device),
            "backbone_attention_mask": torch.ones(2, 32, dtype=torch.bool, device=device),
            "image_mask": torch.zeros(2, 32, dtype=torch.bool, device=device),
        }
    )
    previous_horizon = 40 if overlap40_condition else action_horizon
    previous_key = (
        "g1_spatial_residual_previous_chunk_aligned_action"
        if residual_previous40
        else "g1_spatial_previous_chunk_aligned_action"
    )
    previous_mask_key = (
        "g1_spatial_residual_previous_chunk_valid_mask"
        if residual_previous40
        else "g1_spatial_previous_chunk_valid_mask"
    )
    previous_available_key = (
        "g1_spatial_residual_previous_chunk_available"
        if residual_previous40
        else "g1_spatial_previous_chunk_available"
    )
    previous_action = action[:, :previous_horizon].clone()
    previous_valid = (
        torch.ones(2, previous_horizon, device=device)
        if overlap40_condition
        else torch.cat(
            (
                torch.ones(2, action_horizon - 20, device=device),
                torch.zeros(2, 20, device=device),
            ),
            dim=1,
        )
    )
    inputs = BatchFeature(
        data={
            "state": state,
            "action": action,
            "action_mask": mask,
            "embodiment_id": torch.zeros(2, dtype=torch.long, device=device),
            "g1_spatial_action_target": action.clone(),
            "g1_spatial_action_offset": torch.zeros(2, 62),
            "g1_spatial_action_scale": torch.ones(2, 62),
            previous_key: previous_action,
            previous_mask_key: previous_valid,
            previous_available_key: torch.ones(2, 1, device=device),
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
    if overlap40_condition:
        assert metrics["metric/previous/noisy_fraction"].item() == 1.0
    if residual_previous40:
        assert "loss/rotation/so3_flow_mse" not in metrics
        assert "loss/rotation/so3_flow_weighted" not in metrics
    head.eval()
    inference_backbone = BatchFeature(
        data={
            "backbone_features": torch.randn(2, 32, 256, device=device),
            "backbone_attention_mask": torch.ones(2, 32, dtype=torch.bool, device=device),
            "image_mask": torch.zeros(2, 32, dtype=torch.bool, device=device),
        }
    )
    inference_inputs = BatchFeature(
        data={
            "state": state,
            "embodiment_id": torch.zeros(2, dtype=torch.long, device=device),
            previous_key: previous_action,
            previous_mask_key: previous_valid,
            previous_available_key: torch.ones(2, 1, device=device),
        }
    )
    action_pred = head.get_action(inference_backbone, inference_inputs)["action_pred"]
    assert action_pred.shape == (2, action_horizon, 62)
    assert torch.isfinite(action_pred).all()
    quaternion_norm = action_pred[..., 18:42].reshape(2, action_horizon, 6, 4).norm(
        dim=-1
    )
    torch.testing.assert_close(
        quaternion_norm,
        torch.ones_like(quaternion_norm),
        atol=1e-5,
        rtol=1e-5,
    )
    direct_prediction = action_pred.detach().clone()
    deliberately_shifted_base = direct_prediction.detach().clone()
    deliberately_shifted_base[..., :18] += 0.05
    finalized_absolute = finalize_receding_v2_action_output(
        direct_prediction,
        deliberately_shifted_base,
        residual_previous40=False,
    )
    assert finalized_absolute is direct_prediction
    hard_previous_identity_gain = float(
        (finalized_absolute[..., :18] - direct_prediction[..., :18])
        .abs()
        .max()
        .item()
        / 0.05
    )
    assert hard_previous_identity_gain == 0.0
    print(
        json.dumps(
            {
                "status": "ok",
                "device": str(device),
                "loss": float(loss.detach()),
                "action_horizon": action_horizon,
                "previous_horizon": previous_horizon,
                "residual_previous40": residual_previous40,
                "absolute_previous40": absolute_previous40,
                "valid_rows_per_sample": valid_rows,
                "finite_gradients": finite_gradients,
                "inference_absolute_action_shape": list(action_pred.shape),
                "inference_quaternion_norm_max_error": float(
                    (quaternion_norm - 1.0).abs().max()
                ),
                "hard_previous_identity_gain": hard_previous_identity_gain,
                "metric_keys": sorted(metrics),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
