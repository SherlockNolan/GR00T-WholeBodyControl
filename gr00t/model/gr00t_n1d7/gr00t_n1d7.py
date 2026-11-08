# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math
import os
from typing import Any, Tuple

import torch
from torch import nn
from torch.distributions import Beta
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature
import tree

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.modules.dit import AlternateVLDiT, DiT, SelfAttentionTransformer
from gr00t.model.modules.embodiment_conditioned_mlp import (
    CategorySpecificMLP,
    MultiEmbodimentActionEncoder,
)
from gr00t.model.modules.g1_query_loss_priority import query_loss_priority
from gr00t.model.modules.g1_spatial_receding_v2_head import (
    G1SpatialRecedingV2ActionDecoder,
    G1SpatialRecedingV2Conditioner,
    add_calibrated_receding_v2_previous_noise,
    build_receding_v2_residual_base,
    encode_receding_v2_action_residual,
    finalize_receding_v2_action_output,
    g1_spatial_receding_v2_physics_losses,
    parse_receding_v2_action_groups,
    receding_v2_previous_overlap_horizon,  # noqa: F401
    reconstruct_receding_v2_absolute_action,
)
from gr00t.model.modules.g1_spatial_ref_head import (
    G1SpatialActionDecoder,
    G1SpatialConditioner,
    action_group_slices,
    build_group_loss_weight,
    g1_spatial_async_overlap_consistency_losses,
    g1_spatial_extra_control_losses,
    g1_spatial_keypoint_position_losses,
    g1_spatial_physics_losses,
    g1_spatial_rotation_losses,
    normalize_quat_xyzw,
    parse_action_groups,
    project_quat_group_in_action,
    rectified_flow_endpoint,
    so3_integrate_quat_xyzw,
    so3_relative_log_xyzw,
)
from gr00t.model.modules.g1_spatial_rtc import (
    clamp_rtc_prefix,
    prepare_rtc_prefix,
    rtc_plan_continuity_terms,
    rtc_suffix_loss_mask,
    rtc_token_timesteps,
)
from gr00t.model.modules.g1_spatial_temporal import (
    blend_prior,
    budget_temporal_loss,
    unified_temporal_loss,
)


def _require_finite_g1_tensor(name: str, tensor: torch.Tensor) -> None:
    """Fail before an invalid G1 batch can corrupt optimizer state."""

    finite = torch.isfinite(tensor)
    if bool(finite.all()):
        return
    invalid = int((~finite).sum().item())
    raise FloatingPointError(
        f"Non-finite G1 tensor {name}: invalid={invalid}/{tensor.numel()}, "
        f"shape={tuple(tensor.shape)}, dtype={tensor.dtype}"
    )


logger = logging.getLogger(__name__)


# These values are loss-only physical metadata, not network activations.  In
# particular, adjacent 0.4 s query times become identical after BF16 rounding
# once an episode exceeds 64 s (for example, 64.8 and 65.2 both round to 65).
# Preserve their source FP32 values across model input device placement.
_G1_SPATIAL_FP32_METADATA_KEYS = frozenset(
    {
        "g1_spatial_query_anchor_xy_yaw",
        "g1_spatial_trajectory_origin_time_s",
        "g1_spatial_v2_query_control_step",
        "g1_spatial_v2_query_root_heading_yaw",
        "g1_spatial_v2_query_root_xyz",
        "g1_spatial_v2_query_time_s",
        "g1_spatial_v2_row_time_s",
        "g1_spatial_feedback_age_steps",
        "g1_spatial_feedback_target_fraction",
        "g1_spatial_action_data_std",
    }
)


def sample_g1_spatial_training_noise(
    actions: torch.Tensor,
    pair_count: int,
    sample_time,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample independent pair noise while matching diffusion difficulty in time."""

    noise = torch.randn_like(actions)
    time_batch_size = pair_count if pair_count > 0 else actions.shape[0]
    time = sample_time(time_batch_size, device=actions.device, dtype=actions.dtype)
    if pair_count > 0:
        if actions.shape[0] != 2 * pair_count:
            raise ValueError(
                f"Paired G1 batch must contain 2*pair_count rows, got "
                f"batch={actions.shape[0]}, pair_count={pair_count}"
            )
        time = torch.cat((time, time), dim=0)
    return noise, time[:, None, None]


def _g1_spatial_consistency_schedule_scale(
    step: int,
    warmup_steps: int,
    ramp_steps: int,
) -> float:
    """Return a smooth 0..1 auxiliary-loss scale at an optimizer step."""

    step = max(int(step), 0)
    warmup_steps = max(int(warmup_steps), 0)
    ramp_steps = max(int(ramp_steps), 0)
    if step < warmup_steps:
        return 0.0
    if ramp_steps == 0:
        return 1.0
    progress = min(max((step - warmup_steps) / float(ramp_steps), 0.0), 1.0)
    return progress * progress * (3.0 - 2.0 * progress)


@torch.no_grad()
def _g1_spatial_importance_quality_score(
    action_estimate: torch.Tensor,
    action_target: torch.Tensor,
    action_offset: torch.Tensor,
    action_scale: torch.Tensor,
    action_mask: torch.Tensor,
    groups: dict[str, int],
) -> torch.Tensor:
    """Return one dimensionless physical-error score per query.

    A value near one means that the query is around the deployment tolerance.
    The score deliberately contains no task-specific phase rule: task/progress
    grouping happens in the dataset and this physical score only measures how
    well the current model completes each group.
    """

    slices = action_group_slices(groups)
    offset = action_offset.float().view(-1, 1, action_estimate.shape[-1])
    scale = action_scale.float().view(-1, 1, action_estimate.shape[-1])
    predicted = action_estimate.float() * scale + offset
    target = action_target.float()
    mask = action_mask.float()

    def masked_rms(error_squared: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        reduce_dims = tuple(range(1, error_squared.ndim))
        numerator = (error_squared * valid).sum(dim=reduce_dims)
        denominator = valid.sum(dim=reduce_dims).clamp_min(1.0)
        return (numerator / denominator).clamp_min(0.0).sqrt()

    position_slice = slices["future_heading_xy_world_z_key_pos"]
    position_error_squared = (
        (predicted[..., position_slice] - target[..., position_slice])
        .reshape(predicted.shape[0], predicted.shape[1], 6, 3)
        .square()
        .sum(dim=-1)
    )
    position_valid = (
        mask[..., position_slice].reshape(predicted.shape[0], predicted.shape[1], 6, 3).amin(dim=-1)
    )
    position_score = masked_rms(position_error_squared, position_valid) / 0.03

    rotation_slice = slices["future_heading_key_rot"]
    predicted_rotation = normalize_quat_xyzw(
        action_estimate[..., rotation_slice]
        .reshape(action_estimate.shape[0], action_estimate.shape[1], 6, 4)
        .float()
    )
    target_rotation = normalize_quat_xyzw(
        target[..., rotation_slice].reshape(target.shape[0], target.shape[1], 6, 4)
    )
    dot = (predicted_rotation * target_rotation).sum(dim=-1).abs().clamp(0.0, 1.0)
    rotation_angle_squared = (2.0 * torch.acos(dot)).square()
    rotation_valid = (
        mask[..., rotation_slice].reshape(mask.shape[0], mask.shape[1], 6, 4).amin(dim=-1)
    )
    rotation_score = masked_rms(rotation_angle_squared, rotation_valid) / math.radians(5.0)

    control_slice = slices["extra_control_target"]
    control_error_squared = (predicted[..., control_slice] - target[..., control_slice]).square()
    control_valid = mask[..., control_slice]
    wrist_score = masked_rms(control_error_squared[..., :6], control_valid[..., :6]) / 0.05
    hand_score = masked_rms(control_error_squared[..., 6:], control_valid[..., 6:]) / 0.10

    # A capped mean is robust to one corrupt row while still prioritizing any
    # segment whose position, rotation, wrist or hand prediction is weak.
    components = torch.stack(
        (position_score, rotation_score, wrist_score, hand_score), dim=-1
    ).clamp(max=10.0)
    return components.mean(dim=-1)


class Gr00tN1d7ActionHead(nn.Module):
    """Action head component for flow matching diffusion policy."""

    supports_gradient_checkpointing = True

    def __init__(self, config: Gr00tN1d7Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        if config.use_alternate_vl_dit:
            self.model = AlternateVLDiT(
                **config.diffusion_model_cfg,
                cross_attention_dim=config.backbone_embedding_dim,
                attend_text_every_n_blocks=config.attend_text_every_n_blocks,
            )
            logger.info("Using AlternateVLDiT for diffusion model")
        else:
            self.model = DiT(
                **config.diffusion_model_cfg,
                cross_attention_dim=config.backbone_embedding_dim,
            )
            logger.info("Using DiT for diffusion model")
        self.action_dim = config.max_action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        state_encoder_input_dim = config.max_state_dim * config.state_history_length
        if config.use_g1_spatial_ref_head and int(config.g1_spatial_condition_dim) > 0:
            state_encoder_input_dim = config.max_state_dim
        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=state_encoder_input_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.g1_spatial_previous_chunk_segment_embedding = None
        residual_previous40 = bool(getattr(config, "g1_spatial_residual_previous40", False))
        absolute_previous40 = bool(getattr(config, "g1_spatial_absolute_previous40", False))
        if bool(getattr(config, "g1_spatial_rtc_enabled", False)):
            if (
                not absolute_previous40
                or residual_previous40
                or int(getattr(config, "g1_spatial_rtc_prefix_steps", 20)) != 20
                or getattr(config, "g1_spatial_rtc_training_prefix_source", "demonstration")
                not in ("demonstration", "mixed_predicted")
            ):
                raise ValueError(
                    "RTC requires absolute previous40 transport, prefix20 and an explicit training prefix source"
                )
        if residual_previous40 and absolute_previous40:
            raise ValueError(
                "Residual and absolute Spatial previous40 modes are mutually exclusive"
            )
        overlap40_condition = residual_previous40 or absolute_previous40
        if overlap40_condition and not bool(
            getattr(config, "g1_spatial_previous_chunk_conditioning", False)
        ):
            raise ValueError("Spatial previous40 requires previous-chunk conditioning")
        if bool(getattr(config, "g1_spatial_previous_chunk_conditioning", False)):
            if not bool(getattr(config, "use_g1_spatial_receding_v2_head", False)):
                raise ValueError("Previous-chunk conditioning is only valid for Spatial v2")
            if overlap40_condition:
                residual_contract = {
                    "action_horizon": 60,
                    "max_action_dim": 62,
                    "g1_spatial_previous_chunk_horizon": 40,
                    "g1_spatial_previous_chunk_abi": (
                        "aligned_overlap40_right_trivialized_so3_residual_v2"
                        if residual_previous40
                        else "aligned_overlap40_absolute_output_v1"
                    ),
                    "g1_spatial_rotation_residual_convention": (
                        "right_trivialized_xyzw" if residual_previous40 else ""
                    ),
                    "g1_spatial_absolute_action_output": True,
                }
                for field, expected in residual_contract.items():
                    actual = getattr(config, field, None)
                    if actual != expected:
                        raise ValueError(
                            f"Spatial previous40 config {field}={actual!r}; expected {expected!r}"
                        )
            self.g1_spatial_previous_chunk_segment_embedding = nn.Parameter(
                torch.zeros(1, 1, self.input_embedding_dim)
            )
            nn.init.normal_(
                self.g1_spatial_previous_chunk_segment_embedding,
                mean=0.0,
                std=0.02,
            )
        self.g1_spatial_conditioner = None
        if config.use_g1_spatial_ref_head:
            use_receding_v2 = bool(getattr(config, "use_g1_spatial_receding_v2_head", False))
            parse_groups = (
                parse_receding_v2_action_groups if use_receding_v2 else parse_action_groups
            )
            decoder_class = (
                G1SpatialRecedingV2ActionDecoder if use_receding_v2 else G1SpatialActionDecoder
            )
            conditioner_class = (
                G1SpatialRecedingV2Conditioner if use_receding_v2 else G1SpatialConditioner
            )
            self.g1_spatial_action_groups = parse_groups(
                config.g1_spatial_action_groups,
                self.action_dim,
                order=getattr(config, "g1_spatial_action_group_order", None),
            )
            self.action_decoder = decoder_class(
                num_categories=config.max_num_embodiments,
                input_dim=self.hidden_size,
                hidden_dim=self.hidden_size,
                action_groups=self.g1_spatial_action_groups,
                **({"action_horizon": int(config.action_horizon)} if use_receding_v2 else {}),
            )
            loss_weight = build_group_loss_weight(
                self.g1_spatial_action_groups,
                config.g1_spatial_action_loss_weights,
            )
            self.register_buffer(
                "g1_spatial_action_loss_weight",
                loss_weight.view(1, 1, -1),
                persistent=False,
            )
            if int(config.g1_spatial_condition_dim) > 0:
                self.g1_spatial_conditioner = conditioner_class(
                    condition_dim=int(config.g1_spatial_condition_dim),
                    hidden_dim=self.hidden_size,
                    output_dim=self.input_embedding_dim,
                    max_history_length=int(config.state_history_length),
                    zero_init=bool(config.g1_spatial_zero_init_conditioner),
                )
        else:
            self.g1_spatial_action_groups = None
            self.action_decoder = CategorySpecificMLP(
                num_categories=config.max_num_embodiments,
                input_dim=self.hidden_size,
                hidden_dim=self.hidden_size,
                output_dim=self.action_dim,
            )

        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )

        vl_self_attention_cfg = getattr(config, "vl_self_attention_cfg", None)
        if vl_self_attention_cfg and vl_self_attention_cfg.get("num_layers", 0) > 0:
            self.vl_self_attention = SelfAttentionTransformer(**vl_self_attention_cfg)
        else:
            self.vl_self_attention = nn.Identity()

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # State dropout parameters
        self.state_dropout_prob = config.state_dropout_prob

        # Pin the time-sampling Beta to CPU/fp32 explicitly. The action head can
        # be instantiated under a meta / no_init_weights default-device context
        # (e.g. nested from_pretrained). A Beta built from bare Python floats
        # would then place its concentration tensors on the meta device (or in
        # the active default dtype, e.g. bf16). With validate_args enabled that
        # already fails here in __init__ (Beta's internal .item() check cannot
        # run on meta); even with validation off, sample_time would later raise
        # or return garbage. Explicit device/dtype here makes the sampler depend
        # only on the config, not on the construction-time device/dtype context,
        # so the noise schedule is identical across SDPA/FA2/FA4 and meta vs.
        # real-device loads. config is the canonical source for these values.
        self.beta_dist = Beta(
            torch.tensor(float(config.noise_beta_alpha), dtype=torch.float32, device="cpu"),
            torch.tensor(float(config.noise_beta_beta), dtype=torch.float32, device="cpu"),
        )
        self.num_timestep_buckets = config.num_timestep_buckets
        self.set_trainable_parameters(
            config.tune_projector, config.tune_diffusion_model, config.tune_vlln
        )

    def set_trainable_parameters(
        self, tune_projector: bool, tune_diffusion_model: bool, tune_vlln: bool
    ):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        self.tune_vlln = tune_vlln
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.g1_spatial_conditioner is not None:
                self.g1_spatial_conditioner.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        if not tune_vlln:
            self.vlln.requires_grad_(False)
            self.vl_self_attention.requires_grad_(False)
        logger.debug(f"Tune action head projector: {self.tune_projector}")
        logger.debug(f"Tune action head diffusion model: {self.tune_diffusion_model}")
        logger.debug(f"Tune action head vlln: {self.tune_vlln}")
        # Check if any parameters are still trainable. If not, log a warning.
        if not tune_projector and not tune_diffusion_model and not tune_vlln:
            for name, p in self.named_parameters():
                if p.requires_grad:
                    logger.debug(f"Action head trainable parameter: {name}")
        if not any(p.requires_grad for p in self.parameters()):
            logger.warning("No action head trainable parameters found.")

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.g1_spatial_conditioner is not None:
                    self.g1_spatial_conditioner.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()
            if not self.tune_vlln:
                self.vlln.eval()
                self.vl_self_attention.eval()

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype)
        sample = (1 - sample) * self.config.noise_s
        return sample

    def process_backbone_output(self, backbone_output: BatchFeature) -> BatchFeature:
        backbone_features = backbone_output["backbone_features"]
        backbone_features = self.vlln(backbone_features)
        backbone_features = self.vl_self_attention(backbone_features)
        backbone_output["backbone_features"] = backbone_features
        return backbone_output

    def _apply_g1_spatial_conditioning(
        self,
        state_history: torch.Tensor,
    ) -> torch.Tensor:
        if self.g1_spatial_conditioner is None:
            raise RuntimeError("G1 spatial conditioner is not initialized")
        start = int(self.config.g1_spatial_condition_state_start)
        end = int(self.config.g1_spatial_condition_state_end)
        if end <= start:
            end = start + int(self.config.g1_spatial_condition_dim)
        condition = state_history[:, :, start:end]
        if condition.shape[-1] != int(self.config.g1_spatial_condition_dim):
            raise ValueError(
                "G1 spatial condition slice has width "
                f"{condition.shape[-1]}, expected {self.config.g1_spatial_condition_dim}. "
                "Check max_state_dim and G1_SPATIAL_CONDITION_SLICE."
            )
        condition_param = next(self.g1_spatial_conditioner.parameters())
        condition = condition.to(dtype=condition_param.dtype, device=condition_param.device)
        return self.g1_spatial_conditioner(condition)

    def _g1_current_heading_key_rotations(self, state_history: torch.Tensor) -> torch.Tensor:
        """Return current-frame G1 yaw-heading xyzw rotations as [B,K,4]."""

        if bool(getattr(self.config, "g1_spatial_state_gravity_hands_only", False)):
            # Explicit generation reference, NOT measured/estimated six-point
            # rotations. Shared by training and inference: no removed state
            # is recovered from metadata, labels, FK, or hidden side inputs.
            if getattr(self.config, "g1_spatial_rotation_flow_reference", None) != "identity":
                raise ValueError(
                    "State23 requires the same identity SO(3) source at train/inference"
                )
            expected_width = (
                85
                if bool(getattr(self.config, "g1_spatial_state_body_joint_angles", False))
                else 69
                if bool(getattr(self.config, "g1_spatial_state_measured_sixpoint_pose", False))
                else 27
                if bool(getattr(self.config, "g1_spatial_state_pelvis_anchor_pose", False))
                else 23
            )
            expected_history = int(self.config.state_history_length)
            if expected_history not in (1, 3) or (
                expected_history == 3 and expected_width not in (69, 85)
            ):
                raise ValueError("Reduced state history3 requires the measured state69 profile")
            if (
                self.config.g1_spatial_condition_dim != expected_width
                or state_history.shape[1] != expected_history
            ):
                raise ValueError(
                    f"Gravity/hands profile requires {expected_history} frames with {expected_width} effective channels"
                )
            identity = state_history.new_zeros((state_history.shape[0], 6, 4))
            identity[..., 3] = 1
            return identity
        start = int(getattr(self.config, "g1_spatial_state_rotation_start", 47))
        end = int(getattr(self.config, "g1_spatial_state_rotation_end", 71))
        values = state_history[:, -1, start:end]
        if values.shape[-1] <= 0 or values.shape[-1] % 4 != 0:
            raise ValueError(
                f"Invalid G1 current-rotation state slice {start}:{end}; "
                f"received width {values.shape[-1]}"
            )
        return normalize_quat_xyzw(values.reshape(values.shape[0], -1, 4))

    def _prepare_g1_previous_chunk_condition(
        self,
        action_input: BatchFeature,
        state_history: torch.Tensor,
    ) -> dict[str, torch.Tensor] | None:
        """Validate, augment and (for residual v2) extend the previous plan.

        Residual-v2 shares dropout with its residual base. RTC soft-overlap
        instead drops only editable condition tokens: committed prefix rows
        and the detached continuity target keep their original validity.
        """

        if self.g1_spatial_previous_chunk_segment_embedding is None:
            return None
        residual_previous40 = bool(getattr(self.config, "g1_spatial_residual_previous40", False))
        absolute_previous40 = bool(getattr(self.config, "g1_spatial_absolute_previous40", False))
        overlap40_condition = residual_previous40 or absolute_previous40
        if residual_previous40:
            keys = (
                "g1_spatial_residual_previous_chunk_aligned_action",
                "g1_spatial_residual_previous_chunk_valid_mask",
                "g1_spatial_residual_previous_chunk_available",
            )
        elif absolute_previous40:
            absolute_keys = (
                "g1_spatial_previous_chunk_aligned_action",
                "g1_spatial_previous_chunk_valid_mask",
                "g1_spatial_previous_chunk_available",
            )
            legacy_keys = (
                "g1_spatial_residual_previous_chunk_aligned_action",
                "g1_spatial_residual_previous_chunk_valid_mask",
                "g1_spatial_residual_previous_chunk_available",
            )
            has_absolute = any(key in action_input for key in absolute_keys)
            has_legacy = any(key in action_input for key in legacy_keys)
            if has_absolute and has_legacy:
                raise KeyError(
                    "Absolute previous40 input mixes generic and legacy residual-named keys"
                )
            keys = absolute_keys if has_absolute else legacy_keys
        else:
            keys = (
                "g1_spatial_previous_chunk_aligned_action",
                "g1_spatial_previous_chunk_valid_mask",
                "g1_spatial_previous_chunk_available",
            )
        missing = [key for key in keys if key not in action_input]
        if missing:
            raise KeyError(f"Previous-chunk conditioned v2 input lacks {missing}")
        previous = action_input[keys[0]]
        valid = action_input[keys[1]].reshape(previous.shape[0], previous.shape[1])
        available = action_input[keys[2]].reshape(previous.shape[0], -1)[:, :1]
        expected_horizon = (
            int(getattr(self.config, "g1_spatial_previous_chunk_horizon", 0))
            if overlap40_condition
            else int(self.config.action_horizon)
        )
        expected = (previous.shape[0], expected_horizon, int(self.config.max_action_dim))
        if tuple(previous.shape) != expected:
            raise ValueError(
                f"Previous chunk has shape {tuple(previous.shape)}; expected {expected}"
            )
        _require_finite_g1_tensor("previous_chunk", previous)
        _require_finite_g1_tensor("previous_chunk_valid", valid)
        _require_finite_g1_tensor("previous_chunk_available", available)
        valid = (valid > 0.5).to(previous.dtype)
        available = (available > 0.5).to(previous.dtype)
        valid = valid * available

        noisy_samples = torch.zeros(previous.shape[0], device=previous.device, dtype=torch.bool)
        dropped_samples = torch.zeros_like(noisy_samples)
        preaugmented = bool(action_input.get("g1_spatial_previous_augmentation_applied", False))
        if preaugmented:
            noisy_samples = action_input["g1_spatial_previous_noisy_samples"].bool().reshape(-1)
            dropped_samples = action_input["g1_spatial_previous_dropped_samples"].bool().reshape(-1)
            if bool((noisy_samples & dropped_samples).any()):
                raise ValueError("Previous noise/dropout branches overlap")
        if (
            overlap40_condition
            and self.training
            and not preaugmented
            and (
                not bool(getattr(self.config, "g1_spatial_rtc_enabled", False))
                or bool(getattr(self.config, "g1_spatial_rtc_soft_overlap", False))
            )
        ):
            dropout_probability = float(
                getattr(self.config, "g1_spatial_previous_chunk_dropout_prob", 0.10)
            )
            noise_probability = float(
                getattr(self.config, "g1_spatial_previous_chunk_noise_probability", 0.70)
            )
            clean_probability = float(
                getattr(self.config, "g1_spatial_previous_chunk_clean_prob", 0.20)
            )
            if (
                dropout_probability < 0.0
                or noise_probability < 0.0
                or clean_probability < 0.0
                or abs(dropout_probability + noise_probability + clean_probability - 1.0) > 1e-6
            ):
                raise ValueError(
                    "Previous40 dropout/noise/clean probabilities must be "
                    "non-negative and sum to one"
                )
            pair_count = int(
                action_input.get("g1_spatial_consistency_pair_count", torch.tensor(0)).item()
            )
            if pair_count:
                if previous.shape[0] != 2 * pair_count:
                    raise ValueError("Previous augmentation expects actual adjacent query pairs")
                draw = torch.rand(pair_count, device=previous.device).repeat(2)
            else:
                draw = torch.rand(previous.shape[0], device=previous.device)
            dropped_samples = draw < dropout_probability
            predicted_samples = (
                action_input.get(
                    "g1_spatial_predicted_previous",
                    torch.zeros(previous.shape[0], device=previous.device),
                ).reshape(-1)
                > 0.5
            )
            noisy_samples = (draw >= dropout_probability) & (
                draw < dropout_probability + noise_probability
            )
            # Cached predictions already contain structured model errors. Preserve
            # them as an explicit training branch; synthetic noise/dropout apply
            # to teacher previous only.
            noisy_samples = noisy_samples & ~predicted_samples
            dropped_samples = dropped_samples & ~predicted_samples
            effective_keep = (~dropped_samples).to(previous.dtype).view(-1, 1)
            condition_only_dropout = bool(
                getattr(self.config, "g1_spatial_rtc_enabled", False)
            ) and bool(getattr(self.config, "g1_spatial_rtc_soft_overlap", False))
            if not condition_only_dropout:
                valid = valid * effective_keep
                available = available * effective_keep
            if bool(noisy_samples.any()):
                if "g1_spatial_action_scale" not in action_input:
                    raise KeyError("Previous40 noise requires physical action scale metadata")
                if (
                    bool(getattr(self.config, "g1_spatial_previous_noise_require_data_std", False))
                    and "g1_spatial_action_data_std" not in action_input
                ):
                    raise ValueError("Previous noise requires actual per-dimension dataset std")
                previous = add_calibrated_receding_v2_previous_noise(
                    previous,
                    valid,
                    action_input.g1_spatial_action_scale.to(
                        device=previous.device, dtype=previous.dtype
                    ).reshape(previous.shape[0], -1),
                    noisy_samples,
                    position_std_m=float(
                        getattr(self.config, "g1_spatial_previous_position_noise_std_m", 0.0)
                    ),
                    position_clip_m=float(
                        getattr(self.config, "g1_spatial_previous_position_noise_clip_m", 0.0)
                    ),
                    rotation_std_rad=float(
                        getattr(self.config, "g1_spatial_previous_rotation_noise_std_rad", 0.0)
                    ),
                    rotation_clip_rad=float(
                        getattr(self.config, "g1_spatial_previous_rotation_noise_clip_rad", 0.0)
                    ),
                    wrist_std_rad=float(
                        getattr(self.config, "g1_spatial_previous_wrist_noise_std_rad", 0.0)
                    ),
                    wrist_clip_rad=float(
                        getattr(self.config, "g1_spatial_previous_wrist_noise_clip_rad", 0.0)
                    ),
                    hand_joint_std_rad=float(
                        getattr(
                            self.config,
                            "g1_spatial_previous_hand_joint_noise_std_rad",
                            0.0,
                        )
                    ),
                    hand_joint_clip_rad=float(
                        getattr(
                            self.config,
                            "g1_spatial_previous_hand_joint_noise_clip_rad",
                            0.0,
                        )
                    ),
                    temporal_kernel=int(
                        getattr(self.config, "g1_spatial_previous_noise_temporal_kernel", 7)
                    ),
                    minimum_action_scale=float(
                        getattr(self.config, "g1_spatial_previous_noise_min_action_scale", 1e-5)
                    ),
                    relative_std=float(
                        getattr(self.config, "g1_spatial_previous_noise_relative_std", 0.0)
                    ),
                    data_std=action_input.get("g1_spatial_action_data_std"),
                    groups=self.g1_spatial_action_groups,
                )

        prepared: dict[str, torch.Tensor] = {
            "previous": previous,
            "valid": valid,
            "available": available,
            "noisy_samples": noisy_samples,
            "dropped_samples": dropped_samples,
        }
        if bool(getattr(self.config, "g1_spatial_rtc_enabled", False)) and bool(
            getattr(self.config, "g1_spatial_rtc_soft_overlap", False)
        ):
            condition_keep = (~dropped_samples).to(previous.dtype).view(-1, 1)
            prepared["condition_valid"] = valid * condition_keep
            prepared["condition_available"] = available * condition_keep
        if residual_previous40:
            current_rotations = self._g1_current_heading_key_rotations(state_history)
            base, canonical_previous = build_receding_v2_residual_base(
                previous,
                valid,
                current_rotations,
                action_horizon=int(self.config.action_horizon),
                groups=self.g1_spatial_action_groups,
            )
            prepared["previous"] = canonical_previous
            prepared["base"] = base
        return prepared

    def _encode_g1_previous_chunk_condition(
        self,
        prepared: dict[str, torch.Tensor] | None,
        embodiment_id: torch.Tensor,
    ) -> torch.Tensor | None:
        """Encode the time-aligned preceding plan as separate DiT tokens.

        The processor has already normalized this physical trajectory with the
        same action statistics as the prediction target.  Invalid tail rows
        and the first query of an episode are hard-masked after projection so
        encoder biases cannot masquerade as a previous plan.
        """

        if prepared is None:
            return None
        rtc = bool(getattr(self.config, "g1_spatial_rtc_enabled", False))
        editable_tokens = rtc and bool(getattr(self.config, "g1_spatial_rtc_soft_overlap", False))
        if rtc and not editable_tokens:
            return None
        # Previous40 is already old[20:60] aligned to THIS query. Its last20
        # are old[40:60], corresponding to current editable actions[20:40].
        # Expose them as condition tokens, never as clamped output actions.
        previous = prepared["previous"].detach()
        valid = prepared["valid"]
        available = prepared["available"]
        position_start = 0
        if editable_tokens:
            valid = prepared.get("condition_valid", valid)
            available = prepared.get("condition_available", available)
            previous, valid = previous[:, 20:40], valid[:, 20:40]
            position_start = 20
        clean_timestep = torch.full(
            (previous.shape[0],),
            int(self.num_timestep_buckets if editable_tokens else self.num_timestep_buckets - 1),
            device=previous.device,
            dtype=torch.long,
        )
        features = self.action_encoder(previous, clean_timestep, embodiment_id)
        mask = (valid > 0.5).to(features.dtype) * (available > 0.5).to(features.dtype)
        if self.training and not (
            bool(getattr(self.config, "g1_spatial_residual_previous40", False))
            or bool(getattr(self.config, "g1_spatial_absolute_previous40", False))
        ):
            dropout_prob = float(
                getattr(self.config, "g1_spatial_previous_chunk_dropout_prob", 0.10)
            )
            if dropout_prob > 0.0:
                keep = (
                    torch.rand(previous.shape[0], 1, device=previous.device) >= dropout_prob
                ).to(features.dtype)
                mask = mask * keep
        features = features + self.g1_spatial_previous_chunk_segment_embedding.to(features)
        if self.config.add_pos_embed:
            pos_ids = torch.arange(
                position_start, position_start + previous.shape[1], device=previous.device
            )
            features = features + self.position_embedding(pos_ids).unsqueeze(0)
        return features * mask.unsqueeze(-1)

    def prepare_previous_training_anchors(self, batch):
        """Select noise/dropout once and reanchor teacher-noise in physical fp32.

        Called before model dtype placement in the full model. Direct head tests
        use the same path at forward entry. Inference never enters this method.
        """
        if not self.training or not bool(
            getattr(self.config, "g1_spatial_previous_noise_anchor", False)
        ):
            return batch
        if bool(batch.get("g1_spatial_previous_augmentation_applied", False)):
            return batch
        if bool(getattr(self.config, "g1_spatial_rtc_enabled", False)):
            raise ValueError("Noisy previous reference anchors require condition-token mode")
        prepared = self._prepare_g1_previous_chunk_condition(
            BatchFeature(data=batch), batch["state"]
        )
        from gr00t.data.self_forcing_anchor import prepare_noisy_previous_anchor

        return prepare_noisy_previous_anchor(batch, prepared)

    def forward(self, backbone_output: BatchFeature, action_input: BatchFeature) -> BatchFeature:
        """
        Forward pass through the action head.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - action: [B, action_horizon, action_dim] (during training)
                - embodiment_id: [B] (embodiment IDs)
                - action_mask: [B, action_horizon, action_dim]

        Returns:
            BatchFeature containing:
                - loss: action prediction loss
        """
        if self.training and bool(getattr(self.config, "g1_spatial_previous_noise_anchor", False)):
            action_input = BatchFeature(data=self.prepare_previous_training_anchors(action_input))
        # Set frozen modules to eval
        self.set_frozen_modules_to_eval_mode()

        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        device = vl_embeds.device
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("backbone_features", vl_embeds)

        # Get embodiment ID.
        embodiment_id = action_input.embodiment_id
        pair_count = 0
        if "g1_spatial_consistency_pair_count" in action_input:
            pair_count = int(action_input.g1_spatial_consistency_pair_count.item())

        def repeat_pair_sample(sample: torch.Tensor) -> torch.Tensor:
            if pair_count <= 0:
                return sample
            return torch.cat((sample, sample), dim=0)

        # Handle state history
        assert action_input.state.shape[1] == self.config.state_history_length
        state_history = action_input.state
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("state_history", state_history)

        # Embed state.
        if self.g1_spatial_conditioner is not None:
            state_features = self._apply_g1_spatial_conditioning(state_history)
        else:
            action_input.state = state_history.view(state_history.shape[0], 1, -1)
            state_features = self.state_encoder(action_input.state, embodiment_id)
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("state_features", state_features)
        # Dropout state features (training only): zero out dropped states.
        if self.training and self.state_dropout_prob > 0:
            dropout_batch_size = pair_count if pair_count > 0 else state_features.shape[0]
            do_dropout = (
                torch.rand(dropout_batch_size, device=state_features.device)
                < self.state_dropout_prob
            )
            do_dropout = repeat_pair_sample(do_dropout)
            do_dropout = do_dropout[:, None, None].to(dtype=state_features.dtype)
            state_features = state_features * (1 - do_dropout)

        # Previous-plan dropout is controlled independently inside its encoder;
        # the legacy state-dropout augmentation must not erase it 80% of the
        # time or the recurrent path will never become useful.
        prepared_previous = self._prepare_g1_previous_chunk_condition(action_input, state_history)
        rtc_enabled = bool(getattr(self.config, "g1_spatial_rtc_enabled", False))
        rtc_prefix, rtc_mask = (
            prepare_rtc_prefix(prepared_previous) if rtc_enabled else (None, None)
        )
        previous_chunk_features = self._encode_g1_previous_chunk_condition(
            prepared_previous, embodiment_id
        )
        if previous_chunk_features is not None:
            if self.g1_spatial_action_groups is not None:
                _require_finite_g1_tensor("previous_chunk_features", previous_chunk_features)
            state_features = torch.cat((state_features, previous_chunk_features), dim=1)

        # Embed noised action trajectory.
        absolute_actions = action_input.action
        residual_base = prepared_previous.get("base") if prepared_previous is not None else None
        residual_previous40 = bool(getattr(self.config, "g1_spatial_residual_previous40", False))
        if residual_previous40:
            if residual_base is None:
                raise RuntimeError("Residual Spatial v2 did not construct its 60-row base")
            actions = encode_receding_v2_action_residual(
                absolute_actions,
                residual_base,
                self.g1_spatial_action_groups,
            )
        else:
            actions = absolute_actions
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("actions", actions)
        # Adjacent requests are independent diffusion calls at deployment.
        # Reusing the same latent noise makes training-time consistency much
        # easier than complete multi-step inference and leaves visible chunk
        # boundary jitter. Keep a shared t per pair for matched difficulty,
        # but sample independent Euclidean and SO(3) noise for every row.
        noise, t = sample_g1_spatial_training_noise(actions, pair_count, self.sample_time)

        if bool(getattr(self.config, "g1_spatial_rtc_action_prior", False)):
            if not rtc_enabled or residual_previous40:
                raise ValueError("Action-prior bridge requires absolute RTC20")
            # Quaternion channels are constructed by the SO(3) flow below.
            euclidean_source = noise.clone()
            euclidean_source[..., 18:42] = noise.new_tensor([0, 0, 0, 1] * 6)
            noise = blend_prior(euclidean_source, prepared_previous, source=True)
        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise
        g1_slices = None
        rotation_source = None
        rotation_target = None
        rotation_velocity = None
        if self.g1_spatial_action_groups is not None:
            g1_slices = action_group_slices(self.g1_spatial_action_groups)
            rotation_slice = g1_slices["future_heading_key_rot"]
            rotation_width = int(self.g1_spatial_action_groups["future_heading_key_rot"])
            rotation_target = normalize_quat_xyzw(
                actions[..., rotation_slice].reshape(*actions.shape[:-1], rotation_width // 4, 4)
            )
            current_rotations = self._g1_current_heading_key_rotations(state_history)
            if current_rotations.shape[-2] != rotation_width // 4:
                raise ValueError(
                    "G1 current/target keypoint count mismatch: "
                    f"state={current_rotations.shape[-2]}, action={rotation_width // 4}"
                )
            current_rotations = current_rotations.unsqueeze(1).expand(-1, actions.shape[1], -1, -1)
            if residual_previous40:
                # The diffusion variable is now a right-relative SO(3)
                # element.  Its neutral source is identity, not the current
                # robot's absolute heading rotation; using the latter would
                # apply the current pose twice during reconstruction.
                rotation_flow_base = torch.zeros_like(current_rotations)
                rotation_flow_base[..., 3] = 1.0
            else:
                rotation_flow_base = current_rotations
            base_noise_std = float(
                getattr(self.config, "g1_spatial_rotation_base_noise_std_rad", 0.5)
            )
            # One latent rotation perturbation per keypoint is shared across
            # the whole chunk. Independent horizon noise injects artificial
            # frame-to-frame jitter and makes relative-rotation supervision
            # fight the absolute endpoint objective.
            shared_rotation_noise = base_noise_std * torch.randn(
                actions.shape[0],
                1,
                current_rotations.shape[-2],
                3,
                device=actions.device,
                dtype=actions.dtype,
            )
            rotation_source = so3_integrate_quat_xyzw(
                rotation_flow_base,
                shared_rotation_noise,
            )
            if bool(getattr(self.config, "g1_spatial_rtc_action_prior", False)):
                source_actions = noise.clone()
                source_actions[..., rotation_slice] = rotation_source.reshape(
                    *actions.shape[:2], 24
                )
                source_actions = blend_prior(source_actions, prepared_previous, source=True)
                rotation_source = source_actions[..., rotation_slice].reshape(
                    *actions.shape[:2], 6, 4
                )
            rotation_velocity = so3_relative_log_xyzw(rotation_source, rotation_target)
            rotation_t = so3_integrate_quat_xyzw(
                rotation_source, t.unsqueeze(-1) * rotation_velocity
            )
            noisy_trajectory = noisy_trajectory.clone()
            noisy_trajectory[..., rotation_slice] = rotation_t.reshape(
                *actions.shape[:-1], rotation_width
            )

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_timesteps = t_discretized
        if rtc_enabled:
            noisy_trajectory = clamp_rtc_prefix(noisy_trajectory, rtc_prefix, rtc_mask)
            action_timesteps = rtc_token_timesteps(
                t_discretized, rtc_mask, self.num_timestep_buckets
            )
        action_features = self.action_encoder(noisy_trajectory, action_timesteps, embodiment_id)
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("action_features", action_features)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        sa_embs = torch.cat((state_features, action_features), dim=1)
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("state_action_embeddings", sa_embs)
        vl_attn_mask = backbone_output.backbone_attention_mask
        dit_timesteps = (
            rtc_token_timesteps(
                t_discretized,
                rtc_mask,
                self.num_timestep_buckets,
                state_tokens=state_features.shape[1],
            )
            if rtc_enabled
            else t_discretized
        )

        if self.config.use_alternate_vl_dit:
            image_mask = backbone_output.image_mask
            backbone_attention_mask = backbone_output.backbone_attention_mask
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=dit_timesteps,
                return_all_hidden_states=True,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
            )
        else:
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=dit_timesteps,
                return_all_hidden_states=True,
            )

        pred = self.action_decoder(model_output, embodiment_id)
        if self.g1_spatial_action_groups is not None:
            pred = {name: value[:, -actions.shape[1] :] for name, value in pred.items()}
            pred["future_heading_key_rot"] = pred["future_heading_key_rot"].reshape(
                actions.shape[0], actions.shape[1], -1, 3
            )
            pred_actions = torch.zeros_like(actions)
            pred_actions[..., g1_slices["future_heading_xy_world_z_key_pos"]] = pred[
                "future_heading_xy_world_z_key_pos"
            ]
            extra_slice = g1_slices["extra_control_target"]
            pred_actions[..., extra_slice] = pred["extra_control_target"]
        else:
            pred_actions = pred[:, -actions.shape[1] :]
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("dit_output", model_output)
            _require_finite_g1_tensor("pred_actions", pred_actions)

        # Slice out only the action portion of pred and target.
        action_mask = action_input.action_mask
        temporal_valid_mask = action_mask
        if self.g1_spatial_action_groups is not None and bool(
            getattr(
                self.config,
                "g1_spatial_require_full_horizon_supervision",
                True,
            )
        ):
            expected_horizon = int(self.config.action_horizon)
            if actions.shape[1] != expected_horizon or action_mask.shape[1] != expected_horizon:
                raise ValueError(
                    "G1 spatial training requires the complete action horizon: "
                    f"expected H={expected_horizon}, action={tuple(actions.shape)}, "
                    f"mask={tuple(action_mask.shape)}"
                )
            # Every output is a genuine horizon value: six xyz points, six
            # SO(3) rotations, six wrists and fourteen noised hand-joint values.
            required_slices = [
                g1_slices["future_heading_xy_world_z_key_pos"],
                g1_slices["future_heading_key_rot"],
                g1_slices["extra_control_target"],
            ]
            required_mask = torch.cat(
                [action_mask[..., group_slice] for group_slice in required_slices],
                dim=-1,
            )
            invalid = required_mask < 0.5
            if torch.any(invalid):
                invalid_per_step = invalid.reshape(invalid.shape[0], invalid.shape[1], -1).any(
                    dim=-1
                )
                locations = torch.nonzero(invalid_per_step, as_tuple=False).detach().cpu().tolist()
                raise ValueError(
                    "G1 spatial trajectory supervision is partially masked; all "
                    f"{expected_horizon} timesteps must supervise position, rotation, wrist "
                    "and hand joints. "
                    f"Invalid [batch, timestep] entries: {locations[:16]}"
                )
        # Validate the original dataset mask above; only RTC may exclude the
        # known prefix, consistently across ALL primary/physical/overlap losses.
        if rtc_enabled:
            action_mask = rtc_suffix_loss_mask(action_mask, rtc_mask)
        loss_weight = getattr(self, "g1_spatial_action_loss_weight", None)
        raw_action_loss = F.mse_loss(pred_actions, velocity, reduction="none")
        if self.g1_spatial_action_groups is not None:
            # This diagnostic covers Euclidean position, wrist and hand-joint
            # flow variables. SO(3) tangent flow is logged separately.
            euclidean_mask = action_mask.clone()
            euclidean_mask[..., g1_slices["future_heading_key_rot"]] = 0
            action_mask_for_flow = euclidean_mask
        else:
            action_mask_for_flow = action_mask
        if loss_weight is not None:
            loss_weight = loss_weight.to(device=action_mask.device, dtype=action_mask.dtype)
            action_weight_mask = action_mask_for_flow * loss_weight
            action_loss = raw_action_loss * action_weight_mask
            action_reduced_loss = action_loss.sum() / (action_weight_mask.sum() + 1e-6)
        else:
            action_weight_mask = action_mask_for_flow
            action_loss = raw_action_loss * action_weight_mask
            action_reduced_loss = action_loss.sum() / (action_weight_mask.sum() + 1e-6)
        # The zero flow-loss contract is specific to the G1 spatial head, whose
        # decoded physical objectives provide the supervision.  A native action
        # head has none of those objectives and must retain standard flow
        # matching; otherwise it reports a finite action diagnostic while the
        # optimization loss and all gradients are exactly zero.
        if self.g1_spatial_action_groups is None:
            flow_loss_weight = 1.0
        else:
            flow_loss_weight = float(getattr(self.config, "g1_spatial_flow_loss_weight", 0.0))
        loss = flow_loss_weight * action_reduced_loss
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("action_loss", action_loss)
            _require_finite_g1_tensor("reduced_action_loss", loss)

        loss_metrics = {
            "mask/action_count": action_mask.sum().detach(),
            "mask/action_fraction": action_mask.to(dtype=torch.float32).mean().detach(),
        }
        if rtc_enabled:
            loss_metrics["metric/rtc/prefix_steps_mean"] = (
                rtc_mask.float().sum(dim=1).mean().detach()
            )
            loss_metrics["metric/rtc/conditioned_fraction"] = (
                rtc_mask.any(dim=1).float().mean().detach()
            )
            loss_metrics["metric/rtc/supervised_steps_mean"] = (
                (action_mask[..., :62].amax(dim=-1) > 0.5).float().sum(dim=1).mean().detach()
            )
            mixed_prefix = (
                getattr(self.config, "g1_spatial_rtc_training_prefix_source", "demonstration")
                == "mixed_predicted"
            )
            loss_metrics["metric/rtc/external_cache_enabled"] = actions.new_tensor(
                float(mixed_prefix)
            )
            if mixed_prefix:
                if self.training and "g1_spatial_predicted_previous" not in action_input:
                    raise ValueError("Mixed RTC training is missing late-bound feedback metrics")
                used = action_input.get(
                    "g1_spatial_predicted_previous", actions.new_zeros(actions.shape[0])
                ).float()
                loss_metrics["metric/rtc/predicted_prefix_fraction"] = used.mean().detach()
                target_fraction = action_input.get(
                    "g1_spatial_feedback_target_fraction", actions.new_zeros(())
                )
                loss_metrics["metric/rtc/predicted_prefix_target_fraction"] = (
                    target_fraction.float().mean().detach()
                )
        if (
            prepared_previous is not None
            and (not rtc_enabled or mixed_prefix)
            and (
                residual_previous40
                or bool(getattr(self.config, "g1_spatial_absolute_previous40", False))
            )
        ):
            if "g1_spatial_predicted_previous_eligible" in action_input:
                loss_metrics["metric/previous/cache_coverage"] = (
                    action_input.g1_spatial_predicted_previous_eligible.float().mean().detach()
                )
            if "g1_spatial_predicted_previous" in action_input:
                loss_metrics["metric/previous/predicted_fraction"] = (
                    action_input.g1_spatial_predicted_previous.float().mean().detach()
                )
            if "g1_spatial_feedback_unavailable_fraction" in action_input:
                loss_metrics["metric/previous/unavailable_fraction"] = (
                    action_input.g1_spatial_feedback_unavailable_fraction.float().mean().detach()
                )
            if "g1_spatial_feedback_age_steps" in action_input:
                used = action_input.g1_spatial_predicted_previous.float()
                ages = action_input.g1_spatial_feedback_age_steps.float()
                loss_metrics["metric/previous/cache_age_steps"] = (
                    ages * used
                ).sum().detach() / used.sum().clamp_min(1)
                loss_metrics["metric/previous/cache_max_age_steps"] = ages.max().detach()
            loss_metrics["metric/previous/noisy_fraction"] = (
                prepared_previous["noisy_samples"].float().mean().detach()
            )
            loss_metrics["metric/previous/dropout_fraction"] = (
                prepared_previous["dropped_samples"].float().mean().detach()
            )
            predicted_flags = (
                action_input.get(
                    "g1_spatial_predicted_previous", actions.new_zeros(actions.shape[0])
                ).reshape(-1)
                > 0.5
            )
            clean_flags = (
                ~predicted_flags
                & ~prepared_previous["noisy_samples"]
                & ~prepared_previous["dropped_samples"]
            )
            loss_metrics["metric/previous/clean_gt_fraction"] = clean_flags.float().mean().detach()
            loss_metrics["metric/previous/condition_token_count"] = actions.new_tensor(
                float(
                    previous_chunk_features.shape[1] if previous_chunk_features is not None else 0
                )
            )
            if "g1_spatial_previous_anchor_source" in action_input:
                sources = action_input["g1_spatial_previous_anchor_source"]
                loss_metrics["metric/previous/noisy_reference_anchor_fraction"] = (
                    (sources == 1).float().mean().detach()
                )
                loss_metrics["metric/previous/model_reference_anchor_fraction"] = (
                    (sources == 2).float().mean().detach()
                )
                dropped = prepared_previous["dropped_samples"]
                loss_metrics["metric/previous/dropout_non_gt_anchor_fraction"] = (
                    (dropped & (sources != 0)).float().mean().detach()
                )
            loss_metrics["metric/previous/valid_fraction"] = (
                prepared_previous["valid"].float().mean().detach()
            )
            noise_min_scale = float(
                getattr(self.config, "g1_spatial_previous_noise_min_action_scale", 1e-5)
            )
            noise_relative_std = float(
                getattr(self.config, "g1_spatial_previous_noise_relative_std", 0.0)
            )
            loss_metrics["metric/previous/noise_relative_std"] = actions.new_tensor(
                noise_relative_std, dtype=torch.float32
            )
            loss_metrics["metric/state/noise_relative_std"] = actions.new_tensor(
                float(getattr(self.config, "g1_spatial_state_noise", {}).get("relative_std", 0.0)),
                dtype=torch.float32,
            )
            loss_metrics["metric/previous/noise_min_action_scale"] = actions.new_tensor(
                noise_min_scale, dtype=torch.float32
            )
            if "g1_spatial_action_scale" in action_input:
                loss_metrics["metric/previous/noise_lowvariance_channels"] = (
                    (
                        action_input.g1_spatial_action_scale.reshape(actions.shape[0], -1).abs()
                        < noise_min_scale
                    )
                    .float()
                    .sum(-1)
                    .mean()
                    .detach()
                )
        if self.g1_spatial_action_groups is not None and flow_loss_weight == 0.0:
            # This is not part of the Spatial objective.  It is opt-in because
            # the quaternion slice is generated by the separate SO(3) tangent
            # field, making aggregate raw action MSE actively misleading.
            if bool(getattr(self.config, "g1_spatial_log_unoptimized_flow_diagnostics", False)):
                loss_metrics["diagnostic/unoptimized_euclidean_flow_mse"] = (
                    action_reduced_loss.detach()
                )
            loss_metrics["loss/action_flow_weighted"] = (
                flow_loss_weight * action_reduced_loss
            ).detach()
        else:
            all_action_flow_mse = (
                (raw_action_loss * action_mask).sum() / (action_mask.sum() + 1e-6)
            ).detach()
            loss_metrics["loss/action"] = action_reduced_loss.detach()
            loss_metrics["loss/action_weighted"] = (flow_loss_weight * action_reduced_loss).detach()
            loss_metrics["loss/action_mse"] = all_action_flow_mse
        if self.g1_spatial_action_groups is not None:
            loss_metrics["mask/g1_supervised_horizon_steps"] = torch.as_tensor(
                actions.shape[1], device=actions.device, dtype=torch.float32
            )
            if rtc_enabled:
                loss_metrics["mask/g1_total_horizon_steps"] = loss_metrics[
                    "mask/g1_supervised_horizon_steps"
                ]
                loss_metrics["mask/g1_supervised_horizon_steps"] = loss_metrics[
                    "metric/rtc/supervised_steps_mean"
                ]
        if self.g1_spatial_action_groups is not None:
            slices = action_group_slices(self.g1_spatial_action_groups)
            for name, group_slice in slices.items():
                group_mask = action_mask[..., group_slice]
                group_raw_loss = raw_action_loss[..., group_slice]
                group_weighted_loss = action_loss[..., group_slice]
                if loss_weight is not None:
                    group_weight_mask = action_weight_mask[..., group_slice]
                else:
                    group_weight_mask = group_mask
                safe_name = name.replace("/", "_")
                loss_metrics[f"mask/action_count/{safe_name}"] = group_mask.sum().detach()
                if flow_loss_weight == 0.0 and not bool(
                    getattr(
                        self.config,
                        "g1_spatial_log_unoptimized_flow_diagnostics",
                        False,
                    )
                ):
                    continue
                metric_root = (
                    "diagnostic/unoptimized_action_flow_mse"
                    if flow_loss_weight == 0.0
                    else "loss/action_mse"
                )
                loss_metrics[f"{metric_root}/{safe_name}"] = (
                    (group_raw_loss * group_mask).sum() / (group_mask.sum() + 1e-6)
                ).detach()
                if flow_loss_weight != 0.0:
                    loss_metrics[f"loss/action_weighted/{safe_name}"] = (
                        group_weighted_loss.sum() / (group_weight_mask.sum() + 1e-6)
                    ).detach()

        physics_loss = None
        physics_terms = {}
        action_estimate = None
        if self.g1_spatial_action_groups is not None:
            # Rectified-flow endpoint from the sampled state x_t is
            # x_hat_1 = x_t + (1-t) * v_hat(x_t, t). This applies to all
            # Euclidean variables, including the 15-step hand-joint trajectory.
            action_estimate = rectified_flow_endpoint(noisy_trajectory, pred_actions, t)
            rotation_slice = g1_slices["future_heading_key_rot"]
            # The decoder predicts the vector field at rotation_t. Estimate
            # the endpoint by integrating only the remaining interval.
            rotation_endpoint = so3_integrate_quat_xyzw(
                rotation_t,
                (1.0 - t).unsqueeze(-1) * pred["future_heading_key_rot"],
            )
            action_estimate[..., rotation_slice] = rotation_endpoint.reshape(
                *actions.shape[:-1], rotation_slice.stop - rotation_slice.start
            ).to(dtype=action_estimate.dtype)
            if rtc_enabled:
                action_estimate = clamp_rtc_prefix(action_estimate, rtc_prefix, rtc_mask)
            if residual_previous40:
                # The vector field and SO(3) tangent flow above live in
                # residual space.  From here onward every physics, imitation
                # and overlap objective must see the reconstructed public
                # absolute action ABI.
                action_estimate = reconstruct_receding_v2_absolute_action(
                    action_estimate,
                    residual_base,
                    self.g1_spatial_action_groups,
                )
                _require_finite_g1_tensor("reconstructed_absolute_action_estimate", action_estimate)
        if (
            self.g1_spatial_action_groups is not None
            and float(getattr(self.config, "g1_spatial_physics_loss_weight", 0.0)) > 0.0
        ):
            # Physics losses are evaluated at the reconstructed endpoint, not
            # on the vector field itself. Dense v2 trajectories additionally
            # decode to physical units and divide finite differences by the
            # fixed 20 ms reference dt; v1 retains its historical formulation.
            if bool(getattr(self.config, "use_g1_spatial_receding_v2_head", False)):
                if (
                    "g1_spatial_action_offset" not in action_input
                    or "g1_spatial_action_scale" not in action_input
                ):
                    raise KeyError(
                        "Spatial v2 physics loss requires physical action affine metadata"
                    )
                offset = action_input.g1_spatial_action_offset.to(
                    device=action_estimate.device, dtype=torch.float32
                ).view(-1, 1, action_estimate.shape[-1])
                scale = action_input.g1_spatial_action_scale.to(
                    device=action_estimate.device, dtype=torch.float32
                ).view(-1, 1, action_estimate.shape[-1])
                physical_action_estimate = action_estimate.float() * scale + offset
                physics_terms = g1_spatial_receding_v2_physics_losses(
                    physical_action_estimate,
                    self.g1_spatial_action_groups,
                    action_mask,
                    reference_dt_s=float(getattr(self.config, "g1_spatial_reference_step_s", 0.02)),
                )
            else:
                physics_terms = g1_spatial_physics_losses(
                    action_estimate,
                    self.g1_spatial_action_groups,
                    action_mask,
                    quat_group=str(
                        getattr(self.config, "g1_spatial_quat_group", "future_heading_key_rot")
                    ),
                    quat_width=int(getattr(self.config, "g1_spatial_quat_width", 4)),
                )
            physics_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)
            physics_loss = physics_loss + float(
                getattr(self.config, "g1_spatial_quat_unit_loss_weight", 1.0)
            ) * physics_terms.get("quat_unit", torch.zeros_like(physics_loss))
            if not bool(getattr(self.config, "g1_spatial_unified_temporal_consistency", False)):
                physics_loss = physics_loss + float(
                    getattr(self.config, "g1_spatial_quat_smooth_loss_weight", 0.25)
                ) * physics_terms.get("quat_geodesic_smooth", torch.zeros_like(physics_loss))
                physics_loss = physics_loss + float(
                    getattr(self.config, "g1_spatial_temporal_accel_loss_weight", 0.01)
                ) * physics_terms.get("temporal_accel", torch.zeros_like(physics_loss))
            for name, term in physics_terms.items():
                _require_finite_g1_tensor(f"physics_{name}", term)
                loss_metrics[f"loss/physics/{name}"] = term.detach()
            _require_finite_g1_tensor("physics_loss", physics_loss)
            physics_weight = float(getattr(self.config, "g1_spatial_physics_loss_weight", 0.05))
            loss_metrics["loss/physics"] = physics_loss.detach()
            loss_metrics["loss/physics_weighted"] = (physics_weight * physics_loss).detach()
            loss = (
                loss
                + float(getattr(self.config, "g1_spatial_physics_loss_weight", 0.05)) * physics_loss
            )
            _require_finite_g1_tensor("total_loss", loss)

        keypoint_position_loss = None
        keypoint_position_terms = {}
        rotation_geodesic_loss = None
        extra_control_loss = None
        extra_control_terms = {}
        async_consistency_loss = None
        async_consistency_terms = {}
        keypoint_position_weight = float(
            getattr(self.config, "g1_spatial_keypoint_position_loss_weight", 0.0)
        )
        if (
            self.g1_spatial_action_groups is not None
            and keypoint_position_weight > 0.0
            and "g1_spatial_action_target" in action_input
            and "g1_spatial_action_offset" in action_input
            and "g1_spatial_action_scale" in action_input
        ):
            if action_estimate is None:
                action_estimate = rectified_flow_endpoint(noisy_trajectory, pred_actions, t)
            keypoint_position_terms = g1_spatial_keypoint_position_losses(
                action_estimate,
                action_input.g1_spatial_action_target,
                action_input.g1_spatial_action_offset,
                action_input.g1_spatial_action_scale,
                self.g1_spatial_action_groups,
                action_mask,
            )
            pair_weight = float(getattr(self.config, "g1_spatial_keypoint_pair_loss_weight", 0.25))
            keypoint_position_loss = torch.zeros_like(loss)
            if "keypoint_position_mse" in keypoint_position_terms:
                keypoint_position_loss = (
                    keypoint_position_loss + keypoint_position_terms["keypoint_position_mse"]
                )
            if "keypoint_pair_mse" in keypoint_position_terms:
                keypoint_position_loss = (
                    keypoint_position_loss
                    + pair_weight * (keypoint_position_terms["keypoint_pair_mse"])
                )
            for name, term in keypoint_position_terms.items():
                _require_finite_g1_tensor(name, term)
                loss_metrics[f"loss/keypoint/{name}"] = term.detach()
            loss_metrics["loss/keypoint/position_weighted"] = (
                keypoint_position_weight * keypoint_position_loss
            ).detach()
            if "keypoint_position_mse" in keypoint_position_terms:
                loss_metrics["metric/action/position_rmse_cm"] = (
                    keypoint_position_terms["keypoint_position_mse"].clamp_min(0).sqrt() * 100.0
                ).detach()
            loss = loss + keypoint_position_weight * keypoint_position_loss
            _require_finite_g1_tensor("total_loss_with_keypoint_positions", loss)
        rotation_geodesic_weight = float(
            getattr(self.config, "g1_spatial_rotation_geodesic_loss_weight", 0.0)
        )
        rotation_flow_weight = float(
            getattr(self.config, "g1_spatial_rotation_flow_loss_weight", 1.0)
        )
        if residual_previous40:
            # Residual flow is only an internal parameterization. The endpoint
            # is reconstructed to absolute actions before all physical losses.
            rotation_flow_weight = 0.0
        if (
            self.g1_spatial_action_groups is not None
            and (rotation_geodesic_weight > 0.0 or rotation_flow_weight > 0.0)
            and "g1_spatial_action_target" in action_input
            and "g1_spatial_action_offset" in action_input
            and "g1_spatial_action_scale" in action_input
        ):
            if action_estimate is None:
                action_estimate = rectified_flow_endpoint(noisy_trajectory, pred_actions, t)
            rotation_terms = g1_spatial_rotation_losses(
                action_estimate,
                action_input.g1_spatial_action_target,
                action_input.g1_spatial_action_offset,
                action_input.g1_spatial_action_scale,
                self.g1_spatial_action_groups,
                action_mask,
                quat_group=str(
                    getattr(self.config, "g1_spatial_quat_group", "future_heading_key_rot")
                ),
                quat_width=int(getattr(self.config, "g1_spatial_quat_width", 4)),
            )
            rotation_geodesic_loss = rotation_terms["absolute_geodesic_rad2"]
            relative_weight = float(
                getattr(self.config, "g1_spatial_rotation_relative_loss_weight", 0.25)
            )
            norm_weight = float(
                getattr(self.config, "g1_spatial_rotation_quat_norm_loss_weight", 0.01)
            )
            rotation_aux_loss = (
                rotation_geodesic_loss
                + relative_weight * rotation_terms["relative_geodesic_rad2"]
                + norm_weight * rotation_terms["quat_norm"]
            )
            rotation_loss = rotation_geodesic_weight * rotation_aux_loss
            if rotation_flow_weight > 0.0:
                rotation_slice = g1_slices["future_heading_key_rot"]
                rotation_mask = (
                    action_mask[..., rotation_slice]
                    .reshape(*action_mask.shape[:-1], -1, 4)
                    .to(dtype=torch.float32)
                    .mean(dim=-1)
                )
                rotation_flow_error = (
                    (pred["future_heading_key_rot"].float() - rotation_velocity.float())
                    .square()
                    .sum(dim=-1)
                )
                rotation_flow_loss = (rotation_flow_error * rotation_mask).sum() / (
                    rotation_mask.sum() * 3.0 + 1e-6
                )
                rotation_loss = rotation_loss + rotation_flow_weight * rotation_flow_loss
            for name, term in rotation_terms.items():
                _require_finite_g1_tensor(f"rotation_{name}", term)
                loss_metrics[f"loss/rotation/{name}"] = term.detach()
            if rotation_flow_weight > 0.0:
                loss_metrics["loss/rotation/so3_flow_mse"] = rotation_flow_loss.detach()
                loss_metrics["loss/rotation/so3_flow_weighted"] = (
                    rotation_flow_weight * rotation_flow_loss
                ).detach()
            loss_metrics["loss/rotation/geodesic_weighted"] = (
                rotation_geodesic_weight * rotation_aux_loss
            ).detach()
            loss_metrics["metric/action/rotation_rmse_deg"] = (
                rotation_geodesic_loss.clamp_min(0).sqrt() * (180.0 / math.pi)
            ).detach()
            loss = loss + rotation_loss
            _require_finite_g1_tensor("total_loss_with_rotation", loss)
        extra_control_weight = float(
            getattr(self.config, "g1_spatial_extra_control_loss_weight", 0.0)
        )
        if (
            self.g1_spatial_action_groups is not None
            and extra_control_weight > 0.0
            and "g1_spatial_action_target" in action_input
            and "g1_spatial_action_offset" in action_input
            and "g1_spatial_action_scale" in action_input
        ):
            if action_estimate is None:
                action_estimate = rectified_flow_endpoint(noisy_trajectory, pred_actions, t)
            extra_control_terms = g1_spatial_extra_control_losses(
                action_estimate,
                action_input.g1_spatial_action_target,
                action_input.g1_spatial_action_offset,
                action_input.g1_spatial_action_scale,
                self.g1_spatial_action_groups,
                action_mask,
                wrist_dim=int(getattr(self.config, "g1_spatial_extra_control_wrist_dim", 6)),
            )
            if extra_control_terms:
                wrist_control_weight = float(
                    getattr(self.config, "g1_spatial_extra_control_wrist_loss_weight", 1.0)
                )
                hand_joint_weight = float(
                    getattr(self.config, "g1_spatial_hand_joint_loss_weight", 1.0)
                )
                extra_control_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)
                if "wrist_mse_rad2" in extra_control_terms:
                    extra_control_loss = (
                        extra_control_loss
                        + wrist_control_weight * extra_control_terms["wrist_mse_rad2"]
                    )
                if "hand_joint_mse_rad2" in extra_control_terms:
                    # Native-style absolute hand joints remain continuous
                    # Euclidean diffusion values and are never thresholded.
                    extra_control_loss = (
                        extra_control_loss
                        + hand_joint_weight * (extra_control_terms["hand_joint_mse_rad2"])
                    )
                extra_slice = g1_slices["extra_control_target"]
                hand_slice = slice(extra_slice.start + 6, extra_slice.stop)
                action_offset = action_input.g1_spatial_action_offset.to(
                    device=action_estimate.device, dtype=torch.float32
                ).view(-1, 1, action_estimate.shape[-1])
                action_scale = action_input.g1_spatial_action_scale.to(
                    device=action_estimate.device, dtype=torch.float32
                ).view(-1, 1, action_estimate.shape[-1])
                hand_prediction = (action_estimate.float() * action_scale + action_offset)[
                    ..., hand_slice
                ]
                hand_target = action_input.g1_spatial_action_target.to(
                    device=action_estimate.device, dtype=torch.float32
                )[..., hand_slice]
                hand_mask = action_mask[..., hand_slice].to(dtype=torch.float32)
                for name, term in extra_control_terms.items():
                    _require_finite_g1_tensor(f"extra_control_{name}", term)
                    loss_metrics[f"loss/control/{name}"] = term.detach()
                loss_metrics["loss/control/wrist_weighted"] = (
                    wrist_control_weight
                    * extra_control_terms.get(
                        "wrist_mse_rad2", torch.zeros_like(extra_control_loss)
                    )
                ).detach()
                loss_metrics["loss/control/hand_joint_weighted"] = (
                    hand_joint_weight
                    * extra_control_terms.get(
                        "hand_joint_mse_rad2", torch.zeros_like(extra_control_loss)
                    )
                ).detach()
                loss_metrics["metric/action/hand_joint_rmse_rad"] = torch.sqrt(
                    ((hand_prediction - hand_target).square() * hand_mask).sum()
                    / (hand_mask.sum() + 1e-6)
                ).detach()
                loss_metrics["loss/control/weighted"] = (
                    extra_control_weight * extra_control_loss
                ).detach()
                if "wrist_mse_rad2" in extra_control_terms:
                    loss_metrics["metric/action/wrist_rmse_rad"] = (
                        extra_control_terms["wrist_mse_rad2"].clamp_min(0).sqrt()
                    ).detach()
                loss = loss + extra_control_weight * extra_control_loss
                _require_finite_g1_tensor("total_loss_with_extra_control", loss)
        unified_temporal_enabled = bool(
            getattr(self.config, "g1_spatial_unified_temporal_consistency", False)
        )
        shared_cross_query = unified_temporal_enabled and bool(
            getattr(self.config, "g1_spatial_unified_temporal_cross_query", False)
        )
        if shared_cross_query and pair_count <= 0:
            raise ValueError("Cross-query temporal objective requires actual adjacent query pairs")
        if pair_count > 0 and (not unified_temporal_enabled or shared_cross_query):
            required_metadata = (
                "g1_spatial_query_anchor_xy_yaw",
                "g1_spatial_trajectory_origin_time_s",
            )
            missing_metadata = [name for name in required_metadata if name not in action_input]
            if missing_metadata:
                raise KeyError(
                    f"Paired G1 consistency batch is missing loss-only metadata: {missing_metadata}"
                )
            async_consistency_terms = g1_spatial_async_overlap_consistency_losses(
                action_estimate,
                action_input.g1_spatial_action_offset,
                action_input.g1_spatial_action_scale,
                self.g1_spatial_action_groups,
                action_mask,
                action_input.g1_spatial_query_anchor_xy_yaw,
                action_input.g1_spatial_trajectory_origin_time_s,
                pair_count,
                reference_step_s=float(getattr(self.config, "g1_spatial_reference_step_s", 0.1)),
                position_tolerance_m=float(
                    getattr(
                        self.config,
                        "g1_spatial_consistency_position_tolerance_m",
                        0.01,
                    )
                ),
                rotation_tolerance_rad=float(
                    getattr(
                        self.config,
                        "g1_spatial_consistency_rotation_tolerance_rad",
                        0.0349065850,
                    )
                ),
                wrist_tolerance_rad=float(
                    getattr(
                        self.config,
                        "g1_spatial_consistency_wrist_tolerance_rad",
                        0.03,
                    )
                ),
                hand_joint_tolerance_rad=float(
                    getattr(
                        self.config,
                        "g1_spatial_consistency_hand_joint_tolerance_rad",
                        0.10,
                    )
                ),
                decay_s=float(getattr(self.config, "g1_spatial_consistency_decay_s", 0.5)),
                activation_step=(
                    None
                    if int(getattr(self.config, "g1_spatial_consistency_activation_step", -1)) < 0
                    else int(getattr(self.config, "g1_spatial_consistency_activation_step", -1))
                ),
                pre_activation_weight=float(
                    getattr(
                        self.config,
                        "g1_spatial_consistency_pre_activation_weight",
                        0.25,
                    )
                ),
                position_velocity_tolerance_m_s=float(
                    getattr(
                        self.config,
                        "g1_spatial_consistency_position_velocity_tolerance_m_s",
                        0.10,
                    )
                ),
                position_acceleration_tolerance_m_s2=float(
                    getattr(
                        self.config,
                        "g1_spatial_consistency_position_acceleration_tolerance_m_s2",
                        1.0,
                    )
                ),
                rotation_velocity_tolerance_rad_s=float(
                    getattr(
                        self.config,
                        "g1_spatial_consistency_rotation_velocity_tolerance_rad_s",
                        0.5,
                    )
                ),
            )
            position_consistency_weight = float(
                getattr(self.config, "g1_spatial_consistency_position_loss_weight", 0.05)
            )
            rotation_consistency_weight = float(
                getattr(self.config, "g1_spatial_consistency_rotation_loss_weight", 0.05)
            )
            hand_consistency_weight = float(
                getattr(self.config, "g1_spatial_consistency_hand_joint_loss_weight", 0.02)
            )
            wrist_consistency_weight = float(
                getattr(self.config, "g1_spatial_consistency_wrist_loss_weight", 0.05)
            )
            position_velocity_consistency_weight = float(
                getattr(
                    self.config,
                    "g1_spatial_consistency_position_velocity_loss_weight",
                    0.0,
                )
            )
            position_acceleration_consistency_weight = float(
                getattr(
                    self.config,
                    "g1_spatial_consistency_position_acceleration_loss_weight",
                    0.0,
                )
            )
            rotation_velocity_consistency_weight = float(
                getattr(
                    self.config,
                    "g1_spatial_consistency_rotation_velocity_loss_weight",
                    0.0,
                )
            )
            raw_async_consistency_loss = (
                position_consistency_weight * async_consistency_terms["position_normalized_huber"]
                + rotation_consistency_weight * async_consistency_terms["rotation_normalized_huber"]
                + wrist_consistency_weight
                * async_consistency_terms.get("wrist_normalized_huber", torch.zeros_like(loss))
                + hand_consistency_weight
                * async_consistency_terms.get("hand_joint_normalized_huber", torch.zeros_like(loss))
                + position_velocity_consistency_weight
                * async_consistency_terms.get(
                    "position_velocity_normalized_huber", torch.zeros_like(loss)
                )
                + position_acceleration_consistency_weight
                * async_consistency_terms.get(
                    "position_acceleration_normalized_huber", torch.zeros_like(loss)
                )
                + rotation_velocity_consistency_weight
                * async_consistency_terms.get(
                    "rotation_velocity_normalized_huber", torch.zeros_like(loss)
                )
            )
            rtc_plan_weighted = {}
            if (
                rtc_enabled
                and not shared_cross_query
                and bool(getattr(self.config, "g1_spatial_rtc_soft_overlap", False))
            ):
                soft_terms, seam_terms = rtc_plan_continuity_terms(
                    action_estimate,
                    prepared_previous,
                    action_input.action_mask,
                    action_input.g1_spatial_action_offset,
                    action_input.g1_spatial_action_scale,
                    self.g1_spatial_action_groups,
                    reference_step_s=float(self.config.g1_spatial_reference_step_s),
                    position_tolerance_m=float(
                        self.config.g1_spatial_consistency_position_tolerance_m
                    ),
                    rotation_tolerance_rad=float(
                        self.config.g1_spatial_consistency_rotation_tolerance_rad
                    ),
                    wrist_tolerance_rad=float(
                        self.config.g1_spatial_consistency_wrist_tolerance_rad
                    ),
                    hand_joint_tolerance_rad=float(
                        self.config.g1_spatial_consistency_hand_joint_tolerance_rad
                    ),
                    position_velocity_tolerance_m_s=float(
                        self.config.g1_spatial_consistency_position_velocity_tolerance_m_s
                    ),
                    position_acceleration_tolerance_m_s2=float(
                        self.config.g1_spatial_consistency_position_acceleration_tolerance_m_s2
                    ),
                    rotation_velocity_tolerance_rad_s=float(
                        self.config.g1_spatial_consistency_rotation_velocity_tolerance_rad_s
                    ),
                )
                rtc_plan_weighted["soft_overlap"] = (
                    position_consistency_weight * soft_terms["position_normalized_huber"]
                    + rotation_consistency_weight * soft_terms["rotation_normalized_huber"]
                    + wrist_consistency_weight * soft_terms["wrist_normalized_huber"]
                    + hand_consistency_weight * soft_terms["hand_joint_normalized_huber"]
                )
                rtc_plan_weighted["switch"] = (
                    position_velocity_consistency_weight
                    * seam_terms["position_velocity_normalized_huber"]
                    + position_acceleration_consistency_weight
                    * seam_terms["position_acceleration_normalized_huber"]
                    + rotation_velocity_consistency_weight
                    * seam_terms["rotation_velocity_normalized_huber"]
                    + wrist_consistency_weight * seam_terms["wrist_normalized_huber"]
                    + hand_consistency_weight * seam_terms["hand_joint_normalized_huber"]
                )
                raw_async_consistency_loss = raw_async_consistency_loss + sum(
                    rtc_plan_weighted.values()
                )
                for zone, terms in (("soft_overlap", soft_terms), ("switch", seam_terms)):
                    for name, term in terms.items():
                        _require_finite_g1_tensor(f"rtc_{zone}_{name}", term)
                        loss_metrics[f"metric/rtc/{zone}/{name}"] = term.detach()
                    loss_metrics[f"loss/rtc/{zone}_raw"] = rtc_plan_weighted[zone].detach()
            trainer_step = int(getattr(self, "_g1_spatial_trainer_global_step", 0))
            consistency_schedule_scale = _g1_spatial_consistency_schedule_scale(
                trainer_step,
                int(getattr(self.config, "g1_spatial_consistency_warmup_steps", 0)),
                int(getattr(self.config, "g1_spatial_consistency_ramp_steps", 0)),
            )
            scheduled_consistency_loss = consistency_schedule_scale * raw_async_consistency_loss
            max_primary_fraction = float(
                getattr(
                    self.config,
                    "g1_spatial_consistency_max_primary_fraction",
                    0.0,
                )
            )
            if max_primary_fraction > 0.0 and not shared_cross_query:
                # Compare detached scalar magnitudes only.  Ground-truth
                # physical objectives remain fully differentiable; the budget
                # merely scales the auxiliary overlap gradient when needed.
                primary_budget = max_primary_fraction * loss.detach().clamp_min(0.0)
                consistency_budget_scale = torch.clamp(
                    primary_budget / (scheduled_consistency_loss.detach().abs() + 1e-8),
                    max=1.0,
                )
            else:
                consistency_budget_scale = torch.ones_like(loss.detach())
            effective_consistency_scale = consistency_schedule_scale * consistency_budget_scale
            async_consistency_loss = effective_consistency_scale * raw_async_consistency_loss
            for zone, term in rtc_plan_weighted.items():
                loss_metrics[f"loss/rtc/{zone}_weighted"] = (
                    effective_consistency_scale * term
                ).detach()
            loss_metrics["metric/rtc/soft_overlap_enabled"] = loss.new_tensor(
                float(
                    rtc_enabled and bool(getattr(self.config, "g1_spatial_rtc_soft_overlap", False))
                )
            )
            for name, term in async_consistency_terms.items():
                _require_finite_g1_tensor(f"async_consistency_{name}", term)
                metric_prefix = (
                    "metric"
                    if name
                    in {
                        "position_rmse_m",
                        "rotation_mean_deg",
                        "wrist_mae_rad",
                        "hand_joint_mae_rad",
                        "position_velocity_rmse_m_s",
                        "position_acceleration_rmse_m_s2",
                        "rotation_velocity_rmse_rad_s",
                        "delta_s_mean",
                        "overlap_steps_mean",
                    }
                    else "loss"
                )
                loss_metrics[f"{metric_prefix}/consistency/{name}"] = term.detach()
            loss_metrics["loss/consistency/position_weighted"] = (
                effective_consistency_scale
                * position_consistency_weight
                * async_consistency_terms["position_normalized_huber"]
            ).detach()
            loss_metrics["loss/consistency/rotation_weighted"] = (
                effective_consistency_scale
                * rotation_consistency_weight
                * async_consistency_terms["rotation_normalized_huber"]
            ).detach()
            loss_metrics["loss/consistency/hand_joint_weighted"] = (
                effective_consistency_scale
                * hand_consistency_weight
                * async_consistency_terms.get("hand_joint_normalized_huber", torch.zeros_like(loss))
            ).detach()
            loss_metrics["loss/consistency/wrist_weighted"] = (
                effective_consistency_scale
                * wrist_consistency_weight
                * async_consistency_terms.get("wrist_normalized_huber", torch.zeros_like(loss))
            ).detach()
            loss_metrics["loss/consistency/position_velocity_weighted"] = (
                effective_consistency_scale
                * position_velocity_consistency_weight
                * async_consistency_terms.get(
                    "position_velocity_normalized_huber", torch.zeros_like(loss)
                )
            ).detach()
            loss_metrics["loss/consistency/position_acceleration_weighted"] = (
                effective_consistency_scale
                * position_acceleration_consistency_weight
                * async_consistency_terms.get(
                    "position_acceleration_normalized_huber", torch.zeros_like(loss)
                )
            ).detach()
            loss_metrics["loss/consistency/rotation_velocity_weighted"] = (
                effective_consistency_scale
                * rotation_velocity_consistency_weight
                * async_consistency_terms.get(
                    "rotation_velocity_normalized_huber", torch.zeros_like(loss)
                )
            ).detach()
            loss_metrics["loss/consistency/raw_weighted"] = raw_async_consistency_loss.detach()
            loss_metrics["metric/consistency/trainer_step"] = torch.as_tensor(
                trainer_step, device=loss.device, dtype=torch.float32
            )
            loss_metrics["metric/consistency/schedule_scale"] = torch.as_tensor(
                consistency_schedule_scale, device=loss.device, dtype=torch.float32
            )
            loss_metrics["metric/consistency/budget_scale"] = consistency_budget_scale.detach()
            loss_metrics["metric/consistency/max_primary_fraction"] = torch.as_tensor(
                max_primary_fraction, device=loss.device, dtype=torch.float32
            )
            loss_metrics["loss/consistency/weighted"] = async_consistency_loss.detach()
            if not shared_cross_query:
                loss = loss + async_consistency_loss
                _require_finite_g1_tensor("total_loss_with_async_consistency", loss)
        if unified_temporal_enabled:
            # Full H60 is editable with previous40 condition tokens. RTC keeps
            # its existing committed-prefix boundary stencils when explicitly used.
            temporal_prefix_mask = (
                rtc_mask
                if rtc_enabled
                else torch.zeros(actions.shape[:2], device=actions.device, dtype=torch.bool)
            )
            temporal_loss, temporal_diagnostics = unified_temporal_loss(
                action_estimate,
                actions,
                temporal_valid_mask,
                temporal_prefix_mask,
                action_input.g1_spatial_action_offset,
                action_input.g1_spatial_action_scale,
                dt=float(self.config.g1_spatial_reference_step_s),
                orders=(1, 2)
                if bool(getattr(self.config, "g1_spatial_unified_temporal_derivatives_only", False))
                else (0, 1, 2),
            )
            temporal_weight = float(self.config.g1_spatial_unified_temporal_loss_weight)
            max_fraction = float(
                getattr(self.config, "g1_spatial_unified_temporal_max_total_fraction", 0.20)
            )
            if not 0 <= max_fraction <= 0.20:
                raise ValueError("Unified temporal loss may not exceed 20% of total loss")
            # Reuse the historical world/time-aligned pair objective. Both
            # auxiliary terms share ONE final-total budget, not two separate caps.
            within_raw = temporal_weight * temporal_loss
            cross_raw = async_consistency_loss if shared_cross_query else torch.zeros_like(loss)
            combined_raw = within_raw + cross_raw
            weighted_temporal, budget_scale = budget_temporal_loss(
                loss, combined_raw, 1.0, max_fraction
            )
            loss_metrics["loss/temporal/within_query_raw_weighted"] = within_raw.detach()
            loss_metrics["loss/temporal/cross_query_raw_weighted"] = cross_raw.detach()
            loss_metrics["loss/temporal/within_query_weighted"] = (
                within_raw * budget_scale
            ).detach()
            loss_metrics["loss/temporal/cross_query_weighted"] = (cross_raw * budget_scale).detach()
            loss_metrics["metric/temporal/cross_query_enabled"] = loss.new_tensor(
                float(shared_cross_query)
            )
            if shared_cross_query:
                for name in list(loss_metrics):
                    if (
                        name.startswith("loss/consistency/")
                        and name.endswith("_weighted")
                        and not name.endswith("/raw_weighted")
                    ):
                        loss_metrics[name] = loss_metrics[name] * budget_scale.detach()
                loss_metrics["loss/consistency/weighted"] = (cross_raw * budget_scale).detach()
                loss_metrics["metric/consistency/budget_scale"] = budget_scale.detach()
            loss_metrics.update(temporal_diagnostics)
            loss_metrics["metric/temporal/derivatives_only"] = loss.new_tensor(
                float(getattr(self.config, "g1_spatial_unified_temporal_derivatives_only", False))
            )
            loss_metrics["metric/trainer_step"] = loss.new_tensor(
                float(getattr(self, "_g1_spatial_trainer_global_step", 0))
            )
            loss_metrics["loss/temporal_consistency"] = temporal_loss.detach()
            loss_metrics["loss/temporal_consistency_raw_weighted"] = (combined_raw).detach()
            loss_metrics["loss/temporal_consistency_weighted"] = weighted_temporal.detach()
            loss_metrics["diagnostic/primary_before_temporal"] = loss.detach()
            loss = loss + weighted_temporal
            loss_metrics["metric/temporal/budget_scale"] = budget_scale.detach()
            loss_metrics["metric/temporal/max_total_fraction"] = loss.new_tensor(max_fraction)
            loss_metrics["metric/temporal/actual_total_fraction"] = (
                weighted_temporal.detach() / loss.detach().clamp_min(1e-12)
            )
            _require_finite_g1_tensor("total_loss_with_unified_temporal", loss)
        loss_metrics["loss/total"] = loss.detach()

        importance_group_ids = None
        importance_quality_scores = None
        if (
            self.g1_spatial_action_groups is not None
            and "g1_spatial_importance_group_id" in action_input
        ):
            if action_estimate is None:
                raise RuntimeError("Adaptive importance feedback requires an endpoint estimate")
            required = (
                "g1_spatial_action_target",
                "g1_spatial_action_offset",
                "g1_spatial_action_scale",
            )
            missing = [name for name in required if name not in action_input]
            if missing:
                raise KeyError(f"Adaptive importance feedback is missing {missing}")
            importance_group_ids = action_input.g1_spatial_importance_group_id.reshape(-1).long()
            importance_quality_scores = _g1_spatial_importance_quality_score(
                action_estimate,
                action_input.g1_spatial_action_target,
                action_input.g1_spatial_action_offset,
                action_input.g1_spatial_action_scale,
                action_mask,
                self.g1_spatial_action_groups,
            )
            if os.environ.get("G1_SPATIAL_IMPORTANCE_GRANULARITY", "progress") == "query":
                importance_quality_scores = query_loss_priority(
                    action_estimate,
                    action_input.g1_spatial_action_target,
                    action_input.g1_spatial_action_offset,
                    action_input.g1_spatial_action_scale,
                    action_mask,
                    t,
                )
            if pair_count > 0:
                if importance_quality_scores.shape[0] != 2 * pair_count:
                    raise ValueError("Importance feedback pair batch has an invalid length")
                if not torch.equal(
                    importance_group_ids[:pair_count],
                    importance_group_ids[pair_count:],
                ):
                    raise ValueError("Adjacent-query importance pair changed its group id")
                importance_quality_scores = 0.5 * (
                    importance_quality_scores[:pair_count] + importance_quality_scores[pair_count:]
                )
                importance_group_ids = importance_group_ids[:pair_count]
            _require_finite_g1_tensor("importance_quality_scores", importance_quality_scores)
            loss_metrics["metric/importance/quality_mean"] = (
                importance_quality_scores.mean().detach()
            )

        return {
            "loss": loss,
            "action_loss": action_loss,
            "action_mask": action_mask,
            "backbone_features": vl_embeds,
            "state_features": state_features,
            "physics_loss": physics_loss,
            "physics_terms": physics_terms,
            "keypoint_position_loss": keypoint_position_loss,
            "keypoint_position_terms": keypoint_position_terms,
            "rotation_geodesic_loss": rotation_geodesic_loss,
            "extra_control_loss": extra_control_loss,
            "extra_control_terms": extra_control_terms,
            "async_consistency_loss": async_consistency_loss,
            "async_consistency_terms": async_consistency_terms,
            "importance_group_ids": importance_group_ids,
            "importance_quality_scores": importance_quality_scores,
            "loss_metrics": loss_metrics,
        }

    def _encode_features(
        self, backbone_output: BatchFeature, action_input: BatchFeature
    ) -> BatchFeature:
        """
        Encode features for the action head.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_history_length, max_state_dim]
                - embodiment_id: [B] (embodiment IDs)

        Returns:
            BatchFeature containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - state_features: [B, 1, input_embedding_dim]
        """
        backbone_output = self.process_backbone_output(backbone_output)

        # Get vision and language embeddings.
        vl_embeds = backbone_output.backbone_features
        embodiment_id = action_input.embodiment_id

        # Handle state history: if we have fewer timesteps than expected, repeat to fill
        state = action_input.state
        current_T = state.shape[1]
        assert current_T == self.config.state_history_length, "current_T != state_history_length"
        state_history = state

        # Embed state.
        if self.g1_spatial_conditioner is not None:
            state_features = self._apply_g1_spatial_conditioning(state_history)
        else:
            state = state.view(state.shape[0], 1, -1)
            state_features = self.state_encoder(state, embodiment_id)

        prepared_previous = self._prepare_g1_previous_chunk_condition(action_input, state_history)
        previous_chunk_features = self._encode_g1_previous_chunk_condition(
            prepared_previous, embodiment_id
        )
        if previous_chunk_features is not None:
            state_features = torch.cat((state_features, previous_chunk_features), dim=1)

        result = {"backbone_features": vl_embeds, "state_features": state_features}
        if prepared_previous is not None and "base" in prepared_previous:
            result["g1_spatial_residual_base"] = prepared_previous["base"]
        return BatchFeature(data=result)

    @torch.no_grad()
    def get_action_with_features(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        residual_base: torch.Tensor | None = None,
        options: dict[str, Any] | None = None,
    ) -> BatchFeature:
        """
        Generate actions using the flow matching diffusion process.

        Args:
            backbone_features: [B, seq_len, backbone_embedding_dim]
            state_features: [B, state_horizon, input_embedding_dim]
            embodiment_id: [B] (embodiment IDs)
            backbone_output: Output from the backbone model
        """
        vl_embeds = backbone_features

        # Set initial actions as the sampled noise.
        batch_size = vl_embeds.shape[0]
        device = vl_embeds.device
        actions = torch.randn(
            size=(batch_size, self.config.action_horizon, self.action_dim),
            dtype=vl_embeds.dtype,
            device=device,
        )
        g1_slices = None
        residual_previous40 = bool(getattr(self.config, "g1_spatial_residual_previous40", False))
        if residual_previous40:
            if residual_base is None:
                raise RuntimeError("Residual Spatial v2 inference lacks its reconstructed base")
            expected_base = (batch_size, int(self.config.action_horizon), self.action_dim)
            if tuple(residual_base.shape) != expected_base:
                raise ValueError(
                    f"Residual base has shape {tuple(residual_base.shape)}; "
                    f"expected {expected_base}"
                )
        if self.g1_spatial_action_groups is not None:
            g1_slices = action_group_slices(self.g1_spatial_action_groups)
            rotation_slice = g1_slices["future_heading_key_rot"]
            rotation_width = rotation_slice.stop - rotation_slice.start
            current_rotations = self._g1_current_heading_key_rotations(action_input.state)
            if current_rotations.shape[-2] != rotation_width // 4:
                raise ValueError(
                    "G1 current/target keypoint count mismatch: "
                    f"state={current_rotations.shape[-2]}, action={rotation_width // 4}"
                )
            current_rotations = current_rotations.unsqueeze(1).expand(
                -1, self.config.action_horizon, -1, -1
            )
            if residual_previous40:
                rotation_flow_base = torch.zeros_like(current_rotations)
                rotation_flow_base[..., 3] = 1.0
            else:
                rotation_flow_base = current_rotations
            base_noise_std = float(
                getattr(self.config, "g1_spatial_rotation_base_noise_std_rad", 0.5)
            )
            shared_rotation_noise = base_noise_std * torch.randn(
                current_rotations.shape[0],
                1,
                current_rotations.shape[-2],
                3,
                device=device,
                dtype=actions.dtype,
            )
            initial_rotations = so3_integrate_quat_xyzw(
                rotation_flow_base,
                shared_rotation_noise,
            )
            actions[..., rotation_slice] = initial_rotations.reshape(
                batch_size, self.config.action_horizon, rotation_width
            )

        dt = 1.0 / self.num_inference_timesteps
        vel_strength = torch.ones_like(actions)
        rtc_enabled = bool(getattr(self.config, "g1_spatial_rtc_enabled", False))
        rtc_prefix, rtc_mask = None, None
        if rtc_enabled:
            if "action" in action_input:
                raise ValueError(
                    "Spatial training-time RTC accepts aligned previous metadata, not raw action/legacy RTC options"
                )
            prepared = self._prepare_g1_previous_chunk_condition(action_input, action_input.state)
            rtc_prefix, rtc_mask = prepare_rtc_prefix(prepared)
            if bool(getattr(self.config, "g1_spatial_rtc_action_prior", False)):
                actions = blend_prior(actions, prepared, source=True)
            actions = clamp_rtc_prefix(actions, rtc_prefix, rtc_mask)
            vel_strength = vel_strength * (~rtc_mask).unsqueeze(-1)

        if not rtc_enabled and "action" in action_input:
            # If action in input when doing get action, it means we want to use RTC.
            # action_horizon is the action horizon of the input action.
            # rtc_overlap_steps is the number of steps to overlap with the previous action chunks.
            # rtc_frozen_steps is the number of steps to freeze the action, which is the latency of the policy inference.
            # rtc_ramp_rate is the rate of the ramp of denoising the actions.
            assert options is not None, "options is not None"
            assert "action_horizon" in options, "action_horizon is not in options"
            assert "rtc_overlap_steps" in options, "rtc_overlap_steps is not in options"
            assert "rtc_frozen_steps" in options, "rtc_frozen_steps is not in options"
            assert "rtc_ramp_rate" in options, "rtc_ramp_rate is not in options"

            action_horizon_before_padding = options["action_horizon"]

            # Use previous action instead of pure noise to do inpainting
            actions[:, : options["rtc_overlap_steps"], :] = action_input["action"][
                :,
                action_horizon_before_padding
                - options["rtc_overlap_steps"] : action_horizon_before_padding,
                :,
            ]
            vel_strength[:, : options["rtc_frozen_steps"], :] = 0.0
            # NOTE: use an exponential ramp strength to set the remaining unfrozen rtc_steps
            intermediate_steps = options["rtc_overlap_steps"] - options["rtc_frozen_steps"]
            # Create exponential ramp from 0 to 1 over intermediate steps
            t = torch.linspace(0.0, 1.0, intermediate_steps + 2, device=device)
            ramp = 1 - torch.exp(-options["rtc_ramp_rate"] * t)
            ramp = ramp / ramp[-1].clamp_min(1e-8)  # normalize to [0,1]
            ramp = ramp[
                1:-1
            ]  # we will only take the middle part of the ramp, ignore the 0.0 and 1.0
            # Apply ramp to the intermediate steps [batch, intermediate_steps, action_dim]
            vel_strength[
                :,
                options["rtc_frozen_steps"] : options["rtc_overlap_steps"],
                :,
            ] = ramp[None, :, None].to(device)

        # Run denoising steps.
        for t in range(self.num_inference_timesteps):
            t_cont = t / float(self.num_inference_timesteps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_timesteps = timesteps_tensor
            if rtc_enabled:
                actions = clamp_rtc_prefix(actions, rtc_prefix, rtc_mask)
                action_timesteps = rtc_token_timesteps(
                    timesteps_tensor, rtc_mask, self.num_timestep_buckets
                )
            action_features = self.action_encoder(actions, action_timesteps, embodiment_id)
            # Add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            sa_embs = torch.cat((state_features, action_features), dim=1)
            dit_timesteps = (
                rtc_token_timesteps(
                    timesteps_tensor,
                    rtc_mask,
                    self.num_timestep_buckets,
                    state_tokens=state_features.shape[1],
                )
                if rtc_enabled
                else timesteps_tensor
            )

            # Run model forward.
            if self.config.use_alternate_vl_dit:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=dit_timesteps,
                    image_mask=backbone_output.image_mask,
                    backbone_attention_mask=backbone_output.backbone_attention_mask,
                )
            else:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=dit_timesteps,
                )
            pred = self.action_decoder(model_output, embodiment_id)

            if self.g1_spatial_action_groups is None:
                pred_velocity = pred[:, -self.action_horizon :]
                actions = actions + dt * pred_velocity * vel_strength
                continue

            pred = {name: value[:, -self.action_horizon :] for name, value in pred.items()}
            pred["future_heading_key_rot"] = pred["future_heading_key_rot"].reshape(
                batch_size, self.action_horizon, -1, 3
            )
            pos_slice = g1_slices["future_heading_xy_world_z_key_pos"]
            actions[..., pos_slice] = actions[..., pos_slice] + (
                dt * pred["future_heading_xy_world_z_key_pos"] * vel_strength[..., pos_slice]
            )
            extra_slice = g1_slices["extra_control_target"]
            actions[..., extra_slice] = actions[..., extra_slice] + (
                dt * pred["extra_control_target"] * vel_strength[..., extra_slice]
            )
            rotation_slice = g1_slices["future_heading_key_rot"]
            rotation_width = rotation_slice.stop - rotation_slice.start
            rotations = actions[..., rotation_slice].reshape(
                batch_size, self.action_horizon, rotation_width // 4, 4
            )
            rotation_strength = (
                vel_strength[..., rotation_slice]
                .reshape(batch_size, self.action_horizon, rotation_width // 4, 4)
                .mean(dim=-1, keepdim=True)
            )
            rotations = so3_integrate_quat_xyzw(
                rotations,
                dt * pred["future_heading_key_rot"] * rotation_strength,
            )
            actions[..., rotation_slice] = rotations.reshape(
                batch_size, self.action_horizon, rotation_width
            )
            if rtc_enabled:
                # Hard equality after every Euclidean/SO(3) integration step.
                actions = clamp_rtc_prefix(actions, rtc_prefix, rtc_mask)

        actions = finalize_receding_v2_action_output(
            actions,
            None
            if residual_base is None
            else residual_base.to(device=actions.device, dtype=actions.dtype),
            residual_previous40=residual_previous40,
            groups=self.g1_spatial_action_groups,
        )

        # Canonicalize quaternion signs across the returned horizon. The SO(3)
        # group integrator already guarantees unit norm at every step.
        if self.g1_spatial_action_groups is not None and bool(
            getattr(self.config, "g1_spatial_project_quat_actions", True)
        ):
            actions = project_quat_group_in_action(
                actions,
                self.g1_spatial_action_groups,
                quat_group=str(
                    getattr(self.config, "g1_spatial_quat_group", "future_heading_key_rot")
                ),
                quat_width=int(getattr(self.config, "g1_spatial_quat_width", 4)),
            )

        return BatchFeature(
            data={
                "action_pred": actions,
                "backbone_features": vl_embeds,
                "state_features": state_features,
            }
        )

    @torch.no_grad()
    def get_action(
        self,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
        options: dict[str, Any] | None = None,
    ) -> BatchFeature:
        """
        Generate actions using the flow matching diffusion process.

        Args:
            backbone_output: Output from the backbone model containing:
                - backbone_features: [B, seq_len, backbone_embedding_dim]
                - backbone_attention_mask: [B, seq_len]
            action_input: Input containing:
                - state: [B, state_dim]
                - embodiment_id: [B] (embodiment IDs)

        Returns:
            BatchFeature containing:
                - action_pred: [B, action_horizon, action_dim] predicted actions
        """
        features = self._encode_features(backbone_output, action_input)
        return self.get_action_with_features(
            backbone_features=features.backbone_features,
            state_features=features.state_features,
            embodiment_id=action_input.embodiment_id,
            backbone_output=backbone_output,
            action_input=action_input,
            residual_base=features.get("g1_spatial_residual_base"),
            options=options,
        )

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype

    def prepare_input(self, batch: dict) -> BatchFeature:
        """Prepare input batch for the action head."""
        return BatchFeature(data=batch)


def get_backbone_cls(config: Gr00tN1d7Config):
    if "nvidia/Cosmos-Reason2" in config.model_name or "Qwen/Qwen3-VL" in config.model_name:
        # We import here as Qwen3Backbone depends on newer transformers versions than the rest of the code.
        from gr00t.model.modules.qwen3_backbone import Qwen3Backbone

        return Qwen3Backbone
    else:
        raise ValueError(f"Unsupported model name: {config.model_name}")


class Gr00tN1d7(PreTrainedModel):
    """Gr00tN1d7: VLA model with Cosmos-Reason2-2B (Qwen3-VL) backbone."""

    config_class = Gr00tN1d7Config
    supports_gradient_checkpointing = True
    # Transformers 5.x expects custom PreTrainedModel subclasses to expose a
    # tied-weights mapping during from_pretrained finalization. GR00T does not
    # tie additional parameters, so an empty mapping is the correct contract.
    all_tied_weights_keys = {}

    def __init__(
        self,
        config: Gr00tN1d7Config,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
    ):
        """
        Initialize Gr00tN1d7 model.

        Args:
            config: Model configuration
            transformers_loading_kwargs: Dict with transformers loading parameters:
                - transformers_trust_remote_code: Whether to trust remote code when loading from HF Hub
                - transformers_local_files_only: Whether to only use local files
                - model_revision: Specific model revision to use
                - transformers_cache_dir: Directory to cache downloaded models
                - transformers_access_token: HuggingFace access token for gated models

        Note: During training, transformers parameters are passed from training config.
              During inference (e.g., from_pretrained), defaults are used.
        """
        super().__init__(config)
        self.config = config

        backbone_cls = get_backbone_cls(config)
        self.backbone = backbone_cls(
            model_name=config.model_name,
            tune_llm=config.tune_llm,
            tune_visual=config.tune_visual,
            select_layer=config.select_layer,
            reproject_vision=config.reproject_vision,
            use_flash_attention=config.use_flash_attention,
            load_bf16=config.load_bf16,
            tune_top_llm_layers=config.tune_top_llm_layers,
            trainable_params_fp32=config.backbone_trainable_params_fp32,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

        # Initialize action head
        if getattr(config, "use_g1_reference_spatial_head", False):
            from gr00t.model.modules.g1_reference_spatial import ReferenceSpatialActionHead

            self.action_head = ReferenceSpatialActionHead(config)
        elif getattr(config, "use_g1_camera_spatial_head", False):
            from gr00t.model.modules.g1_camera_spatial import CameraSpatialActionHead

            self.action_head = CameraSpatialActionHead(config)
        else:
            self.action_head = Gr00tN1d7ActionHead(config)
        from .processing_gr00t_n1d7 import Gr00tN1d7DataCollator

        self.collator = Gr00tN1d7DataCollator(
            model_name=config.model_name,
            model_type=config.backbone_model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )

    def prepare_input(self, inputs: dict) -> Tuple[BatchFeature, BatchFeature]:
        """Prepare inputs for backbone and action head."""

        # NOTE -- currently the eval code doesn't use collator, so we need to add it here
        # this should ideally be fixed upstream
        if "vlm_content" in inputs:
            # Fix for n_envs > 1: Process all environments' VLM content, not just the first
            vlm_content_list = inputs["vlm_content"]
            # Ensure vlm_content_list is always a list for consistent processing
            if not isinstance(vlm_content_list, list):
                vlm_content_list = [vlm_content_list]

            # Process all VLM contents through the collator
            prep = self.collator([{"vlm_content": vlm} for vlm in vlm_content_list])["inputs"]
            inputs.pop("vlm_content")
            inputs.update(prep)

        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        fp32_action_metadata = {
            key: action_inputs[key]
            for key in _G1_SPATIAL_FP32_METADATA_KEYS
            if key in action_inputs and torch.is_floating_point(action_inputs[key])
        }
        if getattr(self.config, "use_g1_reference_spatial_head", False):
            # Geometry/targets are transported before BF16 placement. Preserve
            # physical labels, SO3 inputs and affine metadata for this new ABI.
            fp32_action_metadata.update(
                {
                    key: action_inputs[key]
                    for key in (
                        "state",
                        "action",
                        "camera_previous",
                        "camera_previous_reference",
                        "camera_action_offset",
                        "camera_action_scale",
                        "camera_anchor_position",
                        "camera_anchor_quaternion",
                        "camera_sample_weight",
                    )
                    if key in action_inputs
                }
            )
        if getattr(self.config, "use_g1_camera_spatial_head", False):
            fp32_action_metadata.update(
                {
                    key: value
                    for key, value in action_inputs.items()
                    if (key.startswith("camera_") or key in ("action", "state"))
                    and torch.is_tensor(value)
                    and torch.is_floating_point(value)
                }
            )

        # Move to device and dtype
        def to_device_with_dtype(x):
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            else:
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)
        for key, value in fp32_action_metadata.items():
            action_inputs[key] = value.to(self.device, dtype=torch.float32)

        return backbone_inputs, action_inputs

    def forward(self, inputs: dict) -> BatchFeature:
        """
        Forward pass through the complete model.

        Args:
            inputs: Dictionary containing:
                - Action inputs (state, action, embodiment_id, etc.)

        Returns:
            BatchFeature containing loss and other outputs
        """
        # Geometry precedes BF16 model placement so anchor transport retains
        # FP32 source state/affine/clean labels. This adds no model invocation.
        inputs = self.action_head.prepare_previous_training_anchors(inputs)
        # Prepare inputs for backbone and action head
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        action_outputs = self.action_head(backbone_outputs, action_inputs)

        return action_outputs

    def get_action(self, inputs: dict, options: dict[str, Any] | None = None) -> BatchFeature:
        """
        Generate actions using the complete model.
        """
        # Prepare inputs for backbone and action head
        backbone_inputs, action_inputs = self.prepare_input(inputs)

        # Forward through backbone
        backbone_outputs = self.backbone(backbone_inputs)
        action_outputs = self.action_head.get_action(backbone_outputs, action_inputs, options)

        return action_outputs

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


# Register the model with HuggingFace
AutoConfig.register("Gr00tN1d7", Gr00tN1d7Config)
AutoModel.register(Gr00tN1d7Config, Gr00tN1d7)
