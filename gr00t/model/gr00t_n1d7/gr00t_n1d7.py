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
from gr00t.model.modules.g1_spatial_ref_head import (
    G1SpatialActionDecoder,
    G1SpatialConditioner,
    G1SpatialTriggerClassifier,
    action_group_slices,
    build_group_loss_weight,
    g1_spatial_extra_control_losses,
    g1_spatial_global_keypoint_losses,
    g1_spatial_physics_losses,
    g1_spatial_rotation_losses,
    parse_action_groups,
    project_quat_group_in_action,
    normalize_quat_xyzw,
    so3_integrate_quat_xyzw,
    so3_relative_log_xyzw,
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
        self.g1_spatial_conditioner = None
        if config.use_g1_spatial_ref_head:
            self.g1_spatial_action_groups = parse_action_groups(
                config.g1_spatial_action_groups,
                self.action_dim,
                order=getattr(config, "g1_spatial_action_group_order", None),
            )
            self.action_decoder = G1SpatialActionDecoder(
                num_categories=config.max_num_embodiments,
                input_dim=self.hidden_size,
                hidden_dim=self.hidden_size,
                action_groups=self.g1_spatial_action_groups,
            )
            self.g1_spatial_trigger_classifier = G1SpatialTriggerClassifier(
                vl_dim=config.backbone_embedding_dim,
                state_dim=int(getattr(config, "g1_spatial_trigger_state_dim", 79)),
                hidden_dim=self.hidden_size,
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
                self.g1_spatial_conditioner = G1SpatialConditioner(
                    condition_dim=int(config.g1_spatial_condition_dim),
                    hidden_dim=self.hidden_size,
                    output_dim=self.input_embedding_dim,
                    max_history_length=int(config.state_history_length),
                    zero_init=bool(config.g1_spatial_zero_init_conditioner),
                )
        else:
            self.g1_spatial_action_groups = None
            self.g1_spatial_trigger_classifier = None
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
            if self.g1_spatial_trigger_classifier is not None:
                self.g1_spatial_trigger_classifier.requires_grad_(False)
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
                if self.g1_spatial_trigger_classifier is not None:
                    self.g1_spatial_trigger_classifier.eval()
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

    def _g1_current_local_key_rotations(self, state_history: torch.Tensor) -> torch.Tensor:
        """Return current-frame G1 local-key xyzw rotations as [B,K,4]."""

        start = int(getattr(self.config, "g1_spatial_state_rotation_start", 47))
        end = int(getattr(self.config, "g1_spatial_state_rotation_end", 71))
        values = state_history[:, -1, start:end]
        if values.shape[-1] <= 0 or values.shape[-1] % 4 != 0:
            raise ValueError(
                f"Invalid G1 current-rotation state slice {start}:{end}; "
                f"received width {values.shape[-1]}"
            )
        return normalize_quat_xyzw(values.reshape(values.shape[0], -1, 4))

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
            do_dropout = (
                torch.rand(state_features.shape[0], device=state_features.device)
                < self.state_dropout_prob
            )
            do_dropout = do_dropout[:, None, None].to(dtype=state_features.dtype)
            state_features = state_features * (1 - do_dropout)

        # Embed noised action trajectory.
        actions = action_input.action
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("actions", actions)
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise
        g1_slices = None
        rotation_source = None
        rotation_target = None
        rotation_velocity = None
        if self.g1_spatial_action_groups is not None:
            g1_slices = action_group_slices(self.g1_spatial_action_groups)
            rotation_slice = g1_slices["future_local_key_rot"]
            rotation_width = int(self.g1_spatial_action_groups["future_local_key_rot"])
            rotation_target = normalize_quat_xyzw(
                actions[..., rotation_slice].reshape(
                    *actions.shape[:-1], rotation_width // 4, 4
                )
            )
            current_rotations = self._g1_current_local_key_rotations(state_history)
            if current_rotations.shape[-2] != rotation_width // 4:
                raise ValueError(
                    "G1 current/target keypoint count mismatch: "
                    f"state={current_rotations.shape[-2]}, action={rotation_width // 4}"
                )
            current_rotations = current_rotations.unsqueeze(1).expand(
                -1, actions.shape[1], -1, -1
            )
            base_noise_std = float(
                getattr(self.config, "g1_spatial_rotation_base_noise_std_rad", 0.5)
            )
            # One latent rotation perturbation per keypoint is shared across
            # the whole chunk. Independent horizon noise injects artificial
            # frame-to-frame jitter and makes relative-rotation supervision
            # fight the absolute endpoint objective.
            shared_rotation_noise = base_noise_std * torch.randn(
                current_rotations.shape[0],
                1,
                current_rotations.shape[-2],
                3,
                device=actions.device,
                dtype=actions.dtype,
            )
            rotation_source = so3_integrate_quat_xyzw(
                current_rotations,
                shared_rotation_noise,
            )
            rotation_velocity = so3_relative_log_xyzw(rotation_source, rotation_target)
            rotation_t = so3_integrate_quat_xyzw(rotation_source, t.unsqueeze(-1) * rotation_velocity)
            noisy_trajectory = noisy_trajectory.clone()
            noisy_trajectory[..., rotation_slice] = rotation_t.reshape(
                *actions.shape[:-1], rotation_width
            )
            # Binary triggers are predicted directly from V/L/state. Keeping
            # their action-token inputs at zero prevents target leakage.
            extra_slice = g1_slices["extra_control_target"]
            noisy_trajectory[..., slice(extra_slice.stop - 2, extra_slice.stop)] = 0.0

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("action_features", action_features)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        # Join vision, language, state and action embedding along sequence dimension.
        sa_embs = torch.cat((state_features, action_features), dim=1)
        vl_attn_mask = backbone_output.backbone_attention_mask

        if self.config.use_alternate_vl_dit:
            image_mask = backbone_output.image_mask
            backbone_attention_mask = backbone_output.backbone_attention_mask
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
            )
        else:
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
            )

        pred = self.action_decoder(model_output, embodiment_id)
        if self.g1_spatial_action_groups is not None:
            pred = {name: value[:, -actions.shape[1] :] for name, value in pred.items()}
            pred["future_local_key_rot"] = pred["future_local_key_rot"].reshape(
                actions.shape[0], actions.shape[1], -1, 3
            )
            pred_actions = torch.zeros_like(actions)
            pred_actions[..., g1_slices["future_local_key_pos"]] = pred["future_local_key_pos"]
            extra_slice = g1_slices["extra_control_target"]
            pred_actions[..., slice(extra_slice.start, extra_slice.start + 6)] = pred[
                "extra_control_target"
            ]
            trigger_logits = self.g1_spatial_trigger_classifier(
                vl_embeds,
                state_history[
                    :, :, : int(getattr(self.config, "g1_spatial_trigger_state_dim", 79))
                ],
                vl_attn_mask,
            )
        else:
            pred_actions = pred[:, -actions.shape[1] :]
            trigger_logits = None
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("dit_output", model_output)
            _require_finite_g1_tensor("pred_actions", pred_actions)

        # Slice out only the action portion of pred and target.
        action_mask = action_input.action_mask
        loss_weight = getattr(self, "g1_spatial_action_loss_weight", None)
        raw_action_loss = F.mse_loss(pred_actions, velocity, reduction="none")
        if self.g1_spatial_action_groups is not None:
            # This diagnostic covers only the Euclidean flow variables. SO(3)
            # tangent flow and trigger classification are logged separately.
            euclidean_mask = action_mask.clone()
            euclidean_mask[..., g1_slices["future_local_key_rot"]] = 0
            extra_slice = g1_slices["extra_control_target"]
            euclidean_mask[..., slice(extra_slice.stop - 2, extra_slice.stop)] = 0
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
        # Old checkpoints do not persist this G1-only option. Default them to
        # the current physical-loss-only contract instead of silently restoring
        # the legacy flow MSE.
        flow_loss_weight = float(getattr(self.config, "g1_spatial_flow_loss_weight", 0.0))
        loss = flow_loss_weight * action_reduced_loss
        if self.g1_spatial_action_groups is not None:
            _require_finite_g1_tensor("action_loss", action_loss)
            _require_finite_g1_tensor("reduced_action_loss", loss)

        loss_metrics = {
            "loss/action": action_reduced_loss.detach(),
            "loss/action_weighted": (flow_loss_weight * action_reduced_loss).detach(),
            "loss/action_mse": ((raw_action_loss * action_mask).sum() / (action_mask.sum() + 1e-6)).detach(),
            "mask/action_count": action_mask.sum().detach(),
            "mask/action_fraction": action_mask.to(dtype=torch.float32).mean().detach(),
        }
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
                loss_metrics[f"loss/action_mse/{safe_name}"] = (
                    (group_raw_loss * group_mask).sum() / (group_mask.sum() + 1e-6)
                ).detach()
                loss_metrics[f"loss/action_weighted/{safe_name}"] = (
                    group_weighted_loss.sum() / (group_weight_mask.sum() + 1e-6)
                ).detach()
                loss_metrics[f"mask/action_count/{safe_name}"] = group_mask.sum().detach()

        physics_loss = None
        physics_terms = {}
        action_estimate = None
        if self.g1_spatial_action_groups is not None:
            action_estimate = noise + pred_actions
            rotation_slice = g1_slices["future_local_key_rot"]
            # The decoder predicts the vector field at rotation_t. Estimate
            # the endpoint by integrating only the remaining interval.
            rotation_endpoint = so3_integrate_quat_xyzw(
                rotation_t,
                (1.0 - t).unsqueeze(-1) * pred["future_local_key_rot"],
            )
            action_estimate[..., rotation_slice] = rotation_endpoint.reshape(
                *actions.shape[:-1], rotation_slice.stop - rotation_slice.start
            ).to(dtype=action_estimate.dtype)
            extra_slice = g1_slices["extra_control_target"]
            trigger_slice = slice(extra_slice.stop - 2, extra_slice.stop)
            trigger_probability = torch.sigmoid(trigger_logits).to(
                dtype=action_estimate.dtype
            ).unsqueeze(1)
            action_offset = action_input.g1_spatial_action_offset.to(
                device=action_estimate.device, dtype=action_estimate.dtype
            ).view(-1, 1, action_estimate.shape[-1])
            action_scale = action_input.g1_spatial_action_scale.to(
                device=action_estimate.device, dtype=action_estimate.dtype
            ).view(-1, 1, action_estimate.shape[-1])
            action_estimate[..., trigger_slice] = (
                trigger_probability - action_offset[..., trigger_slice]
            ) / action_scale[..., trigger_slice].clamp_min(1e-6)
        if (
            self.g1_spatial_action_groups is not None
            and float(getattr(self.config, "g1_spatial_physics_loss_weight", 0.0)) > 0.0
        ):
            # In flow matching, pred_actions is velocity. The corresponding
            # action estimate is noise + velocity because the target velocity is
            # action - noise. Physics losses are applied to this estimated action
            # body, not to the velocity vector itself.
            physics_terms = g1_spatial_physics_losses(
                action_estimate,
                self.g1_spatial_action_groups,
                action_mask,
                quat_group=str(getattr(self.config, "g1_spatial_quat_group", "future_local_key_rot")),
                quat_width=int(getattr(self.config, "g1_spatial_quat_width", 4)),
            )
            physics_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)
            physics_loss = physics_loss + float(
                getattr(self.config, "g1_spatial_quat_unit_loss_weight", 1.0)
            ) * physics_terms.get("quat_unit", torch.zeros_like(physics_loss))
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
            loss = loss + float(getattr(self.config, "g1_spatial_physics_loss_weight", 0.05)) * physics_loss
            _require_finite_g1_tensor("total_loss", loss)

        global_keypoint_loss = None
        global_keypoint_terms = {}
        rotation_geodesic_loss = None
        extra_control_loss = None
        extra_control_terms = {}
        global_keypoint_weight = float(
            getattr(self.config, "g1_spatial_global_keypoint_loss_weight", 0.0)
        )
        if (
            self.g1_spatial_action_groups is not None
            and global_keypoint_weight > 0.0
            and "g1_spatial_action_target" in action_input
            and "g1_spatial_action_offset" in action_input
            and "g1_spatial_action_scale" in action_input
        ):
            if action_estimate is None:
                action_estimate = noise + pred_actions
            global_keypoint_terms = g1_spatial_global_keypoint_losses(
                action_estimate,
                action_input.g1_spatial_action_target,
                action_input.g1_spatial_action_offset,
                action_input.g1_spatial_action_scale,
                self.g1_spatial_action_groups,
                action_mask,
            )
            pair_weight = float(
                getattr(self.config, "g1_spatial_global_keypoint_pair_loss_weight", 0.25)
            )
            global_keypoint_loss = torch.zeros_like(loss)
            if "global_keypoint_mse" in global_keypoint_terms:
                global_keypoint_loss = global_keypoint_loss + global_keypoint_terms["global_keypoint_mse"]
            if "global_keypoint_pair_mse" in global_keypoint_terms:
                global_keypoint_loss = global_keypoint_loss + pair_weight * global_keypoint_terms[
                    "global_keypoint_pair_mse"
                ]
            for name, term in global_keypoint_terms.items():
                _require_finite_g1_tensor(name, term)
                loss_metrics[f"loss/global/{name}"] = term.detach()
            loss_metrics["loss/global/keypoint_weighted"] = (
                global_keypoint_weight * global_keypoint_loss
            ).detach()
            loss = loss + global_keypoint_weight * global_keypoint_loss
            _require_finite_g1_tensor("total_loss_with_global_keypoints", loss)
        rotation_geodesic_weight = float(
            getattr(self.config, "g1_spatial_rotation_geodesic_loss_weight", 0.0)
        )
        rotation_flow_weight = float(
            getattr(self.config, "g1_spatial_rotation_flow_loss_weight", 1.0)
        )
        if (
            self.g1_spatial_action_groups is not None
            and (rotation_geodesic_weight > 0.0 or rotation_flow_weight > 0.0)
            and "g1_spatial_action_target" in action_input
            and "g1_spatial_action_offset" in action_input
            and "g1_spatial_action_scale" in action_input
        ):
            if action_estimate is None:
                action_estimate = noise + pred_actions
            rotation_terms = g1_spatial_rotation_losses(
                action_estimate,
                action_input.g1_spatial_action_target,
                action_input.g1_spatial_action_offset,
                action_input.g1_spatial_action_scale,
                self.g1_spatial_action_groups,
                action_mask,
                quat_group=str(getattr(self.config, "g1_spatial_quat_group", "future_local_key_rot")),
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
            rotation_slice = g1_slices["future_local_key_rot"]
            rotation_mask = action_mask[..., rotation_slice].reshape(
                *action_mask.shape[:-1], -1, 4
            ).to(dtype=torch.float32).mean(dim=-1)
            rotation_flow_error = (
                pred["future_local_key_rot"].float() - rotation_velocity.float()
            ).square().sum(dim=-1)
            rotation_flow_loss = (
                rotation_flow_error * rotation_mask
            ).sum() / (rotation_mask.sum() * 3.0 + 1e-6)
            rotation_loss = (
                rotation_flow_weight * rotation_flow_loss
                + rotation_geodesic_weight * rotation_aux_loss
            )
            for name, term in rotation_terms.items():
                _require_finite_g1_tensor(f"rotation_{name}", term)
                loss_metrics[f"loss/rotation/{name}"] = term.detach()
            loss_metrics["loss/rotation/so3_flow_mse"] = rotation_flow_loss.detach()
            loss_metrics["loss/rotation/so3_flow_weighted"] = (
                rotation_flow_weight * rotation_flow_loss
            ).detach()
            loss_metrics["loss/rotation/geodesic_weighted"] = (
                rotation_geodesic_weight * rotation_aux_loss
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
                action_estimate = noise + pred_actions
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
                gripper_trigger_weight = float(
                    getattr(self.config, "g1_spatial_gripper_trigger_loss_weight", 1.0)
                )
                extra_control_loss = torch.zeros((), device=loss.device, dtype=loss.dtype)
                if "wrist_mse_rad2" in extra_control_terms:
                    extra_control_loss = extra_control_loss + wrist_control_weight * extra_control_terms[
                        "wrist_mse_rad2"
                    ]
                extra_slice = g1_slices["extra_control_target"]
                trigger_slice = slice(extra_slice.stop - 2, extra_slice.stop)
                # The dataset repeats the request-frame gripper command over
                # the action horizon for ABI compatibility. It is one command
                # held until the next VLA request, so supervise only row zero.
                trigger_target = action_input.g1_spatial_action_target.to(
                    device=trigger_logits.device, dtype=torch.float32
                )[:, 0, trigger_slice]
                trigger_mask = action_mask[:, 0, trigger_slice].to(dtype=torch.float32)
                trigger_bce_raw = F.binary_cross_entropy_with_logits(
                    trigger_logits.float(), trigger_target, reduction="none"
                )
                trigger_bce = (trigger_bce_raw * trigger_mask).sum() / (
                    trigger_mask.sum() + 1e-6
                )
                extra_control_loss = extra_control_loss + gripper_trigger_weight * trigger_bce
                for name, term in extra_control_terms.items():
                    _require_finite_g1_tensor(f"extra_control_{name}", term)
                    loss_metrics[f"loss/control/{name}"] = term.detach()
                loss_metrics["loss/control/wrist_weighted"] = (
                    wrist_control_weight
                    * extra_control_terms.get("wrist_mse_rad2", torch.zeros_like(extra_control_loss))
                ).detach()
                loss_metrics["loss/control/gripper_trigger_weighted"] = (
                    gripper_trigger_weight * trigger_bce
                ).detach()
                loss_metrics["loss/control/gripper_trigger_bce"] = trigger_bce.detach()
                trigger_correct = (
                    (torch.sigmoid(trigger_logits.float()) >= 0.5)
                    == (trigger_target >= 0.5)
                ).to(dtype=torch.float32)
                loss_metrics["metric/control/gripper_trigger_accuracy"] = (
                    (trigger_correct * trigger_mask).sum() / (trigger_mask.sum() + 1e-6)
                ).detach()
                loss_metrics["loss/control/weighted"] = (
                    extra_control_weight * extra_control_loss
                ).detach()
                loss = loss + extra_control_weight * extra_control_loss
                _require_finite_g1_tensor("total_loss_with_extra_control", loss)
        loss_metrics["loss/total"] = loss.detach()

        return {
            "loss": loss,
            "action_loss": action_loss,
            "action_mask": action_mask,
            "backbone_features": vl_embeds,
            "state_features": state_features,
            "physics_loss": physics_loss,
            "physics_terms": physics_terms,
            "global_keypoint_loss": global_keypoint_loss,
            "global_keypoint_terms": global_keypoint_terms,
            "rotation_geodesic_loss": rotation_geodesic_loss,
            "extra_control_loss": extra_control_loss,
            "extra_control_terms": extra_control_terms,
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

        return BatchFeature(data={"backbone_features": vl_embeds, "state_features": state_features})

    @torch.no_grad()
    def get_action_with_features(
        self,
        backbone_features: torch.Tensor,
        state_features: torch.Tensor,
        embodiment_id: torch.Tensor,
        backbone_output: BatchFeature,
        action_input: BatchFeature,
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
        if self.g1_spatial_action_groups is not None:
            g1_slices = action_group_slices(self.g1_spatial_action_groups)
            rotation_slice = g1_slices["future_local_key_rot"]
            rotation_width = rotation_slice.stop - rotation_slice.start
            current_rotations = self._g1_current_local_key_rotations(action_input.state)
            if current_rotations.shape[-2] != rotation_width // 4:
                raise ValueError(
                    "G1 current/target keypoint count mismatch: "
                    f"state={current_rotations.shape[-2]}, action={rotation_width // 4}"
                )
            current_rotations = current_rotations.unsqueeze(1).expand(
                -1, self.config.action_horizon, -1, -1
            )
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
                current_rotations,
                shared_rotation_noise,
            )
            actions[..., rotation_slice] = initial_rotations.reshape(
                batch_size, self.config.action_horizon, rotation_width
            )
            extra_slice = g1_slices["extra_control_target"]
            actions[..., slice(extra_slice.stop - 2, extra_slice.stop)] = 0.0
            trigger_logits = self.g1_spatial_trigger_classifier(
                vl_embeds,
                action_input.state[
                    :, :, : int(getattr(self.config, "g1_spatial_trigger_state_dim", 79))
                ],
                backbone_output.backbone_attention_mask,
            )
        else:
            trigger_logits = None

        dt = 1.0 / self.num_inference_timesteps
        vel_strength = torch.ones_like(actions)

        if "action" in action_input:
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
            action_features = self.action_encoder(actions, timesteps_tensor, embodiment_id)
            # Add position embedding.
            if self.config.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            sa_embs = torch.cat((state_features, action_features), dim=1)

            # Run model forward.
            if self.config.use_alternate_vl_dit:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=timesteps_tensor,
                    image_mask=backbone_output.image_mask,
                    backbone_attention_mask=backbone_output.backbone_attention_mask,
                )
            else:
                model_output = self.model(
                    hidden_states=sa_embs,
                    encoder_hidden_states=vl_embeds,
                    timestep=timesteps_tensor,
                )
            pred = self.action_decoder(model_output, embodiment_id)

            if self.g1_spatial_action_groups is None:
                pred_velocity = pred[:, -self.action_horizon :]
                actions = actions + dt * pred_velocity * vel_strength
                continue

            pred = {name: value[:, -self.action_horizon :] for name, value in pred.items()}
            pred["future_local_key_rot"] = pred["future_local_key_rot"].reshape(
                batch_size, self.action_horizon, -1, 3
            )
            pos_slice = g1_slices["future_local_key_pos"]
            actions[..., pos_slice] = actions[..., pos_slice] + (
                dt * pred["future_local_key_pos"] * vel_strength[..., pos_slice]
            )
            extra_slice = g1_slices["extra_control_target"]
            wrist_slice = slice(extra_slice.start, extra_slice.start + 6)
            actions[..., wrist_slice] = actions[..., wrist_slice] + (
                dt * pred["extra_control_target"] * vel_strength[..., wrist_slice]
            )
            rotation_slice = g1_slices["future_local_key_rot"]
            rotation_width = rotation_slice.stop - rotation_slice.start
            rotations = actions[..., rotation_slice].reshape(
                batch_size, self.action_horizon, rotation_width // 4, 4
            )
            rotation_strength = vel_strength[..., rotation_slice].reshape(
                batch_size, self.action_horizon, rotation_width // 4, 4
            ).mean(dim=-1, keepdim=True)
            rotations = so3_integrate_quat_xyzw(
                rotations,
                dt * pred["future_local_key_rot"] * rotation_strength,
            )
            actions[..., rotation_slice] = rotations.reshape(
                batch_size, self.action_horizon, rotation_width
            )

        if self.g1_spatial_action_groups is not None:
            extra_slice = g1_slices["extra_control_target"]
            # Preserve the existing [B,H,50] policy ABI. This broadcasts one
            # request-level command; it is not a horizon prediction.
            actions[..., slice(extra_slice.stop - 2, extra_slice.stop)] = torch.sigmoid(
                trigger_logits
            ).to(dtype=actions.dtype).unsqueeze(1)

        # Canonicalize quaternion signs across the returned horizon. The SO(3)
        # group integrator already guarantees unit norm at every step.
        if (
            self.g1_spatial_action_groups is not None
            and bool(getattr(self.config, "g1_spatial_project_quat_actions", True))
        ):
            actions = project_quat_group_in_action(
                actions,
                self.g1_spatial_action_groups,
                quat_group=str(
                    getattr(self.config, "g1_spatial_quat_group", "future_local_key_rot")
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

        # Move to device and dtype
        def to_device_with_dtype(x):
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.dtype)
            else:
                return x.to(self.device)

        backbone_inputs = tree.map_structure(to_device_with_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_dtype, action_inputs)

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
