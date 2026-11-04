"""Workhorse-inspired camera-frame flow head with no previous-action tokens.

Keep the GR00T VLM/DiT, but use measured history as cross-attention context,
continuous rotation6d targets, a plain flow objective, and inference-only RTC.
Inference uses the cited RTC algorithm's VJP guidance and exponential overlap
mask; G1 camera, six-link ABI and observation cadence remain our adaptations.
"""

import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature

from gr00t.data.state_action.g1_workhorse import CONTRACT
from gr00t.model.modules.g1_workhorse_rtc import integrate_flow_inpaint


def validate_workhorse_config(config):
    required = {
        "max_state_dim": 78,
        "state_history_length": CONTRACT.state_frames,
        "max_action_dim": 74,
        "action_horizon": CONTRACT.horizon,
        "num_inference_timesteps": 10,
        "g1_workhorse_camera_reference": "left_optical",
    }
    for key, expected in required.items():
        if getattr(config, key, None) != expected:
            raise ValueError(f"Workhorse camera contract requires {key}={expected}")
    for key in (
        "use_g1_spatial_ref_head",
        "use_g1_spatial_receding_v2_head",
        "g1_spatial_previous_chunk_conditioning",
        "g1_spatial_self_forcing_anchor",
        "g1_spatial_rtc_enabled",
        "g1_spatial_absolute_previous40",
        "g1_spatial_residual_previous40",
        "g1_spatial_unified_temporal_consistency",
    ):
        if getattr(config, key, False):
            raise ValueError(f"Workhorse mode cannot inherit legacy {key}")


def flow_loss(velocity, target, mask):
    if mask.ndim == 2:
        mask = mask[..., None].expand_as(target)
    if mask.shape != target.shape or not torch.isfinite(target).all():
        raise ValueError("Invalid clean Workhorse flow supervision")
    weights = mask.to(torch.float32)
    count = weights.sum(dim=(1, 2))
    if bool((count <= 0).any()):
        raise ValueError("A training sample has no valid future supervision")
    per_sample = ((velocity.float() - target.float()).square() * weights).sum((1, 2)) / count
    return per_sample.mean(), per_sample


def integrate_flow(velocity_fn, noise, *, steps=10, prior=None, weights=None):
    """Reuse native flow-path RTC with aligned FP32 priors and C2 overlap."""
    return integrate_flow_inpaint(
        velocity_fn,
        noise,
        steps=steps,
        prior=prior,
        weights=weights,
    )


def _make_dit(config):
    from gr00t.model.modules.dit import DiT

    class MaskedContextDiT(DiT):
        """Reuse GR00T weights, honoring padding on combined VLM/state context."""

        def forward(
            self, hidden_states, encoder_hidden_states, timestep, encoder_attention_mask=None
        ):
            temb = self.timestep_encoder(timestep)
            for i, block in enumerate(self.transformer_blocks):
                cross = not (i % 2 == 1 and self.config.interleave_self_attention)
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=encoder_hidden_states if cross else None,
                    encoder_attention_mask=encoder_attention_mask if cross else None,
                    temb=temb,
                )
            shift, scale = self.proj_out_1(torch.nn.functional.silu(temb)).chunk(2, -1)
            hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
            return self.proj_out_2(hidden_states)

    return MaskedContextDiT(
        **config.diffusion_model_cfg, cross_attention_dim=config.backbone_embedding_dim
    )


class G1WorkhorseActionHead(nn.Module):
    supports_gradient_checkpointing = True

    def __init__(self, config):
        super().__init__()
        validate_workhorse_config(config)
        self.config = config
        self.action_dim, self.action_horizon = CONTRACT.action_dim, CONTRACT.horizon
        from gr00t.model.modules.embodiment_conditioned_mlp import (
            CategorySpecificMLP,
            MultiEmbodimentActionEncoder,
        )

        self.model = _make_dit(config)
        self.state_encoder = nn.Sequential(
            nn.Linear(78, config.hidden_size),
            nn.SiLU(),
            nn.Linear(config.hidden_size, config.backbone_embedding_dim),
        )
        self.state_time_embedding = nn.Parameter(
            torch.empty(1, CONTRACT.state_frames, config.backbone_embedding_dim)
        )
        nn.init.normal_(self.state_time_embedding, std=0.02)
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=74,
            hidden_size=config.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.hidden_size,
            hidden_dim=config.hidden_size,
            output_dim=74,
        )
        self.position_embedding = nn.Embedding(CONTRACT.horizon, config.input_embedding_dim)
        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )
        self.tune_projector = self.tune_diffusion_model = self.tune_vlln = True

    def prepare_previous_training_anchors(self, batch):
        # A previous model reference never chooses this mode's camera anchor.
        return batch

    def prepare_input(self, batch):
        return BatchFeature(data=batch)

    def _context(self, backbone, inputs):
        state = inputs["state"]
        if state.shape[1:] != (CONTRACT.state_frames, 78) or not torch.isfinite(state).all():
            raise ValueError(
                f"Expected finite measured camera state [B,{CONTRACT.state_frames},78]"
            )
        valid = inputs["state_valid"].bool()
        if valid.shape != state.shape[:2] or not bool(valid[:, -1].all()):
            raise ValueError("A real measured current observation is required")
        # Unavailable histories are explicitly masked, not fabricated from GT.
        state = torch.where(valid[..., None], state, torch.zeros_like(state))
        history = self.state_encoder(state) + self.state_time_embedding.to(state)
        vision = self.vlln(backbone["backbone_features"])
        context = torch.cat((vision, history), 1)
        mask = torch.cat((backbone["backbone_attention_mask"].bool(), valid), 1)
        return context, mask, history

    def _velocity(self, actions, t, context, mask, embodiment):
        bucket = torch.as_tensor(t, device=actions.device).expand(len(actions))
        bucket = (bucket * self.config.num_timestep_buckets).long()
        features = self.action_encoder(actions, bucket, embodiment)
        features += self.position_embedding.weight[None].to(features)
        hidden = self.model(features, context, timestep=bucket, encoder_attention_mask=mask)
        return self.action_decoder(hidden, embodiment)

    def forward(self, backbone_output, action_input):
        context, mask, _ = self._context(backbone_output, action_input)
        actions = action_input["action"]
        if actions.shape[1:] != (CONTRACT.horizon, CONTRACT.action_dim):
            raise ValueError(
                f"Workhorse needs clean action [B,{CONTRACT.horizon},{CONTRACT.action_dim}]"
            )
        noise = torch.randn_like(actions)
        t = torch.rand(len(actions), device=actions.device)
        noisy = (1 - t[:, None, None]) * noise + t[:, None, None] * actions
        pred = self._velocity(noisy, t, context, mask, action_input["embodiment_id"])
        loss, per_sample = flow_loss(pred, actions - noise, action_input["action_mask"])
        return BatchFeature(
            data={"loss": loss, "flow_loss": loss.detach(), "per_sample_loss": per_sample.detach()}
        )

    @torch.no_grad()
    def get_action(self, backbone_output, action_input, options=None):
        options = options or {}
        context, mask, history = self._context(backbone_output, action_input)
        noise = options.get("initial_noise")
        if noise is None:
            noise = torch.randn(
                (len(context), CONTRACT.horizon, CONTRACT.action_dim),
                device=context.device,
                dtype=context.dtype,
            )
        if noise.shape != (len(context), CONTRACT.horizon, CONTRACT.action_dim):
            raise ValueError("Initial flow noise shape mismatch")
        result = integrate_flow(
            lambda x, t: self._velocity(x, t, context, mask, action_input["embodiment_id"]),
            noise,
            steps=10,
            prior=action_input.get("workhorse_rtc_prior"),
            weights=action_input.get("workhorse_rtc_weights"),
        )
        return BatchFeature(
            data={"action_pred": result, "backbone_features": context, "state_features": history}
        )

    def set_trainable_parameters(self, tune_projector, tune_diffusion_model, tune_vlln):
        self.tune_projector, self.tune_diffusion_model, self.tune_vlln = (
            tune_projector,
            tune_diffusion_model,
            tune_vlln,
        )
        for module in (
            self.state_encoder,
            self.action_encoder,
            self.action_decoder,
            self.position_embedding,
        ):
            module.requires_grad_(tune_projector)
        self.state_time_embedding.requires_grad_(tune_projector)
        self.model.requires_grad_(tune_diffusion_model)
        self.vlln.requires_grad_(tune_vlln)

    def set_frozen_modules_to_eval_mode(self):
        for module in self.children():
            if not any(p.requires_grad for p in module.parameters()):
                module.eval()

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype
