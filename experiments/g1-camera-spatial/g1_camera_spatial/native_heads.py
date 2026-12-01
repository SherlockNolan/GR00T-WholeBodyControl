"""Native Psi0 transformer / Pi0.5 Gemma expert, with common Spatial I/O and loss."""

import math

import torch
from torch import nn

from .geometry import CONTRACT
from .objective import CameraSpatialObjective
from .so3 import normalize_quat_xyzw
from .spatial_projection import (
    V2_ACTION_GROUPS,
    G1SpatialRecedingV2ActionDecoder,
    G1SpatialRecedingV2Conditioner,
)


class NativeSpatialHead(CameraSpatialObjective, nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        h = config.native_head_config
        self.width = int(h["width"])
        hidden = int(h.get("spatial_width", 1536))
        self.state_encoder = G1SpatialRecedingV2Conditioner(
            85, hidden, self.width, max_history_length=CONTRACT.state_frames
        )
        self.previous_segment = nn.Parameter(torch.randn(1, 1, self.width) * 0.02)
        self.beta_dist = torch.distributions.Beta(1.5, 1.0)
        self.state_dropout_prob = 0.0

    def set_frozen_modules_to_eval_mode(self):
        pass  # The enclosing model keeps its frozen native VLM in eval mode.

    def sample_time(self, batch_size, device, dtype):
        return ((1 - self.beta_dist.sample([batch_size])) * 0.999).to(device=device, dtype=dtype)

    def _context(self, backbone, inputs):
        state = inputs["state"]
        valid = inputs["state_valid"].bool()
        if (
            state.shape[1:] != (CONTRACT.state_frames, 85)
            or valid.shape != state.shape[:2]
            or not valid[:, -1].all()
        ):
            raise ValueError("Require matched measured state85 frames and real current state")
        if not torch.isfinite(state).all():
            raise ValueError("Non-finite measured state")
        features = self.state_encoder(torch.where(valid[..., None], state, 0)) * valid[..., None]
        p = inputs["camera_previous"].detach().float()
        m = inputs["camera_previous_valid"].float()
        if (
            p.shape[1:] != (30, 62)
            or m.shape != p.shape[:2]
            or not torch.isfinite(p).all()
            or not torch.isfinite(m).all()
        ):
            raise ValueError("Require finite camera-aligned previous30x62")
        normalized = (p - inputs["camera_action_offset"][:, None]) / inputs["camera_action_scale"][
            :, None
        ]
        normalized[..., 18:42] = normalize_quat_xyzw(
            p[..., 18:42].reshape(len(p), 30, 6, 4)
        ).flatten(-2)
        previous = self.encode_action(normalized.to(state), clean=True)
        previous = (previous + self.previous_segment.to(state)) * m[..., None]
        backbone = dict(backbone)
        backbone["context_valid"] = torch.cat((valid, m > 0.5), 1)
        return backbone, torch.cat((features, previous), 1)


class SpatialProjection(nn.Module):
    def __init__(self, width, hidden, *, adaptive=False):
        super().__init__()
        self.adaptive = adaptive
        if adaptive:
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.decoder = G1SpatialRecedingV2ActionDecoder(
            num_categories=1,
            input_dim=width,
            hidden_dim=hidden,
            action_groups=V2_ACTION_GROUPS,
            action_horizon=45,
        )

    def forward(self, x, t=None, cond=None):
        if self.adaptive:
            if t.ndim == 2:
                t = t[:, None]
            shift, scale = self.adaLN_modulation(t).chunk(2, -1)
            x = x * scale + shift
        return self.decoder(x, torch.zeros(len(x), device=x.device, dtype=torch.long))


class Psi0SpatialHead(NativeSpatialHead):
    def __init__(self, config):
        super().__init__(config)
        from .native_psi0_decoder import ActionTransformerModel

        h = config.native_head_config
        self.native = ActionTransformerModel(
            attention_head_dim=h["head_dim"],
            num_attention_heads=h["heads"],
            action_hidden_dim=self.width,
            action_nheads=h["heads"],
            action_num_blocks=h["layers"],
            action_pred_horizon=45,
            action_dim=62,
            view_feature_dim=config.vlm_config["text_config"]["hidden_size"],
            odim=self.width,
            n_conditions=0,
            g1_spatial=False,
            g1_spatial_receding_v2=False,
            g1_spatial_previous_chunk_conditioning=False,
        )
        # The native decoder now receives the shared encoded state3+previous30 condition
        # tokens. Its six native blocks, VLM projector, time net and action
        # projection remain the original Psi0 modules.
        self.native.obs_proj._obs_proc = nn.Identity()
        self.native.action_proj_out = SpatialProjection(
            self.width, h.get("spatial_width", 1536), adaptive=True
        )

    @property
    def action_encoder(self):
        return self.native.action_proj_in

    def encode_action(self, actions, *, clean=False):
        encoded = self.action_encoder(actions)
        if clean:
            t = torch.zeros(len(actions), device=actions.device, dtype=actions.dtype)
            encoded = encoded + self.native.time_ins_embed(t)[:, None]
        return encoded

    def _velocity(self, backbone, context, actions, time, embodiment):
        return self.native(
            hidden_states=None,
            timestep=(1 - time) * 1000,
            vlm_attn_mask=backbone["backbone_attention_mask"],
            joint_attention_kwargs=dict(
                action_hidden_embeds=actions,
                views=backbone["backbone_features"][:, None],
                obs=context,
                traj2ds=None,
            ),
        ).action


class Pi05SpatialHead(NativeSpatialHead):
    def __init__(self, config):
        super().__init__(config)
        from .native_gemma_config import GemmaConfig
        from .native_gemma_decoder import GemmaModel

        h = dict(config.native_head_config["expert_config"])
        h.update(use_adarms=True, adarms_cond_dim=self.width)
        self.expert = GemmaModel(GemmaConfig(**h))
        self.expert.embed_tokens = None
        self.action_in_proj = nn.Linear(62, self.width)
        self.action_position = nn.Parameter(torch.randn(1, 45, self.width) * 0.02)
        self.time_mlp_in = nn.Linear(self.width, self.width)
        self.time_mlp_out = nn.Linear(self.width, self.width)
        self.spatial_output = SpatialProjection(
            self.width, config.native_head_config.get("spatial_width", 1536)
        )

    @property
    def action_encoder(self):
        return self.action_in_proj

    def time_embedding(self, sigma):
        fraction = torch.linspace(
            0.0, 1.0, self.width // 2, device=sigma.device, dtype=torch.float64
        )
        periods = 0.004 * (4.0 / 0.004) ** fraction
        angle = 2 * math.pi * sigma[:, None].double() / periods[None]
        embedding = torch.cat((torch.sin(angle), torch.cos(angle)), -1).to(sigma.dtype)
        return torch.nn.functional.silu(
            self.time_mlp_out(torch.nn.functional.silu(self.time_mlp_in(embedding)))
        )

    def encode_action(self, actions, *, clean=False):
        encoded = self.action_encoder(actions) + self.action_position[:, : actions.shape[1]]
        if clean:
            t = torch.zeros(len(actions), device=actions.device, dtype=actions.dtype)
            encoded = encoded + self.time_embedding(t)[:, None]
        return encoded

    def _velocity(self, backbone, context, actions, time, embodiment):
        # Native Pi0.5 sigma convention is1-clean_time. Its new Spatial output
        # predicts clean-time velocity, so public integration remains identical.
        adarms = self.time_embedding(1 - time)
        x = torch.cat((context, self.encode_action(actions)), 1)
        b, n = x.shape[:2]
        prefix = backbone["backbone_attention_mask"].bool()
        ctx = backbone["context_valid"]
        pad = torch.cat((ctx, torch.ones(b, 45, device=x.device, dtype=torch.bool)), 1)
        # Same native block-prefix attention: state -> previous -> actions.
        groups = torch.cat(
            (torch.zeros(CONTRACT.state_frames), torch.ones(30), torch.full((45,), 2))
        ).to(x.device)
        suffix = (groups[None, :] <= groups[:, None])[None] & pad[:, None, :] & pad[:, :, None]
        allowed = torch.cat((prefix[:, None, :].expand(-1, n, -1) & pad[:, :, None], suffix), -1)
        attn = torch.where(allowed[:, None], 0.0, torch.finfo(x.dtype).min).to(x.dtype)
        # Match native prefix position counts, skipping padded language tokens.
        positions = prefix.long().sum(-1)[:, None] + pad.long().cumsum(-1) - 1
        result = self.expert(
            inputs_embeds=x,
            attention_mask=attn,
            position_ids=positions,
            past_key_values=backbone["prefix_key_values"],
            use_cache=False,
            adarms_cond=adarms,
            return_dict=True,
        )
        return self.spatial_output(result.last_hidden_state[:, -45:])
