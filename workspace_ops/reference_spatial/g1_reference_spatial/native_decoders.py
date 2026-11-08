"""Only the native neural transformer varies; RTC/loss/integration are shared."""

import math

import torch
from torch import nn


class NativeTransformerAdapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.kind = config.backbone_kind
        h = config.native_head_config
        self.width = int(h["width"])
        if self.kind == "psi0":
            from .native_psi0_decoder import ActionTransformerModel

            self.native = ActionTransformerModel(
                attention_head_dim=h["head_dim"],
                num_attention_heads=h["heads"],
                action_hidden_dim=self.width,
                action_nheads=h["heads"],
                action_num_blocks=h["layers"],
                action_pred_horizon=45,
                action_dim=62,
                view_feature_dim=config.backbone_embedding_dim,
                odim=self.width,
                n_conditions=0,
                g1_spatial=False,
                g1_spatial_receding_v2=False,
                g1_spatial_previous_chunk_conditioning=False,
            )
            self.native.obs_proj._obs_proc = nn.Identity()
            # The shared action encoder/spatial-temporal decoder own these roles.
            # Preserve the pretrained final AdaLN, removing only unused projections.
            self.native.action_proj_in = nn.Identity()
            self.native.action_proj_out.linear = nn.Identity()
        elif self.kind == "pi05":
            from .native_gemma_config import GemmaConfig
            from .native_gemma_decoder import GemmaModel

            expert = dict(h["expert_config"])
            expert.update(use_adarms=True, adarms_cond_dim=self.width)
            self.expert = GemmaModel(GemmaConfig(**expert))
            self.expert.embed_tokens = None
            self.time_mlp_in = nn.Linear(self.width, self.width)
            self.time_mlp_out = nn.Linear(self.width, self.width)
        else:
            raise ValueError("Native transformer must be psi0 or pi05")

    def time_embedding(self, sigma):
        fraction = torch.linspace(
            0.0, 1.0, self.width // 2, device=sigma.device, dtype=torch.float64
        )
        periods = 0.004 * (4.0 / 0.004) ** fraction
        angle = 2 * math.pi * sigma[..., None].double() / periods
        emb = torch.cat((torch.sin(angle), torch.cos(angle)), -1).to(sigma.dtype)
        return torch.nn.functional.silu(
            self.time_mlp_out(torch.nn.functional.silu(self.time_mlp_in(emb)))
        )

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        timestep,
        encoder_attention_mask=None,
        native_prefix_key_values=None,
        native_state_valid=None,
        return_all_hidden_states=False,
        **kwargs,
    ):
        if hidden_states.shape[1] != 55:
            raise ValueError("Require10state+45action tokens, no previous condition tokens")
        b = hidden_states.shape[0]
        state, actions = hidden_states[:, :10], hidden_states[:, 10:]
        valid = native_state_valid
        if valid is None:
            valid = torch.ones((b, 10), device=state.device, dtype=torch.bool)
        valid = valid.bool()
        if timestep.shape != (b, 55):
            raise ValueError("RTC requires tokenwise clean/prefix times")
        sigma = 1 - timestep.float() / float(self.config.num_timestep_buckets)
        prefix = (
            encoder_attention_mask.bool()
            if encoder_attention_mask is not None
            else torch.ones(encoder_hidden_states.shape[:2], device=state.device, dtype=torch.bool)
        )
        if self.kind == "psi0":
            temb = self.native.time_ins_embed(sigma[:, 10:] * 1000)
            obs, obs_mask = self.native.obs_proj(
                views=encoder_hidden_states[:, None], obs=state, traj2ds=None, vlm_attn_mask=prefix
            )
            obs_mask = obs_mask.clone()
            obs_mask[:, -10:] &= valid
            x = actions
            for block in self.native.transformer_blocks:
                x, obs = block(
                    action_hidden_states=x,
                    obs_hidden_states=obs,
                    temb=temb,
                    obs_token_mask=obs_mask,
                )
            x = self.native.action_proj_out(x=x, t=temb)
            output = torch.cat((state, x), 1)
        else:
            if native_prefix_key_values is None:
                raise ValueError("Pi0.5 requires original frozen PaliGemma layer KV")
            pad = torch.cat((valid, torch.ones((b, 45), device=state.device, dtype=torch.bool)), 1)
            groups = torch.cat(
                (torch.zeros(10, device=state.device), torch.ones(45, device=state.device))
            )
            suffix = (groups[None, :] <= groups[:, None])[None] & pad[:, None, :] & pad[:, :, None]
            allowed = torch.cat(
                (prefix[:, None, :].expand(-1, 55, -1) & pad[:, :, None], suffix), -1
            )
            attn = torch.where(allowed[:, None], 0.0, torch.finfo(hidden_states.dtype).min).to(
                hidden_states.dtype
            )
            positions = prefix.long().sum(-1)[:, None] + pad.long().cumsum(-1) - 1
            output = self.expert(
                inputs_embeds=hidden_states,
                attention_mask=attn,
                position_ids=positions,
                past_key_values=native_prefix_key_values,
                use_cache=False,
                adarms_cond=self.time_embedding(sigma),
                return_dict=True,
            ).last_hidden_state
        return (output, []) if return_all_hidden_states else output
