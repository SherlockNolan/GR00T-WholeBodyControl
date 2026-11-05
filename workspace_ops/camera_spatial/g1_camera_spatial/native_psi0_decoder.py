"""Native Psi0 decoder; Spatial position slicing also supports previous30."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention import FeedForward
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import (
    CombinedTimestepLabelEmbeddings,
    CombinedTimestepTextProjEmbeddings,
)
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import FP32LayerNorm
from diffusers.utils import logging
from diffusers.utils.outputs import BaseOutput
from torch import nn

LayerNorm = nn.LayerNorm
logger = logging.get_logger(__name__)


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name  FIXME why this not works any more?


@dataclass
class ActionTransformerModelOutput(BaseOutput):
    action: "torch.Tensor"  # noqa: F821

    def to_tuple(self):
        return (None, self.action)


class _TimeNetwork(nn.Module):
    def __init__(self, time_dim, out_dim, learnable_w=False):
        assert time_dim % 2 == 0, "time_dim must be even!"
        half_dim = int(time_dim // 2)
        super().__init__()

        w = np.log(10000) / (half_dim - 1)
        w = torch.exp(torch.arange(half_dim) * -w).float()
        # self.register_parameter("w", nn.Parameter(w, requires_grad=learnable_w))
        self.w = nn.Parameter(w, requires_grad=learnable_w)

        self.out_net = nn.Sequential(
            nn.Linear(time_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim)
        )

    def forward(self, x):
        # assert len(x.shape) == 1, "assumes 1d input timestep array"
        # RTC: support 2D timesteps (B,Tp)
        x = x[..., None] * self.w
        x = torch.cat((torch.cos(x), torch.sin(x)), dim=-1)
        return self.out_net(x)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps: float, elementwise_affine: bool = True):
        super().__init__()

        self.eps = eps

        if isinstance(dim, int):
            dim = (dim,)

        self.dim = torch.Size(dim)

        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.weight = None

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)

        if self.weight is not None:
            # convert into half-precision if necessary
            if self.weight.dtype in [torch.float16, torch.bfloat16]:
                hidden_states = hidden_states.to(self.weight.dtype)
            hidden_states = hidden_states * self.weight
        else:
            hidden_states = hidden_states.to(input_dtype)

        return hidden_states


class AdaLayerNormContinuous(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        conditioning_embedding_dim: int,
        # NOTE: It is a bit weird that the norm layer can be configured to have scale and shift parameters
        # because the output is immediately scaled and shifted by the projected conditioning embeddings.
        # Note that AdaLayerNorm does not let the norm layer have scale and shift parameters.
        # However, this is how it was implemented in the original code, and it's rather likely you should
        # set `elementwise_affine` to False.
        elementwise_affine=True,
        eps=1e-5,
        bias=True,
        norm_type="layer_norm",
    ):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(conditioning_embedding_dim, embedding_dim * 2, bias=bias)
        if norm_type == "layer_norm":
            self.norm = LayerNorm(embedding_dim, eps, elementwise_affine, bias)
        elif norm_type == "rms_norm":
            self.norm = RMSNorm(embedding_dim, eps, elementwise_affine)
        else:
            raise ValueError(f"unknown norm_type {norm_type}")

    def forward(self, x: torch.Tensor, conditioning_embedding: torch.Tensor) -> torch.Tensor:
        # convert back to the original dtype in case `conditioning_embedding`` is upcasted to float32 (needed for hunyuanDiT)
        if len(conditioning_embedding.shape) == 2:  # (B, D)
            conditioning_embedding = conditioning_embedding.unsqueeze(1)  # (B, 1, D)
        elif len(conditioning_embedding.shape) == 3:  # (B, T, D)
            pass
        else:
            raise ValueError(
                f"Invalid shape of conditioning_embedding: {conditioning_embedding.shape}"
            )
        emb = self.linear(self.silu(conditioning_embedding).to(x.dtype))
        scale, shift = torch.chunk(emb, 2, dim=-1)
        x = self.norm(x) * (1 + scale) + shift
        return x


class AdaLayerNormZero(nn.Module):
    r"""
    Norm layer adaptive layer norm zero (adaLN-Zero).

    Parameters:
        embedding_dim (`int`): The size of each embedding vector.
        num_embeddings (`int`): The size of the embeddings dictionary.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_embeddings: Optional[int] = None,
        norm_type="layer_norm",
        bias=True,
    ):
        super().__init__()
        if num_embeddings is not None:
            self.emb = CombinedTimestepLabelEmbeddings(num_embeddings, embedding_dim)
        else:
            self.emb = None

        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 6 * embedding_dim, bias=bias)
        if norm_type == "layer_norm":
            self.norm = nn.LayerNorm(embedding_dim, elementwise_affine=False, eps=1e-6)
        elif norm_type == "fp32_layer_norm":
            self.norm = FP32LayerNorm(embedding_dim, elementwise_affine=False, bias=False)
        else:
            raise ValueError(
                f"Unsupported `norm_type` ({norm_type}) provided. Supported ones are: 'layer_norm', 'fp32_layer_norm'."
            )

    def forward(
        self,
        x: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        class_labels: Optional[torch.LongTensor] = None,
        hidden_dtype: Optional[torch.dtype] = None,
        emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.emb is not None:
            emb = self.emb(timestep, class_labels, hidden_dtype=hidden_dtype)
            assert False, "Not implemented with emb shape == 3, (B, T, D)"

        if len(emb.shape) == 2:  # (B, D)
            emb = emb.unsqueeze(1)  # (B, 1, D)
        elif len(emb.shape) == 3:  # (B, T, D)
            pass
        else:
            raise ValueError(f"Invalid shape of emb: {emb.shape}")
        emb = self.linear(self.silu(emb))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb.chunk(6, dim=-1)
        x = self.norm(x) * (1 + scale_msa) + shift_msa
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # Compute the positional encodings once in log space
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * -(np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        # self.register_buffer("pe", torch.clone(pe)) # <-- SONGLIN: this will cause problems when accelerate.prepare
        # self.register_parameter("pe", nn.Parameter(pe, requires_grad=False))
        self.pe = nn.Parameter(pe, requires_grad=False)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (seq_len, batch_size, d_model)

        Returns:
            Tensor of shape (seq_len, batch_size, d_model) with positional encodings added
        """
        pe = self.pe[: x.shape[0]]
        pe = pe.repeat((1, x.shape[1], 1))
        return pe.detach().clone()


class FilmConditioning(nn.Module):
    """Layer that adds FiLM conditioning.

    This is intended to be applied after a convolutional layer. It will learn a
    multiplicative and an additive factor to be applied to each channel of the
    convolution's output.

    Conv layer can be rank 2 or 4.

    For further details, see: https://arxiv.org/abs/1709.07871
    """

    def __init__(self, in_dim: int, num_channels: int):
        """Constructs a FiLM conditioning layer.

        Args:
            num_channels: Number of filter channels to expect in the input.
        """
        super(FilmConditioning, self).__init__()
        # Note that we initialize with zeros because empirically we have found
        # this works better than initializing with glorot.
        self._projection_add = nn.Linear(in_dim, num_channels)
        self._projection_mult = nn.Linear(in_dim, num_channels)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, conv_filters, conditioning):
        assert len(conditioning.shape) == 2
        projected_cond_add = self._projection_add(conditioning)
        projected_cond_mult = self._projection_mult(conditioning)

        if len(conv_filters.shape) == 4:
            # [B, D] -> [B, D, 1, 1]
            projected_cond_add = projected_cond_add.unsqueeze(-1).unsqueeze(-1)
            projected_cond_mult = projected_cond_mult.unsqueeze(-1).unsqueeze(-1)
        elif len(conv_filters.shape) == 3:
            # [B, D] -> [B, 1, D]
            projected_cond_add = projected_cond_add.unsqueeze(1)
            projected_cond_mult = projected_cond_mult.unsqueeze(1)
        else:
            assert len(conv_filters.shape) == 2

        # Original FiLM paper argues that 1 + gamma centers the initialization at
        # identity transform.
        result = (1 + projected_cond_mult) * conv_filters + projected_cond_add
        return result


class JointVLAAttnProcessor:  # (nn.Module):
    """Attention processor used typically in processing the SD3-like self-attention projections."""

    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        kv_heads: Optional[int] = None,
        dim_head: int = 64,
        out_dim: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = False,
        out_bias: bool = True,
        context_pre_only=None,
    ):
        super().__init__()

        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "JointAttnProcessor2_0 requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0."
            )

        # self.inner_dim = out_dim if out_dim is not None else dim_head * heads
        # self.inner_kv_dim = self.inner_dim if kv_heads is None else dim_head * kv_heads
        # self.out_dim = out_dim if out_dim is not None else query_dim

        # self.to_q_lang = nn.Linear(query_dim, self.inner_dim, bias=bias)
        # self.to_k_lang = nn.Linear(query_dim, self.inner_kv_dim, bias=bias)
        # self.to_v_lang = nn.Linear(query_dim, self.inner_kv_dim, bias=bias)

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        residual = hidden_states

        batch_size = hidden_states.shape[0]

        # `sample` projections.
        query = attn.to_q(hidden_states)

        assert attn.to_k is not None
        key = attn.to_k(hidden_states)

        assert attn.to_v is not None
        value = attn.to_v(hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # `context` projections.
        if encoder_hidden_states is not None:
            encoder_hidden_states_query_proj = attn.add_q_proj(encoder_hidden_states)
            encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
            encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)

            encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)
            encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)
            encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
                batch_size, -1, attn.heads, head_dim
            ).transpose(1, 2)

            if attn.norm_added_q is not None:
                encoder_hidden_states_query_proj = attn.norm_added_q(
                    encoder_hidden_states_query_proj
                )
            if attn.norm_added_k is not None:
                encoder_hidden_states_key_proj = attn.norm_added_k(encoder_hidden_states_key_proj)

            query = torch.cat([query, encoder_hidden_states_query_proj], dim=2)
            key = torch.cat([key, encoder_hidden_states_key_proj], dim=2)
            value = torch.cat([value, encoder_hidden_states_value_proj], dim=2)
            if attention_mask is not None:
                encoder_mask = attention_mask.to(device=query.device)
                if encoder_mask.dtype != torch.bool:
                    encoder_mask = encoder_mask > 0
                attn_mask = torch.cat(
                    [
                        torch.ones(
                            hidden_states.shape[0],
                            1,
                            1,
                            hidden_states.shape[1],
                            device=query.device,
                            dtype=torch.bool,
                        ),  # (B, 1, 1, S1)
                        encoder_mask[:, None, None, :],  # (B, 1, 1, S2)
                    ],
                    dim=-1,
                )
            else:
                attn_mask = None

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, dropout_p=0.0, is_causal=False, attn_mask=attn_mask
        )  # type: ignore
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)  # type: ignore
        hidden_states = hidden_states.to(query.dtype)  # type: ignore

        # Split the attention outputs.
        hidden_states, encoder_hidden_states = (
            hidden_states[:, : residual.shape[1]],
            hidden_states[:, residual.shape[1] :],
        )  # type: ignore
        if not attn.context_pre_only:
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states, encoder_hidden_states


class ObservationProjection(nn.Module):  # FIXME naming
    """VLT observation projector

    Args:
        ...
    """

    def __init__(
        self,
        action_pred_horizon: int = 50,  # Tp
        action_dim: int = 7,  # in dim
        output_dim: int = 512,  # out dim
        hidden_dim: int = 1280,
        n_conditions: int = 1,  # num image of contitions
        timestep_in_dim: int = 320,
        timestep_flip_sin_to_cos: bool = True,
        timestep_freq_shift: int = 0,
        token_fusion: str = "concat",
        resnet_store_path: str = "cache/visual_features/resnet18/IN_1M_resnet18.pth",
        odim: int = 32,
        view_feature_dim: int = 1920,
        use_film: bool = False,
        g1_spatial_residual_previous40: bool = False,
        g1_spatial_absolute_previous40: bool = False,
    ):
        super().__init__()

        # TODO 1. compare

        # self.time_net = _TimeNetwork(time_dim=256, out_dim=512)

        # self.time_proj = Timesteps(timestep_in_dim, timestep_flip_sin_to_cos, timestep_freq_shift)
        # self.time_embedding = TimestepEmbedding(timestep_in_dim, output_dim, act_fn="silu")
        self.action_pred_horizon = action_pred_horizon
        self.action_dim = action_dim
        # self.ac_proj = nn.Sequential(
        #     nn.Linear(action_dim, action_dim),
        #     nn.GELU(approximate="tanh"),
        #     nn.Linear(action_dim, output_dim),
        # )

        # _DiTNoiseNet.__init__
        self.enc_pos = _PositionalEncoding(d_model=output_dim)
        self.state_position_offset = None

        # agent.__init__
        n_cams = 0  # 1

        imgs_per_cam = 1
        self.camera_indices = []  # [0]
        self._n_cams = n_cams
        self._share_cam_features = False  # model_cfg.share_cam_features
        early_fusion = False
        # odim = 15
        self.token_fusion = token_fusion

        if self._share_cam_features:
            ...
        else:
            if n_conditions > 0:
                from dit_policy.data4robotics.models.resnet import ResNet

                features = ResNet(
                    size=18,
                    weights="IMAGENET1K_V1",
                    restore_path=resnet_store_path,
                    avg_pool=False,
                    conv_repeat=0,
                    norm_cfg={
                        "name": "group_norm",
                        "num_groups": 16,
                    },
                )
            else:
                features = None
            feat_list = [
                copy.deepcopy(features) for _ in range(0, n_conditions)
            ]  # + [copy.deepcopy(features) for _ in range(1, n_cams)] + [copy.deepcopy(features) for _ in range(0, n_conditions)]
            self.visual_features = nn.ModuleList(feat_list)
            self.views_proj = nn.Linear(
                view_feature_dim, output_dim, bias=True
            )  # TODO configure 1920 # boqian_fix

            # TODO abl: more layers # view proj
            # self.fc1 = nn.Linear(self.vision_dim, initial_projection_dim, bias=True)
            # self.fc2 = nn.Linear(initial_projection_dim, self.llm_dim, bias=True)
            # self.fc3 = nn.Linear(self.llm_dim, self.llm_dim, bias=True)
            # self.act_fn1 = nn.GELU()
            # self.act_fn2 = nn.GELU()

            # self.views_proj = nn.Sequential(
            #     nn.Conv2d(16, output_dim, kernel_size=(2, 2), stride=2, bias=True),
            #     nn.ReLU(),
            #     nn.Conv2d(output_dim, output_dim, kernel_size=(2, 2), stride=2, bias=True)
            # )
            # self.traj2d_proj = nn.ModuleList([
            #     nn.Conv2d(16, 512, kernel_size=(2, 2), stride=2, bias=True),
            #     nn.ReLU(),
            #     nn.Conv2d(512, output_dim, kernel_size=(2, 2), stride=2, bias=True),
            #     nn.ReLU(),
            #     nn.Linear(output_dim, output_dim, bias=True),
            #     nn.LayerNorm(output_dim)
            # ])

        self.early_fusion = early_fusion
        self.imgs_per_cam = imgs_per_cam
        imgs_per_cam = 1 if early_fusion else imgs_per_cam
        self._n_conditions = n_conditions

        self.embed_proj = nn.Identity()
        if self.token_fusion != "perceiver" and self._n_conditions > 0:
            assert features is not None
            self._token_dim = features.embed_dim
            if output_dim != self._token_dim:
                self.embed_proj = nn.Linear(self._token_dim, output_dim, bias=False)
        else:
            self._token_dim = 0

        self._n_tokens = imgs_per_cam * n_cams * self._token_dim + n_conditions * self._token_dim
        self.traj_n_token = self._token_dim

        self.feat_norm = nn.LayerNorm(
            output_dim, elementwise_affine=False, eps=1e-6
        )  # feat_norm = None
        self.feat_traj_norm = nn.LayerNorm(
            output_dim, elementwise_affine=False, eps=1e-6
        )  # feat_norm = None
        # self.traj2d_proj = nn.ModuleList([
        #     nn.Linear(output_dim, output_dim) for _ in range(2)
        # ])
        # self.traj2d_proj = nn.Conv2d(
        #     16, output_dim, kernel_size=(2, 2), stride=2, bias=True
        # )

        if self.token_fusion == "cross":
            self.attn = Attention(
                query_dim=self._token_dim,
                cross_attention_dim=1920,
                dim_head=64,
                out_dim=output_dim,
                heads=output_dim // 64,
                bias=True,
                # pre_only=True,
                eps=1e-6,
            )
        elif self.token_fusion == "perceiver":
            num_queries = 256
            self.latents1 = nn.Parameter(torch.randn(1, num_queries, hidden_dim) / hidden_dim**0.5)
            # self.proj_in1 = nn.Linear(1920, hidden_dim)  -> views_proj (see above)
            self.cross_attn1 = Attention(
                query_dim=hidden_dim,
                cross_attention_dim=hidden_dim,
                dim_head=64,
                out_dim=output_dim,
                heads=output_dim // 64,
                bias=True,
                # pre_only=True,
                eps=1e-6,
            )
            self.latents2 = nn.Parameter(torch.randn(1, num_queries, hidden_dim) / hidden_dim**0.5)
            self.proj_in2 = nn.Linear(self._token_dim, hidden_dim)
            self.cross_attn2 = Attention(
                query_dim=hidden_dim,
                cross_attention_dim=hidden_dim,
                dim_head=64,
                out_dim=output_dim,
                heads=output_dim // 64,
                bias=True,
                # pre_only=True,
                eps=1e-6,
            )

        self.film = FilmConditioning(2048, output_dim) if use_film else None

        self._obs_strat = "add_token"
        self._n_tokens += 1

        if g1_spatial_residual_previous40 or g1_spatial_absolute_previous40:
            from psi.models.g1_spatial_v2 import G1SpatialV2Conditioner

            self._obs_proc = G1SpatialV2Conditioner(
                output_dim, condition_dim=odim, max_history=1 if odim == 27 else 5
            )
        else:
            self._obs_proc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(odim, output_dim))
        dropout = 0.1  # @see model_cfg.dropout
        linear_proj = nn.Identity()  # build (optional) token feature projection layer
        norm = nn.Identity()  # feat_norm = None
        self.post_proc = nn.Sequential(linear_proj, norm, nn.Dropout(dropout))

    def forward(
        self,
        # noisy_actions: torch.Tensor,
        # timestep: torch.Tensor,
        # temp
        views,
        obs,
        traj2ds=None,
        # ac_flat = None,
        # mask_flat = None,
        text_embeddings=None,
        vlm_attn_mask=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            noisy_actions (`torch.Tensor`):
                Image features.
            timestep (`torch.Tensor`):
                Timestep in denoising process.
        Returns:
            `Tuple`[`torch.Tensor`, `torch.Tensor`]: The pair (latents, timestep_emb).
        """
        # DiffusionTransformerAgent.forward
        s_t, vlm_attn_mask = self.tokenize_obs(
            views, obs, traj2ds, text_embeddings=text_embeddings, vlm_attn_mask=vlm_attn_mask
        )  # (B, S, d_model)
        # _DiTNoiseNet.forward_enc
        s_t = s_t.transpose(0, 1)  # (S, B, d_model)
        pos = self.enc_pos(s_t)  # (S, B, d_model)
        if self.state_position_offset is not None:
            if traj2ds is not None or self._obs_strat != "add_token":
                raise ValueError("fixed state positions require appended state tokens")
            n_state = obs.shape[1]
            offset = self.state_position_offset
            if offset + n_state > self.enc_pos.pe.shape[0]:
                raise ValueError("state positions exceed positional encoding capacity")
            pos[-n_state:] = self.enc_pos.pe[offset : offset + n_state].detach()
        result = (s_t + pos).transpose(0, 1)
        probability = getattr(self, "spatial_state_dropout_probability", 0.0)
        if self.training and probability:
            if result.shape[0] % 2:
                raise ValueError("State dropout requires paired Spatial training")
            keep = torch.rand(result.shape[0] // 2, device=result.device) >= probability
            keep = torch.cat((keep, keep)).to(result.dtype)
            result = result.clone()
            result[:, -obs.shape[1] :] *= keep[:, None, None]
        return result, vlm_attn_mask  # (B,S,d_model)

    def tokenize_obs(
        self, views, obs, traj2ds=None, flatten=False, text_embeddings=None, vlm_attn_mask=None
    ):
        view_tokens = self.views_proj(views)
        B, V, S, D = view_tokens.shape

        if traj2ds is not None:
            traj_tokens = self.embed(
                {}, {f"cond{i}": traj2ds[:, i] for i in range(traj2ds.shape[1])}
            )

            if self.token_fusion == "concat":
                traj_tokens = self.embed_proj(traj_tokens)  # (B,S,d_model)
                tokens = torch.cat(
                    [view_tokens.view(B, V * S, D), traj_tokens], dim=1
                )  # (B, tok1+tok2, 1536)
            elif self.token_fusion == "cross":
                traj_tokens_list, view_tokens_list = [], []
                for v_idx in range(traj2ds.shape[1]):
                    # traj2d --> cross attend --> view features
                    view_tokens = self.attn(
                        hidden_states=traj_tokens[
                            :, v_idx * self.traj_n_token, (v_idx + 1) * self.traj_n_token
                        ],
                        encoder_hidden_states=views[:, v_idx],
                    )
                    traj_tokens_list.append(traj_tokens)
                    view_tokens_list.append(view_tokens)

                traj_tokens = torch.cat(traj_tokens_list, dim=1)
                traj_tokens = self.embed_proj(traj_tokens)
                view_tokens = torch.cat(view_tokens_list, dim=1)
                tokens = torch.cat([view_tokens, traj_tokens], dim=1)  # (B, tok1+tok2, 1536)
            elif self.token_fusion == "perceiver":
                latents1 = self.latents1.repeat(B, 1, 1)
                # views = self.proj_in1(views)
                # views = views + text_embeddings[:, None]
                tokens1 = self.cross_attn1(
                    hidden_states=latents1,
                    encoder_hidden_states=view_tokens.view(B, V * S, D),
                )
                latents2 = self.latents2.repeat(B, 1, 1)
                traj_tokens = self.proj_in2(traj_tokens)
                # traj2ds = traj2ds + text_embeddings[:, None]
                tokens2 = self.cross_attn2(
                    hidden_states=latents2,
                    encoder_hidden_states=traj_tokens,
                )
                tokens = torch.cat([tokens1, tokens2], dim=1)  # (B, tok1+tok2, 1536)
            else:
                raise ValueError
        else:
            assert self._n_conditions == 0, "inconsistent confg"
            tokens = view_tokens.view(B, V * S, D)

        if (self.film is not None) and (text_embeddings is not None):
            tokens = self.film(tokens, text_embeddings)

        if self._obs_strat == "add_token":
            obs_token = self._obs_proc(obs)  # [:, None]
            tokens = torch.cat((tokens, obs_token), 1)
            if vlm_attn_mask is not None:
                state_mask = torch.ones(
                    (vlm_attn_mask.shape[0], obs_token.shape[1]),
                    device=vlm_attn_mask.device,
                    dtype=vlm_attn_mask.dtype,
                )
                vlm_attn_mask = torch.cat((vlm_attn_mask, state_mask), dim=1)
        elif self._obs_strat == "pad_img_tokens":
            obs = self._obs_proc(obs)
            obs = obs[:, None].repeat((1, tokens.shape[1], 1))
            tokens = torch.cat((obs, tokens), 2)
            vlm_attn_mask = None
        else:
            assert self._obs_strat is None

        tokens = self.post_proc(tokens)
        if flatten:
            return tokens.reshape((tokens.shape[0], -1)), vlm_attn_mask
        return tokens, vlm_attn_mask

    def embed(self, imgs, conditions=None):
        """SONGLIN: DOWNSCALE == 2**5 = 32, total 5 conv2d with stride(2)"""

        def embed_helper(net, im):
            # with torch.autocast(device_type='cuda', dtype=torch.bfloat16): # TODO check if this is needed
            if self.early_fusion and len(im.shape) == 5:
                T = im.shape[1]
                im = torch.cat([im[:, t] for t in range(T)], 1)
                embeds = net(im)
            elif len(im.shape) == 5:
                B, T, C, H, W = im.shape
                embeds = net(im.reshape((B * T, C, H, W)))
                embeds = embeds.reshape((B, -1, net.embed_dim))
            else:
                assert len(im.shape) == 4
                embeds = net(im)
            return embeds

        if self._share_cam_features:
            embeds = [
                embed_helper(self.visual_features, imgs[f"cam{i}"]) for i in self.camera_indices
            ]
            if conditions is not None:
                assert self._n_conditions > 0
                embeds += [
                    embed_helper(self.visual_features, conditions[f"cond{i}"])
                    for i in range(self._n_conditions)
                ]
        else:
            assert conditions is not None
            # img_encoders = self.visual_features[:self._n_cams] # sum([v.sum().item() for k, v in img_encoders.named_parameters()])
            # cond_encoders = self.visual_features[self._n_cams:]
            cond_encoders = self.visual_features
            # [
            #     embed_helper(net, imgs[f"cam{i}"])
            #     for i, net in zip(self.camera_indices, img_encoders)
            # ] +
            embeds = [
                embed_helper(net, conditions[f"cond{0}"]) for i, net in enumerate(cond_encoders)
            ]

        """ if self.training: # FIXME better handle this thing
            return torch.cat(embeds, dim=1) """
        assert conditions is not None
        in_dtype = (
            next(iter(imgs.values())).dtype
            if len(imgs) > 0
            else next(iter(conditions.values())).dtype
        )
        embeds = torch.cat(embeds, dim=1).to(dtype=in_dtype)  # (B, S, d_model)
        return embeds


class ActionProjectionIn(nn.Module):
    def __init__(
        self,
        action_pred_horizon,
        action_dim,
        output_dim,
    ):
        super().__init__()
        self.action_pred_horizon = action_pred_horizon
        self.action_dim = action_dim

        self.ac_proj = nn.Sequential(
            nn.Linear(action_dim, action_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(action_dim, output_dim),
        )
        # self.time_net = _TimeNetwork(time_dim=256, out_dim=output_dim)

        # self.register_parameter(
        #     "dec_pos",
        #     nn.Parameter(torch.empty(action_pred_horizon, output_dim), requires_grad=True),
        # ) # (1, Tp, hidden_dim)
        self.dec_pos = nn.Parameter(
            torch.empty(action_pred_horizon, output_dim), requires_grad=True
        )
        nn.init.xavier_uniform_(self.dec_pos.data)

    def forward(
        self,
        noisy_actions: torch.Tensor,
        # timestep
    ) -> torch.Tensor:
        B = noisy_actions.shape[0]
        # action_dim = self._dit_obs_proj.action_dim
        # time_enc = self.time_net(timestep)
        noise_acs = noisy_actions.reshape(
            B, -1, self.action_dim
        )  # DiffusionTransformerAgent.forward
        ac_tokens = self.ac_proj(noise_acs)  # noisy_actions, _DiTNoiseNet.forward
        # ac_tokens = ac_tokens.transpose(0, 1) # (B, L, d_model) _DiTNoiseNet.forward_dec
        action_hidden_states = ac_tokens + self.dec_pos[: ac_tokens.shape[1]].unsqueeze(0)
        return action_hidden_states  # , time_enc


class ActionProjectionOut(nn.Module):  # _FinalLayer
    def __init__(self, hidden_size, action_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, action_dim, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        # self.reset_parameters()

    def forward(self, x, t, cond=None):
        # process the conditioning vector first
        # cond = torch.mean(cond, dim=1)
        # cond = cond + t

        if len(t.shape) == 2:  # (B, D)
            t = t.unsqueeze(1)  # (B, 1, D)
        elif len(t.shape) == 3:  # (B, T, D)
            pass
        else:
            raise ValueError(f"Invalid shape of t: {t.shape}")
        shift, scale = self.adaLN_modulation(t).chunk(2, dim=-1)  # cond -> t
        # x = self.norm_final(x) * (1+scale[None]) + shift[None] # TODO be careful!
        x = x * scale + shift
        x = self.linear(x)
        # return x.transpose(0, 1)
        return x


class VLATransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        context_pre_only: bool = False,
        qk_norm: Optional[str] = None,
        use_dual_attention: bool = False,
        training_phase: str = "joint",  # "joint", "action", "traj2d", "action_mini"
    ):
        super().__init__()

        # self.training_phase = training_phase

        # from models.dit_policy.data4robotics.models.diffusion import  _SelfAttnEncoder #_TransformerEncoder,
        # self.encoder_module = _SelfAttnEncoder(
        #     d_model=dim,
        #     nhead=num_attention_heads,
        #     dim_feedforward=2048,
        #     dropout=0.1,
        #     activation="gelu",
        # )
        # self.encoder_module.reset_parameters()

        # # decoder blocks
        # from models.dit_policy.data4robotics.models.diffusion import _DiTDecoder #_TransformerDecoder,
        # self.decoder_module = _DiTDecoder(
        #     d_model=dim,
        #     nhead=num_attention_heads,
        #     dim_feedforward=2048,
        #     dropout=0.1,
        #     activation="gelu",
        # )
        # self.decoder_module.reset_parameters() # _TransformerDecoder.__init__

        self.context_pre_only = context_pre_only
        context_norm_type = "ada_norm_continous" if context_pre_only else "ada_norm_zero"

        # self.norm1 = AdaLayerNormZero(dim)
        self.norm1_act = AdaLayerNormZero(dim)
        logger.debug(f"AdaLN act parameters: {count_parameters(self.norm1_act):,}")
        if context_norm_type == "ada_norm_continous":
            """ self.norm1_lang = AdaLayerNormContinuous(dim, dim, elementwise_affine=False, eps=1e-6, bias=True, norm_type="layer_norm") """
            self.norm1_obs = AdaLayerNormContinuous(
                dim, dim, elementwise_affine=False, eps=1e-6, bias=True, norm_type="layer_norm"
            )
            logger.debug(f"AdaLN obs parameters: {count_parameters(self.norm1_obs):,}")
        elif context_norm_type == "ada_norm_zero":
            """ self.norm1_lang = AdaLayerNormZero(dim) """
            self.norm1_obs = AdaLayerNormZero(dim)
            logger.debug(f"AdaLN obs parameters: {count_parameters(self.norm1_obs):,}")
        else:
            raise ValueError(
                f"Unknown context_norm_type: {context_norm_type}, currently only support `ada_norm_continous`, `ada_norm_zero`"
            )

        if hasattr(F, "scaled_dot_product_attention"):
            processor = JointVLAAttnProcessor(
                query_dim=dim,
                dim_head=attention_head_dim,
                heads=num_attention_heads,
                out_dim=dim,
                bias=True,
                context_pre_only=context_pre_only,
            )
        else:
            raise ValueError(
                "The current PyTorch version does not support the `scaled_dot_product_attention` function."
            )

        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=context_pre_only,
            bias=True,
            processor=processor,  # type: ignore
            qk_norm=qk_norm,
            eps=1e-6,
        )
        logger.debug(f"Joint Attention parameters: {count_parameters(self.attn):,}")

        self.norm2_act = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff_act = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")
        logger.debug(f"FF act parameters: {count_parameters(self.ff_act):,}")

        if not context_pre_only:
            """ self.norm2_lang = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_lang = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate") """

            self.norm2_obs = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_obs = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate")
            logger.debug(f"FF obs parameters: {count_parameters(self.ff_obs):,}")
        else:
            """ self.norm2_lang = None
            self.ff_lang = None """

            self.norm2_obs = None
            self.ff_obs = None

        # let chunk size default to None
        self._chunk_size = None
        self._chunk_dim = 0

    def forward(
        self,
        # hidden_states: torch.FloatTensor,  #  V
        # lang_hidden_states: torch.FloatTensor,  # L
        action_hidden_states: torch.Tensor,  # A
        obs_hidden_states: torch.Tensor,  # O
        temb: torch.Tensor,
        obs_token_mask: Optional[torch.Tensor] = None,
        # obs_pos_emb: Optional[torch.FloatTensor] = None,
        # time_enc: Optional[torch.FloatTensor] = None,
        joint_attention_kwargs=None,
    ):
        # obs_hidden_states = self.encoder_module(src=obs_hidden_states, pos=obs_pos_emb)
        # action_hidden_states = self.decoder_module(x=action_hidden_states, t=time_enc, cond=obs_hidden_states) # recursive: _TransformerDecoder.forward

        norm_action_hidden_states, gate_msa_act, shift_mlp_act, scale_mlp_act, gate_mlp_act = (
            self.norm1_act(action_hidden_states, emb=temb)
        )

        if self.context_pre_only:
            """ norm_lang_hidden_states = self.norm1_lang(lang_hidden_states, temb) """
            norm_obs_hidden_states = self.norm1_obs(
                obs_hidden_states, temb[:, -1] if len(temb.shape) > 2 else temb
            )

            gate_msa_obs, shift_mlp_obs, scale_mlp_obs, gate_mlp_obs = None, None, None, None
        else:
            """ norm_lang_hidden_states, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = self.norm1_lang(
                lang_hidden_states, emb=temb
            ) """
            norm_obs_hidden_states, gate_msa_obs, shift_mlp_obs, scale_mlp_obs, gate_mlp_obs = (
                self.norm1_obs(obs_hidden_states, emb=temb[:, -1] if len(temb.shape) > 2 else temb)
            )

        act_attn_output, obs_attn_output = (
            self.attn(  ## indirectly calls JointAttnProcessor2_0.__call__
                # hidden_states=None,
                # lang_hidden_states=norm_lang_hidden_states,
                hidden_states=norm_action_hidden_states,
                encoder_hidden_states=norm_obs_hidden_states,
                attention_mask=obs_token_mask,
                # **joint_attention_kwargs,
            )
        )

        # Action feed forward
        act_attn_output = gate_msa_act * act_attn_output
        action_hidden_states = action_hidden_states + act_attn_output

        norm_action_hidden_states = self.norm2_act(action_hidden_states)
        norm_action_hidden_states = norm_action_hidden_states * (1 + scale_mlp_act) + shift_mlp_act
        ff_action_output = self.ff_act(norm_action_hidden_states)

        ff_action_output = gate_mlp_act * ff_action_output
        action_hidden_states = action_hidden_states + ff_action_output

        # attention outputs for the `obs_hidden_states`.
        if self.context_pre_only:
            # encoder_hidden_states = None
            obs_hidden_states = None  # type:ignore
        else:
            assert (
                gate_msa_obs is not None
                and shift_mlp_obs is not None
                and scale_mlp_obs is not None
                and gate_mlp_obs is not None
            )
            """ # lang forward
            lang_attn_output = c_gate_msa.unsqueeze(1) * lang_attn_output
            lang_hidden_states = lang_hidden_states + lang_attn_output
            norm_lang_hidden_states = self.norm2_lang(lang_hidden_states)
            norm_lang_hidden_states = norm_lang_hidden_states * (1 + c_scale_mlp[:, None]) + c_shift_mlp[:, None]
            if self._chunk_size is not None:
                # "feed_forward_chunk_size" can be used to save memory
                context_ff_output = _chunked_feed_forward(
                    self.ff_lang, norm_lang_hidden_states, self._chunk_dim, self._chunk_size
                )
            else:
                context_ff_output = self.ff_lang(norm_lang_hidden_states)
            lang_hidden_states = lang_hidden_states + c_gate_mlp.unsqueeze(1) * context_ff_output """

            # obs feedforward
            assert self.norm2_obs is not None

            obs_attn_output = gate_msa_obs * obs_attn_output
            obs_hidden_states = obs_hidden_states + obs_attn_output

            norm_obs_hidden_states = self.norm2_obs(obs_hidden_states)
            norm_obs_hidden_states = norm_obs_hidden_states * (1 + scale_mlp_obs) + shift_mlp_obs

            assert self.ff_obs is not None
            ff_obs_output = self.ff_obs(norm_obs_hidden_states)
            ff_obs_output = gate_mlp_obs * ff_obs_output
            obs_hidden_states = obs_hidden_states + ff_obs_output

        return action_hidden_states, obs_hidden_states


class ActionTransformerModel(
    ModelMixin,
    ConfigMixin,  # , VLTTransformerActionMixin
    # PeftAdapterMixin, FromOriginalModelMixin, ReprodMixin, SD3Transformer2DLoadersMixin,
):
    """An action transformer model"""

    _supports_gradient_checkpointing = True
    _no_split_modules = ["ActionTransformerBlock"]
    # _skip_layerwise_casting_patterns = ["pos_embed", "norm"]

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: Optional[Union[str, os.PathLike]], **kwargs
    ):
        # model = cls.from_config(config=None, **kwargs)
        model = ActionTransformerModel()
        torch_dtype = kwargs.pop("torch_dtype", torch.float32)
        if pretrained_model_name_or_path is not None and "checkpoints" in str(
            pretrained_model_name_or_path
        ):
            if os.path.exists(pretrained_model_name_or_path):
                # NOTE use accelerator.checkpointing
                from safetensors.torch import load_file

                file_path = f"{pretrained_model_name_or_path}/model.safetensors"
                assert os.path.exists(file_path), f"Checkpoint {file_path} does not exist."
                model_state_dict = load_file(file_path)
                missing_keys, unexpected_keys = model.load_state_dict(
                    model_state_dict, strict=False
                )

                """ # load all checkpoint data, including weights, optimizer, etc.
                load_dict = torch.load(pretrained_model_name_or_path, weights_only=False)
                from torch.nn.parallel import DistributedDataParallel as DDP
                model = model.module if isinstance(model, DDP) else model
                missing_keys, unexpected_keys = model.load_state_dict(load_dict["model"], strict=False)  """

                if len(unexpected_keys) > 0:
                    logger.info(f"Unexpected keys in the checkpoint: {unexpected_keys}. ")
                if len(missing_keys) > 0:
                    logger.info(f"Missing keys in the checkpoint: {missing_keys}.")

                logger.info(f"Loaded model from {pretrained_model_name_or_path}")
            else:
                raise ValueError(f"Checkpoint {pretrained_model_name_or_path} does not exist. ")

        model.to(torch_dtype)
        return model

    @register_to_config
    def __init__(
        self,
        # sample_size: int = 128,
        # patch_size: int = 2,
        # in_channels: int = 16,
        # num_layers: int = 24,
        attention_head_dim: int = 64,
        num_attention_heads: int = 24,
        # joint_attention_dim: int = 4096,
        caption_projection_dim: int = 1536,
        pooled_projection_dim: int = 2048,
        # out_channels: int = 16,
        pos_embed_max_size: int = 192,
        dual_attention_layers: Tuple[
            int, ...
        ] = (),  # () for sd3.0; (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) for sd3.5
        qk_norm: Optional[str] = None,
        # VLA parameters
        training_phase: str = "joint",  # "joint", "action", "traj2d", "action_mini"
        # action head parameters
        action_num_blocks: int = 6,
        action_pred_horizon: int = 6,
        action_dim: int = 7,
        action_hidden_dim: int = 1536,
        action_nheads: int = 24,
        # action_attention_head_dim: Optional[int] = 64,
        n_conditions: int = 0,
        token_fusion: str = "concat",  # "concat", "cross"
        resnet_store_path: str = "cache/visual_features/resnet18/IN_1M_resnet18.pth",
        odim: int = 32,
        view_feature_dim: int = 1920,
        use_film: bool = False,
        combined_temb: bool = False,
        g1_spatial: bool = False,
        g1_spatial_receding_v2: bool = False,
        g1_spatial_previous_chunk_conditioning: bool = False,
        g1_spatial_previous_chunk_dropout_prob: float = 0.10,
        g1_spatial_residual_previous40: bool = False,
        g1_spatial_absolute_previous40: bool = False,
        g1_spatial_output_hidden_dim: int = 0,
    ):
        super().__init__()
        # self.inner_dim = num_attention_heads * attention_head_dim
        self.inner_dim = num_attention_heads * attention_head_dim

        self.combined_temb = combined_temb
        if self.combined_temb:
            self.time_ins_embed = CombinedTimestepTextProjEmbeddings(
                embedding_dim=self.inner_dim, pooled_projection_dim=pooled_projection_dim
            )  # used
        else:
            self.time_ins_embed = _TimeNetwork(time_dim=256, out_dim=action_hidden_dim)
        """ self.lang_embedder = nn.Linear(joint_attention_dim, caption_projection_dim) """

        # Set the observation projection
        self.obs_proj = ObservationProjection(
            action_pred_horizon=action_pred_horizon,
            action_dim=action_dim,
            hidden_dim=self.inner_dim,  # not used
            output_dim=action_hidden_dim,
            n_conditions=n_conditions,
            token_fusion=token_fusion,
            resnet_store_path=resnet_store_path,
            odim=odim,
            view_feature_dim=view_feature_dim,
            use_film=use_film,
            g1_spatial_residual_previous40=g1_spatial_residual_previous40,
            g1_spatial_absolute_previous40=g1_spatial_absolute_previous40,
        )

        total_params = sum(p.numel() for p in self.obs_proj.parameters() if p.requires_grad)
        logger.debug(f"ObservationEncoder parameters: {total_params:,}")
        # Set the action projection
        self.action_proj_in = ActionProjectionIn(
            action_pred_horizon=action_pred_horizon,
            action_dim=action_dim,
            output_dim=action_hidden_dim,
        )
        total_params = sum(p.numel() for p in self.action_proj_in.parameters() if p.requires_grad)
        logger.debug(f"ActionProjectionIn parameters: {total_params:,}")

        self.transformer_blocks = nn.ModuleList(
            [
                # IdentityBlock()
                VLATransformerBlock(  # JointTransformerBlock
                    dim=action_hidden_dim,
                    num_attention_heads=action_nheads,
                    attention_head_dim=attention_head_dim,
                    context_pre_only=i == action_num_blocks - 1,
                    qk_norm=qk_norm,
                    # use_dual_attention=True if i in dual_attention_layers else False,
                    training_phase=training_phase,  # "joint", "action", "traj2d", "action_mini"
                )
                for i in range(action_num_blocks)
            ]
        )
        total_params = sum(
            p.numel() for p in self.transformer_blocks[0].parameters() if p.requires_grad
        )
        logger.debug(f"ActionTransformerBlock parameters: {total_params:,}")

        self.g1_spatial_receding_v2 = g1_spatial_receding_v2
        self.g1_spatial_previous_chunk_conditioning = (
            g1_spatial_receding_v2 and g1_spatial_previous_chunk_conditioning
        )
        self.g1_spatial_previous_chunk_dropout_prob = float(g1_spatial_previous_chunk_dropout_prob)
        self.g1_spatial_residual_previous40 = bool(g1_spatial_residual_previous40)
        self.g1_spatial_absolute_previous40 = bool(g1_spatial_absolute_previous40)
        self.g1_spatial_overlap40_condition = (
            self.g1_spatial_residual_previous40 or self.g1_spatial_absolute_previous40
        )
        if self.g1_spatial_previous_chunk_conditioning:
            if self.g1_spatial_overlap40_condition:
                from psi.models.g1_spatial_v2 import G1SpatialV2PreviousEncoder

                self.previous_action_proj = G1SpatialV2PreviousEncoder(action_hidden_dim)
            else:
                self.previous_action_proj = nn.Sequential(
                    nn.Linear(action_dim, action_dim),
                    nn.GELU(),
                    nn.Linear(action_dim, action_hidden_dim),
                )
            self.previous_action_pos = nn.Parameter(
                torch.zeros(
                    1,
                    40 if self.g1_spatial_overlap40_condition else action_pred_horizon,
                    action_hidden_dim,
                )
            )
            self.previous_action_segment = nn.Parameter(torch.zeros(1, 1, action_hidden_dim))
            nn.init.normal_(self.previous_action_pos, std=0.02)
            nn.init.normal_(self.previous_action_segment, std=0.02)

        if g1_spatial_receding_v2:
            from psi.models.g1_spatial_v2 import (
                G1SpatialV2ActionProjectionOut,
                G1SpatialV2ResidualActionProjectionOut,
            )

            projection_cls = (
                G1SpatialV2ResidualActionProjectionOut
                if self.g1_spatial_overlap40_condition
                else G1SpatialV2ActionProjectionOut
            )
            self.action_proj_out = projection_cls(
                hidden_size=action_hidden_dim,
                **(
                    {"spatial_hidden_size": g1_spatial_output_hidden_dim}
                    if self.g1_spatial_overlap40_condition
                    else {}
                ),
            )
        elif g1_spatial:
            from psi.models.g1_spatial import G1SpatialActionProjectionOut

            self.action_proj_out = G1SpatialActionProjectionOut(hidden_size=action_hidden_dim)
        else:
            self.action_proj_out = ActionProjectionOut(
                hidden_size=action_hidden_dim,
                action_dim=action_dim,
            )
        total_params = sum(p.numel() for p in self.action_proj_out.parameters())
        logger.debug(f"ActionProjectionOut parameters: {total_params:,}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        pooled_projections: Optional[torch.Tensor] = None,
        timestep: Optional[torch.LongTensor] = None,
        block_controlnet_hidden_states: Optional[List] = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        vlm_attn_mask: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        skip_layers: Optional[List[int]] = None,
    ) -> Union[List[torch.Tensor], ActionTransformerModelOutput]:
        assert joint_attention_kwargs is not None

        if self.config.n_conditions > 0:  # type: ignore
            assert joint_attention_kwargs["traj2ds"].shape[1] == self.config.n_conditions, (
                "model n_conditions does not match"
            )  # type: ignore

        # L
        if self.combined_temb:
            temb = self.time_ins_embed(timestep, pooled_projections)
        else:
            temb = self.time_ins_embed(timestep)

        """ lang_hidden_states = self.lang_embedder(encoder_hidden_states) """

        # A
        noisy_action = joint_attention_kwargs.pop("action_hidden_embeds")
        action_hidden_states = self.action_proj_in(noisy_action)

        # Obs: V+Proprio
        obs_hidden_states, obs_token_mask = self.obs_proj(
            views=joint_attention_kwargs["views"],
            obs=joint_attention_kwargs["obs"],
            traj2ds=joint_attention_kwargs["traj2ds"],
            text_embeddings=pooled_projections,
            vlm_attn_mask=vlm_attn_mask,
        )  # S, B, d_model

        if self.g1_spatial_previous_chunk_conditioning:
            previous_action = joint_attention_kwargs.get("previous_action")
            previous_valid = joint_attention_kwargs.get("previous_valid_mask")
            previous_available = joint_attention_kwargs.get("previous_available")
            if previous_action is None or previous_valid is None or previous_available is None:
                raise ValueError("Spatial v2 previous-chunk conditioning inputs are required")
            expected_horizon = 40 if self.g1_spatial_overlap40_condition else noisy_action.shape[1]
            expected = (noisy_action.shape[0], expected_horizon, noisy_action.shape[2])
            if tuple(previous_action.shape) != expected:
                raise ValueError(f"previous action must be {expected}, got {previous_action.shape}")
            previous_valid = previous_valid.reshape(noisy_action.shape[0], expected_horizon) > 0.5
            previous_available = previous_available.reshape(noisy_action.shape[0], -1)[:, :1] > 0.5
            if (
                self.training
                and self.g1_spatial_previous_chunk_dropout_prob > 0.0
                and not self.g1_spatial_overlap40_condition
            ):
                keep = (
                    torch.rand(noisy_action.shape[0], 1, device=noisy_action.device)
                    >= self.g1_spatial_previous_chunk_dropout_prob
                )
                previous_available = previous_available & keep
            previous_mask = previous_valid & previous_available
            previous_tokens = self.previous_action_proj(previous_action.float()).to(
                dtype=obs_hidden_states.dtype
            )
            previous_tokens = (
                previous_tokens
                + self.previous_action_pos[:, : previous_tokens.shape[1]].to(previous_tokens.dtype)
                + self.previous_action_segment.to(previous_tokens.dtype)
            )
            previous_tokens = previous_tokens * previous_mask.unsqueeze(-1).to(
                previous_tokens.dtype
            )
            obs_hidden_states = torch.cat((obs_hidden_states, previous_tokens), dim=1)
            if obs_token_mask is None:
                obs_token_mask = torch.ones(
                    obs_hidden_states.shape[:2], device=obs_hidden_states.device, dtype=torch.bool
                )
                obs_token_mask[:, -previous_tokens.shape[1] :] = previous_mask
            else:
                obs_token_mask = torch.cat(
                    (obs_token_mask, previous_mask.to(device=obs_token_mask.device)), dim=1
                )

        for index_block, block in enumerate(self.transformer_blocks):
            is_skip = True if skip_layers is not None and index_block in skip_layers else False
            if is_skip:
                continue

            action_hidden_states, obs_hidden_states = block(
                # hidden_states=hidden_states, # V
                # lang_hidden_states=lang_hidden_states, # L
                action_hidden_states=action_hidden_states,  # A
                obs_hidden_states=obs_hidden_states,  # O
                temb=temb,
                obs_token_mask=obs_token_mask,
                # time_enc=time_enc,
                # obs_pos_emb=obs_pos_emb,
                # joint_attention_kwargs=joint_attention_kwargs,
            )

        action_output = self.action_proj_out(
            x=action_hidden_states,
            t=temb,
            # cond=obs_hidden_states,
        )
        return ActionTransformerModelOutput(action=action_output)
