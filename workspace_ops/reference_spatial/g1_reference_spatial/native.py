"""Original native VLM/decoder pairs with the common camera Spatial contract.

Psi0 keeps its ActionTransformerModel; Pi0.5 keeps the native AdaRMS Gemma
expert attending to frozen per-layer PaliGemma prefix K/V. No GR00T DiT is
instantiated for either. Strict loaders reject absent or mismatched trunks.
"""

import json
import math
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

from .geometry import CONTRACT
from .native_heads import Pi05SpatialHead, Psi0SpatialHead
from .native_io import NativeProcessor, _language, load_subset, native_config


class CameraNativeConfig(PretrainedConfig):
    model_type = "g1_reference_spatial_native_v1"

    def __init__(self, backbone_kind="psi0", vlm_config=None, native_head_config=None, **kwargs):
        expected = dict(
            g1_reference_spatial_contract=CONTRACT.to_dict(),
            max_state_dim=62,
            state_history_length=CONTRACT.state_frames,
            max_action_dim=62,
            action_horizon=45,
            num_inference_timesteps=4,
            g1_spatial_previous_chunk_horizon=30,
            g1_spatial_rtc_enabled=True,
        )
        for key, value in expected.items():
            if key in kwargs and kwargs[key] != value:
                raise ValueError(f"Incompatible camera Spatial config: {key}")
        # Reuse the exact active RTC/loss hyperparameters; only native width,
        # transformer family and frozen-VLM processing differ.
        common = json.loads((Path(__file__).parents[1] / "rtc_native_config.json").read_text())
        for key in [
            "model_type",
            "architectures",
            "backbone_config",
            "_name_or_path",
            "dtype",
            "torch_dtype",
        ]:
            common.pop(key, None)
        native_h = native_head_config or default_head(backbone_kind)
        width = int(native_h["width"])
        vlm_width = int((vlm_config or {}).get("text_config", {}).get("hidden_size", 2048))
        common.update(
            hidden_size=width,
            input_embedding_dim=width,
            backbone_embedding_dim=vlm_width,
            use_alternate_vl_dit=False,
            use_vlln=False,
            vl_self_attention_cfg={"num_layers": 0},
            max_num_embodiments=1,
            tune_vlln=False,
            diffusion_model_cfg={
                "native_decoder": backbone_kind,
                "num_layers": native_h.get(
                    "layers", native_h.get("expert_config", {}).get("num_hidden_layers")
                ),
            },
        )
        common.update(kwargs)
        super().__init__(**common)
        if backbone_kind not in ["psi0", "pi05"]:
            raise ValueError("Unknown native backbone")
        self.backbone_kind = backbone_kind
        self.vlm_config = vlm_config or {}
        self.native_head_config = native_head_config or default_head(backbone_kind)
        self.g1_reference_spatial_contract = CONTRACT.to_dict()
        self.g1_spatial_rotation_base_noise_std_rad = 0.5
        self.g1_spatial_rotation_flow_reference = "identity"
        self.use_g1_reference_spatial_head = True
        self.use_g1_workhorse_head = False
        self.max_state_dim = 62
        self.state_history_length = CONTRACT.state_frames
        self.max_action_dim = 62
        self.action_horizon = 45
        self.num_inference_timesteps = 4
        self.g1_spatial_previous_chunk_conditioning = True
        self.g1_spatial_previous_chunk_horizon = 30
        self.g1_spatial_rtc_enabled = True


class CameraNativeModel(PreTrainedModel):
    config_class = CameraNativeConfig
    base_model_prefix = "camera_spatial"

    def __init__(self, config):
        super().__init__(config)
        raw = dict(config.vlm_config)
        kind = raw.pop("model_type")
        vconfig = AutoConfig.for_model(kind, **raw)
        vconfig._attn_implementation = "eager"
        if config.backbone_kind == "psi0":
            from transformers import Qwen3VLForConditionalGeneration

            self.vlm = Qwen3VLForConditionalGeneration(vconfig)
            self.action_head = Psi0SpatialHead(config)
        else:
            from transformers import PaliGemmaForConditionalGeneration

            self.vlm = PaliGemmaForConditionalGeneration(vconfig)
            # OpenPI's native Gemma prefix intentionally omits HF's extra
            # sqrt(hidden_size) embedding multiplication. Isolate its native
            # implementation too, rather than silently changing prefix K/V.
            from .native_gemma_config import GemmaConfig
            from .native_gemma_decoder import GemmaModel

            original_language = _language(self.vlm)
            language_config = original_language.config.to_dict()
            language_config.update(use_adarms=False, adarms_cond_dim=None)
            language_config["hidden_act"] = (
                language_config.get("hidden_activation")
                or language_config.get("hidden_act")
                or "gelu_pytorch_tanh"
            )
            native_language = GemmaModel(GemmaConfig(**language_config))
            for parent in self.vlm.modules():
                for name, child in list(parent._modules.items()):
                    if child is original_language:
                        parent._modules[name] = native_language
            self.action_head = Pi05SpatialHead(config)
        self.vlm.requires_grad_(False).eval()
        self.collator = None
        self.post_init()

    def train(self, mode=True):
        super().train(mode)
        self.vlm.eval()
        return self

    def finalize_trainable(self):
        self.vlm.requires_grad_(False).eval()
        self.action_head.float().requires_grad_(True)
        self.action_head.state_encoder.requires_grad_(False)
        if self.config.backbone_kind == "psi0":
            self.action_head.native.time_ins_embed.w.requires_grad_(False)

    def repair_rotary(self):
        from .qwen_backbone import Qwen3Backbone, _assign_inv_freq, recompute_text_rotary_inv_freq

        if self.config.backbone_kind == "psi0":
            shim = Qwen3Backbone.__new__(Qwen3Backbone)
            nn.Module.__init__(shim)
            shim.model = self.vlm
            shim._reset_vision_rotary_inv_freq(self.vlm.config)
            shim._reset_language_rotary_inv_freq()
        else:
            for language in [_language(self.vlm), self.action_head.expert]:
                rotary = language.rotary_emb
                inv, _ = recompute_text_rotary_inv_freq(rotary, language.config, self.device)
                _assign_inv_freq(rotary, "inv_freq", inv, persistent=False)
                if hasattr(rotary, "original_inv_freq"):
                    _assign_inv_freq(rotary, "original_inv_freq", inv.clone(), persistent=False)

    def apply_native_precision(self):
        self.vlm.to(torch.bfloat16)
        if self.config.backbone_kind == "pi05":
            keep = (
                "vision_tower.vision_model.embeddings.patch_embedding.weight",
                "vision_tower.vision_model.embeddings.patch_embedding.bias",
                "vision_tower.vision_model.embeddings.position_embedding.weight",
                "input_layernorm",
                "post_attention_layernorm",
                "model.norm",
            )
            for name, parameter in self.vlm.named_parameters():
                if any(part in name for part in keep):
                    parameter.data = parameter.data.float()

    def native_image_features(self, images):
        # OpenPI's native patched PaliGemma returns projected image tokens
        # WITHOUT HF's extra division by sqrt(text_hidden_size).
        model = getattr(self.vlm, "model", self.vlm)
        vision = model.vision_tower
        dtype = vision.vision_model.embeddings.patch_embedding.weight.dtype
        return model.multi_modal_projector(vision(images.to(dtype)).last_hidden_state)

    def backbone(self, inputs):
        values = {k: v.to(self.device) for k, v in inputs["vlm_inputs"].items()}
        self.vlm.eval()
        with torch.no_grad():
            if self.config.backbone_kind == "psi0":
                result = self.vlm(
                    **values,
                    output_hidden_states=True,
                    return_dict=True,
                    use_cache=False,
                    logits_to_keep=torch.empty(0, dtype=torch.long, device=self.device),
                )
                return BatchFeature(
                    data=dict(
                        backbone_features=result.hidden_states[-1].float(),
                        backbone_attention_mask=values["attention_mask"].bool(),
                    )
                )
            images = values.pop("images")
            language = _language(self.vlm)
            visual = self.native_image_features(images.flatten(0, 1))
            visual = visual.reshape(len(images), -1, visual.shape[-1])
            text = language.embed_tokens(values["input_ids"])
            text = text * math.sqrt(text.shape[-1])
            features = torch.cat((visual, text), 1)
            mask = torch.cat(
                (
                    torch.ones(visual.shape[:2], device=self.device, dtype=torch.bool),
                    values["attention_mask"].bool(),
                ),
                1,
            )
            allowed = mask[:, None, :, None] & mask[:, None, None, :]
            attention = torch.where(allowed, 0.0, torch.finfo(features.dtype).min).to(
                features.dtype
            )
            # Exactly one frozen native prefix pass per query; the native expert
            # reads this cache without mutating it on each of four flow steps.
            result = language(
                inputs_embeds=features,
                attention_mask=attention,
                position_ids=mask.long().cumsum(-1) - 1,
                use_cache=True,
                return_dict=True,
            )
            return BatchFeature(
                data=dict(
                    backbone_features=result.last_hidden_state.float(),
                    backbone_attention_mask=mask,
                    prefix_key_values=result.past_key_values,
                )
            )

    def _head_input(self, inputs):
        return BatchFeature(
            data={k: v.to(self.device) for k, v in inputs.items() if k != "vlm_inputs"}
        )

    def forward(self, inputs):
        return self.action_head(self.backbone(inputs), self._head_input(inputs))

    @torch.no_grad()
    def get_action(self, inputs, options=None):
        return self.action_head.get_action(self.backbone(inputs), self._head_input(inputs), options)


def default_head(kind):
    if kind == "psi0":
        return dict(width=1536, spatial_width=1536, layers=6, heads=24, head_dim=64)
    return dict(
        width=1024,
        spatial_width=1536,
        expert_config=dict(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=18,
            num_attention_heads=8,
            num_key_value_heads=1,
            head_dim=256,
            vocab_size=257152,
            hidden_act="gelu_pytorch_tanh",
        ),
    )


def initialize(
    kind, native_base, processor_path, *, calibration_hash, normalizer_hash, vlm_config_path=None
):
    raw = native_config(kind, vlm_config_path)
    cfg = CameraNativeConfig(
        backbone_kind=kind,
        vlm_config=raw,
        native_head_config=default_head(kind),
        g1_reference_spatial_calibration_sha256=calibration_hash,
        g1_reference_spatial_normalization_sha256=normalizer_hash,
    )
    model = CameraNativeModel(cfg)
    prefixes = ("vlm_model.", "") if kind == "psi0" else ("paligemma_with_expert.paligemma.", "")
    receipts = dict(vlm=load_subset(model.vlm, native_base, prefixes))
    if kind == "psi0":
        # All native transformer/time/view/normalization matrices must load.
        for name in [
            "transformer_blocks",
            "time_ins_embed",
            "obs_proj.views_proj",
            "obs_proj.enc_pos",
            "action_proj_out.adaLN_modulation",
        ]:
            part = model.action_head.native.get_submodule(name)
            receipts[name] = load_subset(part, native_base, ("action_model." + name + ".",))
    else:
        receipts["native_gemma_expert"] = load_subset(
            model.action_head.expert, native_base, ("paligemma_with_expert.gemma_expert.model.",)
        )
        for name in ["time_mlp_in", "time_mlp_out"]:
            receipts[name] = load_subset(
                model.action_head.get_submodule(name), native_base, (name + ".",)
            )
    model.repair_rotary()
    model.apply_native_precision()
    model.finalize_trainable()
    processor = NativeProcessor(kind, processor_path)
    model.collator = processor.collate
    return (
        model,
        processor,
        dict(
            native_action_decoder_retained=True,
            pretrained=receipts,
            new_spatial_state_previous_action_adapters=True,
            optimizer="fresh",
            contract=CONTRACT.to_dict(),
        ),
    )


def load_checkpoint(path):
    path = Path(path)
    config = CameraNativeConfig.from_pretrained(str(path), local_files_only=True)
    if config.g1_reference_spatial_contract != CONTRACT.to_dict():
        raise ValueError("Wrong camera Spatial ABI")
    model = CameraNativeModel.from_pretrained(
        str(path), config=config, local_files_only=True, torch_dtype=torch.float32
    )
    model.repair_rotary()
    p = json.loads((path / "camera_spatial_processor.json").read_text())
    processor = NativeProcessor(config.backbone_kind, path, max_length=p["max_length"])
    model.collator = processor.collate
    model.apply_native_precision()
    model.action_head.float()
    return model, processor


def load_model(path):
    raw = json.loads((Path(path) / "config.json").read_text())
    if raw.get("model_type") == CameraNativeConfig.model_type:
        return load_checkpoint(path)
    if not raw.get("use_g1_reference_spatial_head"):
        raise ValueError("Require current camera-heading62 RTC checkpoint")
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    model = Gr00tN1d7.from_pretrained(str(path), local_files_only=True, torch_dtype=torch.float32)
    from .resume import restore_saved_backbone_precision

    restore_saved_backbone_precision(model, path)
    return model, Gr00tN1d7Processor.from_pretrained(str(path), local_files_only=True)
