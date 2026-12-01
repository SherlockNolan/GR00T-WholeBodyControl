"""Frozen native VLMs with one identical GR00T Spatial DiT/RTC action head.

Psi0 ActionTransformer and Pi0.5 action-expert weights are not loaded. Native
VLM processing is preserved, including OpenPI's frozen language implementation.
"""

import json
import math
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

from .geometry import CONTRACT
from .head_factory import create_shared_action_head
from .native_io import NativeProcessor, _language, load_subset, native_config, tensors


class CameraNativeConfig(PretrainedConfig):
    model_type = "g1_reference_spatial_shared_dit_v2"

    def __init__(self, backbone_kind="psi0", vlm_config=None, **kwargs):
        if backbone_kind not in ("psi0", "pi05"):
            raise ValueError("Expected Psi0 or Pi0.5 VLM")
        if "native_head_config" in kwargs:
            raise ValueError("Legacy native action decoder is incompatible with the shared DiT")
        common = json.loads((Path(__file__).resolve().with_name("rtc_native_config.json")).read_text())
        for key in ("model_type", "architectures", "_name_or_path"):
            common.pop(key, None)
        common.update(kwargs)
        for key, expected in dict(
            max_state_dim=62, state_history_length=10, max_action_dim=62, action_horizon=45
        ).items():
            if common[key] != expected:
                raise ValueError(f"Wrong shared action-head ABI: {key}")
        if (
            common["g1_shared_action_head_architecture"] != "gr00t_spatial_dit_v1"
            or not common["use_alternate_vl_dit"]
        ):
            raise ValueError("All VLM adapters require the same GR00T AlternateVLDiT")
        super().__init__(**common)
        self.backbone_kind = backbone_kind
        self.vlm_config = vlm_config or {}
        self.g1_reference_spatial_contract = CONTRACT.to_dict()
        self.use_g1_reference_spatial_head = True
        self.use_g1_workhorse_head = False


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
        width = int(config.vlm_config["text_config"]["hidden_size"])
        common_width = int(config.backbone_embedding_dim)
        self.backbone_adapter = (
            nn.Identity() if width == common_width else nn.Linear(width, common_width)
        )
        self.vlm.requires_grad_(False).eval()
        self.collator = None
        self.post_init()
        self.action_head = create_shared_action_head(config)

    def train(self, mode=True):
        super().train(mode)
        self.vlm.eval()
        return self

    def finalize_trainable(self):
        self.vlm.requires_grad_(False).eval()
        self.backbone_adapter.requires_grad_(True)
        self.action_head.float().requires_grad_(True)
        self.action_head.state_encoder.requires_grad_(False)

    def repair_rotary(self):
        from .qwen_backbone import Qwen3Backbone, _assign_inv_freq, recompute_text_rotary_inv_freq

        if self.config.backbone_kind == "psi0":
            shim = Qwen3Backbone.__new__(Qwen3Backbone)
            nn.Module.__init__(shim)
            shim.model = self.vlm
            shim._reset_vision_rotary_inv_freq(self.vlm.config)
            shim._reset_language_rotary_inv_freq()
        else:
            for language in [_language(self.vlm)]:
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
                features = result.hidden_states[-1].float()
                mask = values["attention_mask"].bool()
                image_mask = values["input_ids"] == self.vlm.config.image_token_id
            else:
                images = values.pop("images")
                language = _language(self.vlm)
                visual = self.native_image_features(images.flatten(0, 1))
                visual = visual.reshape(len(images), -1, visual.shape[-1])
                text = language.embed_tokens(values["input_ids"])
                text = text * math.sqrt(text.shape[-1])
                prefix = torch.cat((visual, text), 1)
                mask = torch.cat(
                    (
                        torch.ones(visual.shape[:2], device=self.device, dtype=torch.bool),
                        values["attention_mask"].bool(),
                    ),
                    1,
                )
                image_mask = torch.cat(
                    (
                        torch.ones(visual.shape[:2], device=self.device, dtype=torch.bool),
                        torch.zeros(text.shape[:2], device=self.device, dtype=torch.bool),
                    ),
                    1,
                )
                allowed = mask[:, None, :, None] & mask[:, None, None, :]
                attention = torch.where(allowed, 0.0, torch.finfo(prefix.dtype).min).to(
                    prefix.dtype
                )
                result = language(
                    inputs_embeds=prefix,
                    attention_mask=attention,
                    position_ids=mask.long().cumsum(-1) - 1,
                    use_cache=False,
                    return_dict=True,
                )
                features = result.last_hidden_state.float()
        # The optional width bridge is trainable, outside the frozen VLM scope.
        features = self.backbone_adapter(features)
        return BatchFeature(
            data=dict(
                backbone_features=features, backbone_attention_mask=mask, image_mask=image_mask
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


def load_shared_action_head(head, path):
    """Load GR00T-compatible tensors and require the complete common DiT trunk."""
    expected = head.state_dict()
    loaded = set()
    mismatched = []
    with torch.no_grad():
        for name, reader, key in tensors(path):
            if not name.startswith("action_head."):
                continue
            name = name.removeprefix("action_head.")
            if name not in expected:
                continue
            value = reader.get_tensor(key)
            if value.shape != expected[name].shape:
                mismatched.append(name)
                continue
            expected[name].copy_(value)
            loaded.add(name)
    required = {
        name
        for name in expected
        if name.startswith(("model.", "vl_self_attention.", "vlln.", "position_embedding."))
    }
    missing = sorted(required - loaded)
    if missing or not required:
        raise ValueError(f"Shared GR00T action head not fully loaded: {missing[:8]}")
    return dict(
        source=str(Path(path).resolve()),
        loaded_tensors=len(loaded),
        missing_trunk_tensors=[],
        new_spatial_tensors=sorted(set(expected) - loaded),
        incompatible_spatial_tensors=mismatched,
        architecture="gr00t_spatial_dit_v1",
    )


def initialize(
    kind,
    native_base,
    processor_path,
    *,
    calibration_hash,
    normalizer_hash,
    vlm_config_path=None,
    action_head_base=None,
):
    if action_head_base is None:
        raise ValueError("Supply --action-head-base with the same GR00T checkpoint for all VLMs")
    cfg = CameraNativeConfig(
        backbone_kind=kind,
        vlm_config=native_config(kind, vlm_config_path),
        g1_reference_spatial_calibration_sha256=calibration_hash,
        g1_reference_spatial_normalization_sha256=normalizer_hash,
    )
    model = CameraNativeModel(cfg)
    prefixes = ("vlm_model.", "") if kind == "psi0" else ("paligemma_with_expert.paligemma.", "")
    receipts = dict(
        vlm=load_subset(model.vlm, native_base, prefixes),
        shared_action_head=load_shared_action_head(model.action_head, action_head_base),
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
            native_action_decoder_retained=False,
            shared_gr00t_action_head=True,
            pretrained=receipts,
            optimizer="fresh",
            contract=CONTRACT.to_dict(),
        ),
    )


def load_checkpoint(path):
    path = Path(path)
    raw = json.loads((path / "config.json").read_text())
    if raw.get("model_type") != CameraNativeConfig.model_type:
        raise ValueError("Legacy native-decoder checkpoint requires its pinned historical code")
    config = CameraNativeConfig.from_pretrained(str(path), local_files_only=True)
    if config.g1_reference_spatial_contract != CONTRACT.to_dict():
        raise ValueError("Wrong camera Spatial ABI")
    model, info = CameraNativeModel.from_pretrained(
        str(path),
        config=config,
        local_files_only=True,
        torch_dtype=torch.float32,
        output_loading_info=True,
    )
    if info["missing_keys"] or info["unexpected_keys"] or info.get("mismatched_keys"):
        raise ValueError("Incomplete or incompatible shared-head checkpoint")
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
    if raw.get("model_type") == "g1_reference_spatial_native_v1":
        raise ValueError("Use the pinned historical native-decoder code for this checkpoint")
    if not raw.get("use_g1_reference_spatial_head"):
        raise ValueError("Require current camera-heading62 RTC checkpoint")
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    model = Gr00tN1d7.from_pretrained(str(path), local_files_only=True, torch_dtype=torch.float32)
    from .resume import restore_saved_backbone_precision

    restore_saved_backbone_precision(model, path)
    return model, Gr00tN1d7Processor.from_pretrained(str(path), local_files_only=True)
