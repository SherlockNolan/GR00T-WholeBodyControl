"""Frozen native Qwen3-VL/PaliGemma + the identical pretrained Workhorse DiT.

This is an opt-in architecture, not a migration of a native Gemma action expert.
All pretrained VLM parameters and GR00T DiT matrices must be accounted for.
No native model/checkpoint or tokenizer is downloaded implicitly.
"""

import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoProcessor, PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

from .head import G1WorkhorseActionHead


class WorkhorseConfig(PretrainedConfig):
    model_type = "g1_workhorse_native_v1"

    def __init__(self, backbone_kind="psi0", vlm_config=None, head_config=None, **kwargs):
        super().__init__(**kwargs)
        if backbone_kind not in ("psi0", "pi05"):
            raise ValueError("Native Workhorse backbone must be psi0 or pi05")
        self.backbone_kind = backbone_kind
        self.vlm_config = vlm_config or {}
        self.head_config = head_config or {}
        for key, value in self.head_config.items():
            setattr(self, key, value)


def native_config(kind, config_path=None):
    if config_path:
        path = Path(config_path)
        raw = json.loads((path / "config.json" if path.is_dir() else path).read_text())
        expected = "qwen3_vl" if kind == "psi0" else "paligemma"
        if raw.get("model_type") != expected:
            raise ValueError(
                f"Expected exported native {expected} VLM config, got {raw.get('model_type')}"
            )
        return raw
    if kind != "pi05":
        raise ValueError("Psi0 requires --vlm-config for its native Qwen3-VL")
    # Exact gemma_2b/SigLIP config from openpi.models_pytorch.gemma_pytorch.
    from transformers import PaliGemmaConfig

    config = PaliGemmaConfig()
    config._vocab_size = 257152
    config.image_token_index = 257152
    for key, value in dict(
        hidden_size=2048,
        intermediate_size=16384,
        num_attention_heads=8,
        head_dim=256,
        num_hidden_layers=18,
        num_key_value_heads=1,
        hidden_activation="gelu_pytorch_tanh",
        vocab_size=257152,
        use_adarms=False,
        adarms_cond_dim=None,
    ).items():
        setattr(config.text_config, key, value)
    config.vision_config.intermediate_size = 4304
    config.vision_config.projection_dim = 2048
    config.vision_config.projector_hidden_act = "gelu_fast"
    return config.to_dict()


def tensors(path):
    path = Path(path)
    if path.is_file():
        files = [path]
    elif (path / "model.safetensors.index.json").is_file():
        index = json.loads((path / "model.safetensors.index.json").read_text())
        files = [path / name for name in sorted(set(index["weight_map"].values()))]
    elif (path / "model.safetensors").is_file():
        files = [path / "model.safetensors"]
    elif (path / "vlm_model.safetensors").is_file():
        files = [path / "vlm_model.safetensors"]
    else:
        raise FileNotFoundError(f"No explicit native safetensors checkpoint at {path}")
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as reader:
            for name in reader.keys():
                yield name, reader, name


def load_subset(module, path, prefixes):
    expected = module.state_dict()
    loaded = set()
    with torch.no_grad():
        for source, reader, key in tensors(path):
            name = next(
                (
                    source[len(prefix) :]
                    for prefix in prefixes
                    if source.startswith(prefix) and source[len(prefix) :] in expected
                ),
                None,
            )
            if name is None:
                continue
            value = reader.get_tensor(key)
            if value.shape != expected[name].shape:
                raise ValueError(f"Pretrained tensor shape mismatch: {source}")
            expected[name].copy_(value)
            loaded.add(name)
    # Tied embedding/lm-head aliases may be omitted by safetensors.
    pointers = {expected[name].data_ptr() for name in loaded}
    missing = [
        name
        for name, value in expected.items()
        if name not in loaded and value.data_ptr() not in pointers
    ]
    if missing:
        raise ValueError(f"Incomplete native weight load ({len(missing)} missing): {missing[:8]}")
    return {"loaded_tensors": len(loaded), "missing": [], "source": str(Path(path).resolve())}


def _language(vlm):
    model = getattr(vlm, "model", vlm)
    language = getattr(model, "language_model", None)
    if language is None:
        language = vlm.language_model
    if hasattr(language, "model"):
        language = language.model
    return language


class NativeWorkhorseModel(PreTrainedModel):
    config_class = WorkhorseConfig
    base_model_prefix = "workhorse"

    def __init__(self, config):
        super().__init__(config)
        raw = dict(config.vlm_config)
        model_type = raw.pop("model_type")
        vlm_config = AutoConfig.for_model(model_type, **raw)
        # Config-only construction: from_pretrained restores local weights once.
        vlm_config._attn_implementation = "eager"
        if config.backbone_kind == "psi0":
            from transformers import Qwen3VLForConditionalGeneration

            self.vlm = Qwen3VLForConditionalGeneration(vlm_config)
        else:
            from transformers import PaliGemmaForConditionalGeneration

            self.vlm = PaliGemmaForConditionalGeneration(vlm_config)
        self.action_head = G1WorkhorseActionHead(config)
        self.vlm.requires_grad_(False).eval()
        self.collator = None
        self.post_init()

    def train(self, mode=True):
        super().train(mode)
        self.vlm.eval()
        return self

    def repair_rotary(self):
        # Reuse the verified non-persistent RoPE restoration, never load meta garbage.
        from .qwen_backbone import Qwen3Backbone, _assign_inv_freq, recompute_text_rotary_inv_freq

        if self.config.backbone_kind == "psi0":
            shim = Qwen3Backbone.__new__(Qwen3Backbone)
            nn.Module.__init__(shim)
            shim.model = self.vlm
            shim._reset_vision_rotary_inv_freq(self.vlm.config)
            shim._reset_language_rotary_inv_freq()
        else:
            language = _language(self.vlm)
            rotary = language.rotary_emb
            inv, _ = recompute_text_rotary_inv_freq(rotary, language.config, self.device)
            _assign_inv_freq(rotary, "inv_freq", inv, persistent=False)
            if hasattr(rotary, "original_inv_freq"):
                _assign_inv_freq(rotary, "original_inv_freq", inv.clone(), persistent=False)

    def backbone(self, inputs):
        device = self.device
        vlm_inputs = {key: value.to(device) for key, value in inputs["vlm_inputs"].items()}
        self.vlm.eval()
        with torch.no_grad():
            if self.config.backbone_kind == "psi0":
                result = self.vlm.model(
                    **vlm_inputs, output_hidden_states=True, return_dict=True, use_cache=False
                )
                features = result.last_hidden_state
                mask = vlm_inputs["attention_mask"].bool()
            else:
                images = vlm_inputs.pop("images").to(dtype=next(self.vlm.parameters()).dtype)
                language = _language(self.vlm)
                model = getattr(self.vlm, "model", self.vlm)
                embed_image = (
                    getattr(model, "get_image_features", None) or self.vlm.get_image_features
                )
                image_tokens = embed_image(images.flatten(0, 1))
                if hasattr(image_tokens, "pooler_output"):
                    image_tokens = image_tokens.pooler_output
                if isinstance(image_tokens, (list, tuple)):
                    image_tokens = torch.stack(image_tokens)
                image_tokens = image_tokens.reshape(len(images), -1, image_tokens.shape[-1])
                text = language.embed_tokens(vlm_inputs["input_ids"])
                text = text * math.sqrt(text.shape[-1])
                embeddings = torch.cat((image_tokens, text), dim=1)
                mask = torch.cat(
                    (
                        torch.ones(image_tokens.shape[:2], device=device, dtype=torch.bool),
                        vlm_inputs["attention_mask"].bool(),
                    ),
                    dim=1,
                )
                # Native OpenPI prefix: full bidirectional attention, padding excluded.
                attend = mask[:, None, :, None] & mask[:, None, None, :]
                attention = torch.where(attend, 0.0, torch.finfo(embeddings.dtype).min).to(
                    embeddings.dtype
                )
                result = language(
                    inputs_embeds=embeddings,
                    attention_mask=attention,
                    position_ids=mask.long().cumsum(-1) - 1,
                    use_cache=False,
                    return_dict=True,
                )
                features = result.last_hidden_state
        return BatchFeature(
            data={"backbone_features": features.float(), "backbone_attention_mask": mask}
        )

    def _head_input(self, inputs):
        return BatchFeature(
            data={
                key: value.to(self.device) for key, value in inputs.items() if key != "vlm_inputs"
            }
        )

    def forward(self, inputs):
        return self.action_head(self.backbone(inputs), self._head_input(inputs))

    @torch.no_grad()
    def get_action(self, inputs, options=None):
        return self.action_head.get_action(self.backbone(inputs), self._head_input(inputs), options)


class NativeProcessor:
    def __init__(self, kind, path, *, max_length=512):
        self.kind, self.max_length = kind, max_length
        self.path = Path(path)
        if kind == "psi0":
            self.processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        else:
            import sentencepiece

            file = self.path if self.path.is_file() else self.path / "paligemma_tokenizer.model"
            self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(file))

    def format_workhorse_history(self, images, language, relative_times):
        return {
            "native_content": dict(images=images, language=language, relative_times=relative_times)
        }

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "workhorse_processor.json").write_text(
            json.dumps(dict(backbone=self.kind, max_length=self.max_length)) + "\n"
        )
        if self.kind == "psi0":
            self.processor.save_pretrained(path)
        else:
            source = self.path if self.path.is_file() else self.path / "paligemma_tokenizer.model"
            if source.resolve() != (path / "paligemma_tokenizer.model").resolve():
                shutil.copy2(source, path / "paligemma_tokenizer.model")

    def collate(self, samples):
        contents = [sample["native_content"] for sample in samples]
        if self.kind == "psi0":
            from .policy import format_vlm_history

            # Bypass native dispatch to reuse GR00T's proven Qwen chat/time/eye formatting.
            formatter = type("QwenFormatter", (), {"processor": self.processor})()
            formatted = [
                format_vlm_history(
                    formatter, row["images"], row["language"], relative_times=row["relative_times"]
                )["vlm_content"]
                for row in contents
            ]
            vlm = dict(
                self.processor(
                    text=[row["text"] for row in formatted],
                    images=[image for row in formatted for image in row["images"]],
                    return_tensors="pt",
                    padding=True,
                )
            )
        else:
            # Keep native Pi0.5 SigLIP 224 internally; delivered camera crops remain 320.
            from .resize import resize_pi05

            images = torch.from_numpy(np.stack([row["images"] for row in contents])).permute(
                0, 1, 2, 5, 3, 4
            )
            images = resize_pi05(images.flatten(0, 2)).reshape(len(samples), 8, 3, 224, 224)
            ids, masks = [], []
            for row in contents:
                tags = " ".join(
                    f"t={row['relative_times'][i, eye]:.3f}s {name} camera"
                    for i in range(4)
                    for eye, name in enumerate(("left", "right"))
                )
                prompt = f"{tags}. {row['language']}".strip().replace("_", " ").replace("\n", " ")
                tokens = self.tokenizer.encode(prompt, add_bos=True) + self.tokenizer.encode("\n")
                if len(tokens) > self.max_length:
                    raise ValueError("Pi0.5 Workhorse prompt exceeds tokenizer max_length")
                ids.append(tokens + [0] * (self.max_length - len(tokens)))
                masks.append([True] * len(tokens) + [False] * (self.max_length - len(tokens)))
            vlm = dict(
                images=images, input_ids=torch.tensor(ids), attention_mask=torch.tensor(masks)
            )
        keys = set(samples[0]) - {"native_content"}
        if any(set(sample) - {"native_content"} != keys for sample in samples):
            raise ValueError("Partial Workhorse metadata in batch")
        inputs = {
            key: torch.as_tensor(np.stack([sample[key] for sample in samples])) for key in keys
        }
        inputs["vlm_inputs"] = vlm
        return {"inputs": inputs}


def initialize(
    kind,
    native_base,
    processor_path,
    head_base,
    *,
    calibration_hash,
    normalizer_hash,
    vlm_config_path=None,
):
    head = json.loads((Path(__file__).parents[1] / "head_config.json").read_text())
    head.update(
        g1_workhorse_calibration_sha256=calibration_hash,
        g1_workhorse_normalization_sha256=normalizer_hash,
    )
    native = native_config(kind, vlm_config_path)
    if native["text_config"]["hidden_size"] != head["backbone_embedding_dim"]:
        raise ValueError("Native VLM width differs from the pretrained Workhorse cross attention")
    model = NativeWorkhorseModel(
        WorkhorseConfig(backbone_kind=kind, vlm_config=native, head_config=head)
    )
    prefixes = ("vlm_model.", "") if kind == "psi0" else ("paligemma_with_expert.paligemma.", "")
    receipt = load_subset(model.vlm, native_base, prefixes)
    dit = load_subset(model.action_head.model, head_base, ("action_head.model.",))
    layernorm = load_subset(model.action_head.vlln, head_base, ("action_head.vlln.",))
    model.repair_rotary()
    model.vlm.to(torch.bfloat16).requires_grad_(False).eval()
    model.action_head.float().requires_grad_(True)
    processor = NativeProcessor(kind, processor_path)
    model.collator = processor.collate
    return (
        model,
        processor,
        dict(
            backbone=receipt,
            dit=dit,
            layernorm=layernorm,
            native_action_expert_retained=False,
            optimizer="fresh",
        ),
    )


def load_checkpoint(checkpoint):
    config = WorkhorseConfig.from_pretrained(str(checkpoint), local_files_only=True)
    model = NativeWorkhorseModel.from_pretrained(
        str(checkpoint), config=config, local_files_only=True, torch_dtype=torch.float32
    )
    model.repair_rotary()
    processor_config = json.loads((Path(checkpoint) / "workhorse_processor.json").read_text())
    processor = NativeProcessor(
        config.backbone_kind, checkpoint, max_length=processor_config["max_length"]
    )
    model.collator = processor.collate
    model.vlm.to(torch.bfloat16)
    model.action_head.float()
    return model, processor
