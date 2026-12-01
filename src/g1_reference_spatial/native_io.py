"""Successful native local-only processor and strict tensor-loading helpers."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoProcessor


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
        (path / "camera_spatial_processor.json").write_text(
            json.dumps(dict(backbone=self.kind, max_length=self.max_length)) + "\n"
        )
        if self.kind == "psi0":
            self.processor.save_pretrained(path)
        else:
            source = self.path if self.path.is_file() else self.path / "paligemma_tokenizer.model"
            if source.resolve() != (path / "paligemma_tokenizer.model").resolve():
                shutil.copy2(source, path / "paligemma_tokenizer.model")

    def collate(self, samples):
        pairs = [sample.get("g1_spatial_consistency_pair") for sample in samples]
        if any(value is not None for value in pairs):
            if not all(value is not None and len(value) == 2 for value in pairs):
                raise ValueError("A batch cannot mix paired and unpaired camera queries")
            batch = self.collate([p[0] for p in pairs] + [p[1] for p in pairs])
            batch["inputs"]["g1_spatial_consistency_pair_count"] = torch.tensor(
                len(pairs), dtype=torch.int64
            )
            return batch
        contents = [sample["native_content"] for sample in samples]
        if self.kind == "psi0":
            from .history_policy import format_vlm_history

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
            images = resize_pi05(images.flatten(0, 2)).reshape(
                len(samples), images.shape[1] * images.shape[2], 3, 224, 224
            )
            ids, masks = [], []
            for row in contents:
                tags = " ".join(
                    f"t={row['relative_times'][i, eye]:.3f}s {name} camera"
                    for i in range(len(row["relative_times"]))
                    for eye, name in enumerate(
                        ("mono",) if row["images"].shape[1] == 1 else ("left", "right")
                    )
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
