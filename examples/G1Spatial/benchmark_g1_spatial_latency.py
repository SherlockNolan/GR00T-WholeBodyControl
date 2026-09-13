#!/usr/bin/env python3
"""Benchmark G1 spatial GR00T inference latency and write an export latency profile."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import types
from typing import Any

import numpy as np
import torch


G1_ACTION_GROUPS = {
    "future_heading_xy_world_z_key_pos": 18,
    "future_heading_key_rot": 24,
    "extra_control_target": 20,
}
G1_STATE_DIMS = {
    "proprio": 29,
    "heading_xy_world_z_key_pos": 18,
    "heading_key_rot": 24,
    "wrist_pos": 6,
    "gripper_state": 2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("action-head", "policy"), default="action-head")
    parser.add_argument("--model-path", default=None, help="Fine-tuned GR00T checkpoint for --mode policy.")
    parser.add_argument("--embodiment-tag", default="NEW_EMBODIMENT")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--reset-policy-seed-each-iter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reset RNG before every policy get_action call. This keeps synthetic "
            "benchmark inputs on one valid diffusion sample path while preserving "
            "the same model compute."
        ),
    )
    parser.add_argument("--safety-margin-s", type=float, default=0.02)
    parser.add_argument("--output-json", default=None, help="Write latency profile JSON.")
    parser.add_argument(
        "--include-samples",
        action="store_true",
        help="Include individual measured latencies in the JSON output.",
    )
    parser.add_argument(
        "--stage-breakdown",
        action="store_true",
        help="Also benchmark policy preprocessing, backbone, action head, and decoding stages.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow --mode policy to resolve a Hugging Face repo id with snapshot_download.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use only already-cached Hugging Face files when resolving a repo id.",
    )
    parser.add_argument("--hf-revision", default=None, help="Optional Hugging Face model revision.")
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--backbone-init-config-model",
        default=None,
        help=(
            "Optional public Qwen3-VL config repo/path used to initialize the gated "
            "Cosmos backbone structure before GR00T checkpoint weights are loaded."
        ),
    )

    parser.add_argument("--preset", choices=("tiny", "medium", "real"), default="real")
    parser.add_argument("--num-vl-tokens", type=int, default=128)
    parser.add_argument("--num-inference-timesteps", type=int, default=4)
    parser.add_argument("--action-horizon", type=int, default=15)
    parser.add_argument("--state-history-length", type=int, default=5)
    parser.add_argument("--state-dim", type=int, default=132)
    parser.add_argument("--action-dim", type=int, default=68)
    parser.add_argument("--condition-dim", type=int, default=79)
    parser.add_argument(
        "--receding-v2",
        action="store_true",
        help="Require and benchmark the independent 60x62/2.5 Hz Spatial v2 ABI.",
    )
    parser.add_argument("--use-alternate-vl-dit", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=256)
    parser.add_argument("--language", default="pick up the bottle")
    parser.add_argument(
        "--state-dims-json",
        default=None,
        help="JSON dict for policy-mode state key widths. Defaults to G1 spatial dims.",
    )
    return parser.parse_args()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def add_repo_to_path() -> None:
    root = str(repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def make_package(name: str, path: Path | None = None) -> types.ModuleType:
    package = sys.modules.get(name)
    if package is None:
        package = types.ModuleType(name)
        sys.modules[name] = package
    if path is not None:
        package.__path__ = [str(path)]  # type: ignore[attr-defined]
    return package


def load_module(module_name: str, path: Path) -> types.ModuleType:
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_action_head_classes() -> tuple[type, type]:
    """Load only the action-head files, avoiding full gr00t.model package imports."""
    root = repo_root()
    make_package("gr00t", root / "gr00t")
    make_package("gr00t.configs", root / "gr00t/configs")
    configs_model = make_package("gr00t.configs.model", root / "gr00t/configs/model")
    if not hasattr(configs_model, "register_model_config"):
        configs_model.MODEL_CONFIG_TYPES = {}

        def register_model_config(shortname: str, configtype: type) -> None:
            configs_model.MODEL_CONFIG_TYPES[shortname] = configtype

        configs_model.register_model_config = register_model_config
    make_package("gr00t.model", root / "gr00t/model")
    make_package("gr00t.model.modules", root / "gr00t/model/modules")
    make_package("gr00t.model.gr00t_n1d7", root / "gr00t/model/gr00t_n1d7")

    load_module(
        "gr00t.model.modules.embodiment_conditioned_mlp",
        root / "gr00t/model/modules/embodiment_conditioned_mlp.py",
    )
    load_module(
        "gr00t.model.modules.g1_spatial_ref_head",
        root / "gr00t/model/modules/g1_spatial_ref_head.py",
    )
    load_module("gr00t.model.modules.dit", root / "gr00t/model/modules/dit.py")
    cfg_module = load_module(
        "gr00t.configs.model.gr00t_n1d7",
        root / "gr00t/configs/model/gr00t_n1d7.py",
    )
    model_module = load_module(
        "gr00t.model.gr00t_n1d7.gr00t_n1d7",
        root / "gr00t/model/gr00t_n1d7/gr00t_n1d7.py",
    )
    return cfg_module.Gr00tN1d7Config, model_module.Gr00tN1d7ActionHead


def select_dtype(device: torch.device, dtype_name: str) -> torch.dtype:
    if dtype_name == "float32" or device.type == "cpu":
        return torch.float32
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_policy_rng(args: argparse.Namespace) -> None:
    if not bool(args.reset_policy_seed_each_iter):
        return
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))
    np.random.seed(int(args.seed) & 0xFFFF_FFFF)


def summarize_latencies(
    latencies_s: list[float],
    *,
    mode: str,
    scope: str,
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    values = np.asarray(latencies_s, dtype=np.float64)
    summary = {
        "mode": mode,
        "scope": scope,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "batch_size": int(args.batch_size),
        "warmup": int(args.warmup),
        "iters": int(args.iters),
        "mean_s": float(values.mean()),
        "std_s": float(values.std()),
        "min_s": float(values.min()),
        "max_s": float(values.max()),
        "p05_s": float(np.quantile(values, 0.05)),
        "p10_s": float(np.quantile(values, 0.10)),
        "p50_s": float(np.quantile(values, 0.50)),
        "p90_s": float(np.quantile(values, 0.90)),
        "p95_s": float(np.quantile(values, 0.95)),
        "p99_s": float(np.quantile(values, 0.99)),
        "safety_margin_s": float(args.safety_margin_s),
    }
    summary["recommended_latency_s"] = float(summary["p95_s"] + args.safety_margin_s)
    summary["sample_latency_mean_s"] = summary["mean_s"]
    summary["sample_latency_jitter_s"] = summary["std_s"]
    deadlines_s = {"4hz": 0.25, "3hz": 1.0 / 3.0}
    summary["deadline_stats"] = {
        name: {
            "deadline_s": deadline,
            "miss_count": int(np.count_nonzero(values > deadline)),
            "miss_rate": float(np.mean(values > deadline)),
        }
        for name, deadline in deadlines_s.items()
    }
    histogram_edges_s = np.asarray(
        [0.0, 0.095, 0.098, 0.100, 0.105, 0.120, 0.150, 0.200, 0.250, 1.0 / 3.0, np.inf]
    )
    histogram_counts, _ = np.histogram(values, bins=histogram_edges_s)
    summary["histogram"] = [
        {
            "low_s": float(low),
            "high_s": None if np.isinf(high) else float(high),
            "count": int(count),
            "fraction": float(count / values.size),
        }
        for low, high, count in zip(
            histogram_edges_s[:-1], histogram_edges_s[1:], histogram_counts, strict=True
        )
    ]
    if args.include_samples:
        summary["latency_samples_s"] = [float(value) for value in values]
    if device.type == "cuda":
        summary["cuda_device_name"] = torch.cuda.get_device_name(device)
        summary["cuda_max_memory_mb"] = float(torch.cuda.max_memory_allocated(device) / 1024 / 1024)
    return summary


def attach_policy_e2e_cadence(summary: dict[str, Any]) -> None:
    eps = 1e-9
    mean_s = max(float(summary["mean_s"]), eps)
    p50_s = max(float(summary["p50_s"]), eps)
    p95_s = max(float(summary["p95_s"]), eps)
    p05_s = max(float(summary["p05_s"]), 0.0)
    high_s = max(p95_s + float(summary.get("safety_margin_s", 0.0)), p05_s)
    summary.update(
        {
            "profile_type": "groot_policy_end_to_end",
            "profile_version": 1,
            "end_to_end_mean_hz": float(1.0 / mean_s),
            "end_to_end_p50_hz": float(1.0 / p50_s),
            "end_to_end_p95_hz": float(1.0 / p95_s),
            "export_fps": float(1.0 / mean_s),
            "recommended_export_fps": float(1.0 / mean_s),
            "vla_interval_low_s": float(p05_s),
            "vla_interval_high_s": float(high_s),
            "vla_interval_mean_s": float(summary["mean_s"]),
            "vla_interval_std_s": float(summary["std_s"]),
            "recommended_motion_advance": {
                "interval_s": [float(p05_s), float(high_s)],
                "mean_s": float(summary["mean_s"]),
                "std_s": float(summary["std_s"]),
            },
            "cadence_note": (
                "This profile measures Gr00tPolicy.get_action end-to-end: processor, "
                "VLM backbone, action head, and action decoding. Use this profile for "
                "rollout motion_advance sampling and GR00T dataset export cadence."
            ),
        }
    )


def attach_receding_v2_cadence(summary: dict[str, Any]) -> None:
    """Record integer-control-time latency for the 60/10 scheduler contract."""

    for percentile in ("p50", "p95", "p99"):
        latency_s = float(summary[f"{percentile}_s"])
        summary[f"{percentile}_latency_steps"] = int(np.ceil(latency_s / 0.02))
    summary.update(
        {
            "profile_type": "g1_spatial_receding_v2_policy_end_to_end",
            "profile_version": 2,
            "reference_dt_s": 0.02,
            "query_interval_steps": 20,
            "query_period_s": 0.4,
            "complete_first_window_max_latency_steps": 50,
            "old_chunk_no_padding_latency_budget_steps": 31,
            "p99_within_0p62s_budget": bool(summary["p99_s"] <= 0.62),
            "cadence_note": (
                "End-to-end get_action latency is quantized upward to 20 ms control steps. "
                "Runtime consumes measured simulation-step latency; this profile is diagnostic "
                "and is never injected as VLA state or motion-advance augmentation."
            ),
        }
    )


def resolve_policy_model_path(args: argparse.Namespace) -> tuple[str, str | None]:
    raw_model_path = str(args.model_path)
    local_path = Path(raw_model_path).expanduser()
    if local_path.exists():
        return str(local_path.resolve()), None

    looks_like_hf_repo = "/" in raw_model_path and not raw_model_path.startswith((".", "/"))
    if not looks_like_hf_repo:
        raise FileNotFoundError(f"Policy model path does not exist: {raw_model_path}")
    if not args.allow_download:
        raise FileNotFoundError(
            f"{raw_model_path!r} looks like a Hugging Face repo id but is not local. "
            "Pass --allow-download to snapshot it before benchmarking."
        )

    from huggingface_hub import snapshot_download

    snapshot_path = snapshot_download(
        repo_id=raw_model_path,
        revision=args.hf_revision,
        local_files_only=bool(args.local_files_only),
    )
    return str(Path(snapshot_path).resolve()), raw_model_path


def write_summary(summary: dict[str, Any], output_json: str | None) -> None:
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    print(text)
    if output_json:
        path = Path(output_json).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")


def preset_dimensions(preset: str) -> dict[str, int]:
    if preset == "tiny":
        return {
            "hidden_size": 128,
            "input_embedding_dim": 192,
            "backbone_embedding_dim": 256,
            "num_layers": 2,
            "num_attention_heads": 4,
            "attention_head_dim": 48,
        }
    if preset == "medium":
        return {
            "hidden_size": 512,
            "input_embedding_dim": 768,
            "backbone_embedding_dim": 1024,
            "num_layers": 8,
            "num_attention_heads": 16,
            "attention_head_dim": 48,
        }
    return {
        "hidden_size": 1024,
        "input_embedding_dim": 1536,
        "backbone_embedding_dim": 2048,
        "num_layers": 16,
        "num_attention_heads": 32,
        "attention_head_dim": 48,
    }


def benchmark_action_head(args: argparse.Namespace) -> dict[str, Any]:
    try:
        from transformers.feature_extraction_utils import BatchFeature

        Gr00tN1d7Config, Gr00tN1d7ActionHead = load_action_head_classes()
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Action-head benchmark requires the official GR00T runtime deps. "
            "Install at least diffusers/transformers/dm-tree in this environment."
        ) from exc

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = select_dtype(device, args.dtype)
    dims = preset_dimensions(args.preset)
    action_groups = dict(G1_ACTION_GROUPS)
    if args.action_dim != sum(action_groups.values()):
        action_groups = {"spatial_ref": int(args.action_dim)}

    config = Gr00tN1d7Config(
        max_state_dim=int(args.state_dim),
        max_action_dim=int(args.action_dim),
        action_horizon=int(args.action_horizon),
        state_history_length=int(args.state_history_length),
        hidden_size=dims["hidden_size"],
        input_embedding_dim=dims["input_embedding_dim"],
        backbone_embedding_dim=dims["backbone_embedding_dim"],
        use_g1_spatial_ref_head=True,
        use_g1_spatial_receding_v2_head=bool(args.receding_v2),
        g1_spatial_condition_dim=int(args.condition_dim),
        g1_spatial_condition_state_start=0,
        g1_spatial_condition_state_end=int(args.condition_dim),
        g1_spatial_action_groups=action_groups,
        g1_spatial_action_loss_weights={
            "future_heading_xy_world_z_key_pos": 1.0,
            "future_heading_key_rot": 0.5,
            "extra_control_target": 1.0,
        },
        g1_spatial_zero_init_conditioner=True,
        num_inference_timesteps=int(args.num_inference_timesteps),
        use_alternate_vl_dit=bool(args.use_alternate_vl_dit),
        use_vlln=True,
        attn_dropout=0.0,
        diffusion_model_cfg={
            "positional_embeddings": None,
            "num_layers": dims["num_layers"],
            "num_attention_heads": dims["num_attention_heads"],
            "attention_head_dim": dims["attention_head_dim"],
            "norm_type": "ada_norm",
            "dropout": 0.0,
            "final_dropout": False,
            "output_dim": dims["hidden_size"],
            "interleave_self_attention": True,
        },
    )
    head = Gr00tN1d7ActionHead(config).eval().to(device=device, dtype=dtype)

    batch_size = int(args.batch_size)
    vl_tokens = int(args.num_vl_tokens)
    backbone_features = torch.randn(
        batch_size,
        vl_tokens,
        dims["backbone_embedding_dim"],
        device=device,
        dtype=dtype,
    )
    attention_mask = torch.ones(batch_size, vl_tokens, device=device, dtype=torch.bool)
    image_mask = torch.zeros(batch_size, vl_tokens, device=device, dtype=torch.bool)
    image_mask[:, : max(1, vl_tokens // 2)] = True
    backbone_output = BatchFeature(
        data={
            "backbone_features": backbone_features,
            "backbone_attention_mask": attention_mask,
            "image_mask": image_mask,
        }
    )
    action_input = BatchFeature(
        data={
            "state": torch.randn(
                batch_size,
                int(args.state_history_length),
                args.state_dim,
                device=device,
                dtype=dtype,
            ),
            "embodiment_id": torch.zeros(batch_size, device=device, dtype=torch.long),
        }
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    latencies: list[float] = []
    with torch.inference_mode():
        for idx in range(args.warmup + args.iters):
            synchronize(device)
            start = time.perf_counter()
            output = head.get_action(backbone_output, action_input)
            synchronize(device)
            elapsed = time.perf_counter() - start
            if idx >= args.warmup:
                latencies.append(elapsed)
        action = output["action_pred"]
        if tuple(action.shape) != (batch_size, args.action_horizon, args.action_dim):
            raise RuntimeError(f"Unexpected action shape: {tuple(action.shape)}")

    summary = summarize_latencies(
        latencies,
        mode="action-head",
        scope="synthetic_backbone_features_plus_g1_spatial_diffusion_head",
        args=args,
        device=device,
        dtype=dtype,
    )
    summary.update(
        {
            "profile_type": "g1_spatial_action_head_diagnostic",
            "preset": args.preset,
            "num_vl_tokens": int(args.num_vl_tokens),
            "num_inference_timesteps": int(args.num_inference_timesteps),
            "action_horizon": int(args.action_horizon),
            "state_dim": int(args.state_dim),
            "state_history_length": int(args.state_history_length),
            "action_dim": int(args.action_dim),
            "condition_dim": int(args.condition_dim),
            "use_alternate_vl_dit": bool(args.use_alternate_vl_dit),
            "note": (
                "This measures the spatial diffusion action head using synthetic backbone tokens. "
                "Use --mode policy with a fine-tuned checkpoint to include processor and VLM backbone latency."
            ),
        }
    )
    return summary


def infer_state_dims(policy: Any, args: argparse.Namespace) -> dict[str, int]:
    if args.state_dims_json:
        return {str(k): int(v) for k, v in json.loads(args.state_dims_json).items()}
    state_keys = list(policy.modality_configs["state"].modality_keys)
    dims = {key: G1_STATE_DIMS[key] for key in state_keys if key in G1_STATE_DIMS}
    if len(dims) == len(state_keys):
        return dims
    norm_params = getattr(policy.processor.state_action_processor, "norm_params", {})
    embodiment_norm = norm_params.get(policy.embodiment_tag.value, {})
    state_norm = embodiment_norm.get("state", {})
    for key in state_keys:
        if key in dims:
            continue
        value = state_norm.get(key, {})
        mean = value.get("mean")
        if mean is not None:
            dims[key] = int(np.asarray(mean).reshape(-1).size)
    missing = [key for key in state_keys if key not in dims]
    if missing:
        raise RuntimeError(
            f"Cannot infer policy-mode state dims for {missing}. Pass --state-dims-json."
        )
    return dims


def infer_state_baseline(policy: Any, key: str, dim: int) -> np.ndarray:
    """Return a valid synthetic state row for policy latency benchmarking."""
    stats = getattr(policy.processor.state_action_processor, "statistics", {})
    tag_stats = stats.get(policy.embodiment_tag.value, {}) if isinstance(stats, dict) else {}
    state_stats = tag_stats.get("state", {}) if isinstance(tag_stats, dict) else {}
    key_stats = state_stats.get(key, {}) if isinstance(state_stats, dict) else {}
    mean = key_stats.get("mean") if isinstance(key_stats, dict) else None
    if mean is not None:
        row = np.asarray(mean, dtype=np.float32).reshape(-1)
        if row.size == dim:
            return row

    row = np.zeros(dim, dtype=np.float32)
    if dim == 9 and "eef" in key:
        # XYZ + first two rows of an identity rotation matrix.
        row[3:] = np.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    return row


def make_policy_observation(policy: Any, args: argparse.Namespace) -> dict[str, Any]:
    batch_size = int(args.batch_size)
    video = {}
    for key in policy.modality_configs["video"].modality_keys:
        horizon = len(policy.modality_configs["video"].delta_indices)
        video[key] = np.zeros(
            (batch_size, horizon, args.image_height, args.image_width, 3),
            dtype=np.uint8,
        )
        video[key][..., 1] = 64
    state_dims = infer_state_dims(policy, args)
    state = {}
    for key in policy.modality_configs["state"].modality_keys:
        horizon = len(policy.modality_configs["state"].delta_indices)
        baseline = infer_state_baseline(policy, key, state_dims[key])
        state[key] = np.tile(baseline.reshape(1, 1, -1), (batch_size, horizon, 1)).astype(
            np.float32,
            copy=False,
        )
    language = {}
    for key in policy.modality_configs["language"].modality_keys:
        horizon = len(policy.modality_configs["language"].delta_indices)
        language[key] = [[args.language for _ in range(horizon)] for _ in range(batch_size)]
    observation = {"video": video, "state": state, "language": language}

    # Previous-chunk-conditioned Spatial v2 checkpoints declare these arrays as
    # action metadata.  The benchmark must exercise the same strict input ABI as
    # deployment instead of silently timing an unconditioned/synthetic shortcut.
    action_config = policy.modality_configs["action"]
    metadata_keys = set(getattr(action_config, "metadata_keys", None) or [])
    previous_key = "g1_spatial_previous_chunk_aligned_action"
    residual_previous_key = "g1_spatial_residual_previous_chunk_aligned_action"
    configured_previous_keys = metadata_keys.intersection(
        {previous_key, residual_previous_key}
    )
    if len(configured_previous_keys) > 1:
        raise RuntimeError("Benchmark modality mixes previous-chunk ABI versions")
    if configured_previous_keys:
        action_horizon = int(getattr(policy.model.config, "action_horizon", 0))
        action_dim = int(getattr(policy.model.config, "max_action_dim", 0))
        if action_horizon != 60 or action_dim <= 0:
            raise RuntimeError(
                "Previous-chunk benchmark expects a 60-row action contract with a "
                f"positive action width; got horizon={action_horizon}, dim={action_dim}"
            )
        residual = residual_previous_key in configured_previous_keys
        previous_horizon = 40 if residual else action_horizon
        conditioned_key = residual_previous_key if residual else previous_key
        mask_key = (
            "g1_spatial_residual_previous_chunk_valid_mask"
            if residual
            else "g1_spatial_previous_chunk_valid_mask"
        )
        available_key = (
            "g1_spatial_residual_previous_chunk_available"
            if residual
            else "g1_spatial_previous_chunk_available"
        )
        valid_mask = np.zeros((batch_size, previous_horizon), dtype=np.float32)
        valid_mask[:, :40] = 1.0
        observation["metadata"] = {
            conditioned_key: np.zeros(
                (batch_size, previous_horizon, action_dim), dtype=np.float32
            ),
            mask_key: valid_mask,
            available_key: np.ones(
                (batch_size, 1), dtype=np.float32
            ),
        }
    return observation


def benchmark_policy_stages(
    policy: Any,
    observation: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    from gr00t.data.types import MessageType
    from gr00t.policy.gr00t_policy import _rec_to_dtype

    stage_names = (
        "input_validation",
        "processor_and_collate",
        "model_prepare_and_h2d",
        "vlm_backbone",
        "action_head_4step",
        "decode_and_output_validation",
    )
    samples = {name: [] for name in stage_names}

    for idx in range(args.warmup + args.iters):
        reset_policy_rng(args)

        start = time.perf_counter()
        if policy.strict:
            policy.check_observation(observation)
        input_validation_s = time.perf_counter() - start

        start = time.perf_counter()
        unbatched_observations = policy._unbatch_observation(observation)
        processed_inputs = []
        states = []
        for obs in unbatched_observations:
            vla_step_data = policy._to_vla_step_data(obs)
            states.append(vla_step_data.states)
            messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
            processed_inputs.append(policy.processor(messages))
        collated_inputs = policy.collate_fn(processed_inputs)
        collated_inputs = _rec_to_dtype(collated_inputs, dtype=torch.bfloat16)
        processor_and_collate_s = time.perf_counter() - start

        synchronize(device)
        start = time.perf_counter()
        backbone_inputs, action_inputs = policy.model.prepare_input(collated_inputs["inputs"])
        synchronize(device)
        model_prepare_and_h2d_s = time.perf_counter() - start

        start = time.perf_counter()
        with torch.inference_mode():
            backbone_outputs = policy.model.backbone(backbone_inputs)
        synchronize(device)
        vlm_backbone_s = time.perf_counter() - start

        start = time.perf_counter()
        with torch.inference_mode():
            model_pred = policy.model.action_head.get_action(
                backbone_outputs, action_inputs, None
            )
        synchronize(device)
        action_head_s = time.perf_counter() - start

        start = time.perf_counter()
        normalized_action = model_pred["action_pred"].float().cpu().numpy()
        batched_states = {
            key: np.stack([state[key] for state in states], axis=0)
            for key in policy.modality_configs["state"].modality_keys
        }
        unnormalized_action = policy.processor.decode_action(
            normalized_action, policy.embodiment_tag, batched_states
        )
        action = {
            key: value.astype(np.float32) for key, value in unnormalized_action.items()
        }
        if policy.strict:
            policy.check_action(action)
        decode_s = time.perf_counter() - start

        if idx >= args.warmup:
            measured = (
                input_validation_s,
                processor_and_collate_s,
                model_prepare_and_h2d_s,
                vlm_backbone_s,
                action_head_s,
                decode_s,
            )
            for name, elapsed in zip(stage_names, measured, strict=True):
                samples[name].append(elapsed)

    mean_total = sum(float(np.mean(values)) for values in samples.values())
    return {
        "scope": "manual_decomposition_of_Gr00tPolicy.get_action",
        "mean_total_s": mean_total,
        "stages": {
            name: {
                "mean_s": float(np.mean(values)),
                "p50_s": float(np.quantile(values, 0.50)),
                "p95_s": float(np.quantile(values, 0.95)),
                "p99_s": float(np.quantile(values, 0.99)),
                "max_s": float(np.max(values)),
                "mean_share": float(np.mean(values) / mean_total),
            }
            for name, values in samples.items()
        },
    }


def benchmark_policy(args: argparse.Namespace) -> dict[str, Any]:
    if not args.model_path:
        raise ValueError("--model-path is required for --mode policy")
    if args.backbone_init_config_model:
        os.environ["GROOT_BACKBONE_INIT_CONFIG_MODEL"] = args.backbone_init_config_model
    add_repo_to_path()
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    resolved_model_path, hf_repo_id = resolve_policy_model_path(args)
    policy = Gr00tPolicy(
        embodiment_tag=args.embodiment_tag,
        model_path=resolved_model_path,
        device=str(device),
        strict=bool(args.strict),
    )
    # Keep policy-mode timings aligned with the requested diffusion setting.
    # Previously this argument only affected the synthetic action-head mode,
    # while a loaded checkpoint silently kept its serialized timestep count.
    policy.model.action_head.num_inference_timesteps = int(args.num_inference_timesteps)
    observation = make_policy_observation(policy, args)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    latencies: list[float] = []
    for idx in range(args.warmup + args.iters):
        reset_policy_rng(args)
        synchronize(device)
        start = time.perf_counter()
        action, _ = policy.get_action(observation)
        synchronize(device)
        elapsed = time.perf_counter() - start
        if idx >= args.warmup:
            latencies.append(elapsed)
    if not action:
        raise RuntimeError("Policy returned an empty action dict.")

    dtype = select_dtype(device, args.dtype)
    summary = summarize_latencies(
        latencies,
        mode="policy",
        scope="Gr00tPolicy.get_action_processor_plus_vlm_backbone_plus_action_head_decode",
        args=args,
        device=device,
        dtype=dtype,
    )
    if args.receding_v2:
        attach_receding_v2_cadence(summary)
    else:
        attach_policy_e2e_cadence(summary)
    if args.receding_v2:
        model_config = getattr(policy.model, "config", None)
        if not bool(getattr(model_config, "use_g1_spatial_receding_v2_head", False)):
            raise ValueError("--receding-v2 loaded a non-v2 checkpoint")
        expected = {
            "future_heading_xy_world_z_key_pos": (int(args.batch_size), 60, 18),
            "future_heading_key_rot": (int(args.batch_size), 60, 24),
            "extra_control_target": (int(args.batch_size), 60, 20),
        }
        actual = {key: tuple(np.asarray(value).shape) for key, value in action.items()}
        if actual != expected:
            raise ValueError(f"Spatial v2 policy output is {actual}; expected {expected}")
    summary.update(
        {
            "model_path": str(args.model_path),
            "resolved_model_path": resolved_model_path,
            "hf_repo_id": hf_repo_id,
            "embodiment_tag": str(args.embodiment_tag),
            "image_height": int(args.image_height),
            "image_width": int(args.image_width),
            "action_keys": sorted(action.keys()),
            "strict": bool(args.strict),
            "backbone_init_config_model": args.backbone_init_config_model,
            "reset_policy_seed_each_iter": bool(args.reset_policy_seed_each_iter),
        }
    )
    if args.stage_breakdown:
        summary["stage_breakdown"] = benchmark_policy_stages(
            policy, observation, args, device
        )
    return summary


def main() -> None:
    args = parse_args()
    if args.iters <= 0:
        raise ValueError("--iters must be positive")
    summary = benchmark_policy(args) if args.mode == "policy" else benchmark_action_head(args)
    write_summary(summary, args.output_json)


if __name__ == "__main__":
    main()
