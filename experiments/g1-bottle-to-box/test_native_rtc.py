# ruff: noqa: E402
"""Actual native VLM + identical GR00T Spatial DiT, backward and save/reload."""

import sys
from pathlib import Path

import pytest
import torch

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
from g1_reference_spatial.native import CameraNativeConfig, CameraNativeModel


def tiny_config(kind):
    if kind == "psi0":
        from transformers import Qwen3VLConfig

        vlm = Qwen3VLConfig(
            text_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                vocab_size=256,
                rope_scaling=dict(rope_type="default", mrope_section=[1, 1, 2]),
            ),
            vision_config=dict(
                hidden_size=32,
                out_hidden_size=32,
                depth=1,
                num_heads=4,
                intermediate_size=64,
                patch_size=16,
                spatial_merge_size=2,
                temporal_patch_size=2,
                deepstack_visual_indexes=[],
                num_position_embeddings=16,
            ),
            image_token_id=250,
            video_token_id=251,
            vision_start_token_id=252,
            vision_end_token_id=253,
        ).to_dict()
    else:
        from transformers import PaliGemmaConfig

        vlm = PaliGemmaConfig(
            text_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=1,
                head_dim=8,
                vocab_size=256,
                use_adarms=False,
                adarms_cond_dim=None,
            ),
            vision_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                image_size=224,
                patch_size=112,
                projection_dim=32,
            ),
            projection_dim=32,
            hidden_size=32,
            image_token_index=255,
            vocab_size=256,
        ).to_dict()
    return CameraNativeConfig(
        backbone_kind=kind,
        vlm_config=vlm,
        hidden_size=32,
        input_embedding_dim=32,
        backbone_embedding_dim=32,
        max_num_embodiments=32,
        use_alternate_vl_dit=True,
        attend_text_every_n_blocks=2,
        diffusion_model_cfg=dict(
            num_attention_heads=4,
            attention_head_dim=8,
            output_dim=32,
            num_layers=2,
            dropout=0.0,
            final_dropout=False,
            interleave_self_attention=True,
            norm_type="ada_norm",
        ),
        vl_self_attention_cfg={"num_layers": 0},
        g1_reference_spatial_calibration_sha256="a" * 64,
        g1_reference_spatial_normalization_sha256="b" * 64,
        attn_dropout=0.0,
        state_dropout_prob=0.0,
    )


def batch(kind):
    if kind == "psi0":
        ids = torch.tensor([[252, 250, 253] * 6 + [5, 6]])
        vlm = dict(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            pixel_values=torch.randn(24, 1536),
            image_grid_thw=torch.tensor([[1, 2, 2]] * 6),
        )
    else:
        vlm = dict(
            input_ids=torch.tensor([[1, 2, 3, 0]]),
            attention_mask=torch.tensor([[1, 1, 1, 0]]),
            images=torch.randn(1, 6, 3, 224, 224),
        )
    state = torch.zeros(1, 10, 62)
    state[..., 38:62] = torch.tensor([0.0, 0.0, 0.0, 1.0] * 6)
    a = torch.randn(1, 45, 62) * 0.01
    a[..., 18:42] = torch.tensor([0.0, 0.0, 0.0, 1.0] * 6)
    return dict(
        vlm_inputs=vlm,
        state=state,
        state_valid=torch.ones(1, 10, dtype=torch.bool),
        action=a,
        action_mask=torch.ones_like(a),
        embodiment_id=torch.full((1,), 31, dtype=torch.long),
        camera_previous=a[:, :30].clone(),
        camera_previous_valid=torch.ones(1, 30),
        camera_previous_source=torch.tensor([0]),
        camera_action_offset=torch.zeros(1, 62),
        camera_action_scale=torch.ones(1, 62),
        camera_anchor_position=torch.zeros(1, 3),
        camera_anchor_quaternion=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
    )


@pytest.mark.parametrize("kind", ["psi0", "pi05"])
def test_native_rtc_full_forward_backward_and_exact_reload(kind, tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(72)
    model = CameraNativeModel(tiny_config(kind))
    model.finalize_trainable()
    model.action_head._g1_spatial_trainer_global_step = 9000
    x = batch(kind)
    assert type(model.action_head.model).__name__ == "AlternateVLDiT"
    assert model.action_head.config.max_num_embodiments == 32
    calls = []

    def hook(m, args, kw):
        calls.append(kw["hidden_states"].shape[1])
        assert kw["timestep"].shape == (1, 55)

    handle = model.action_head.model.register_forward_pre_hook(hook, with_kwargs=True)
    out = model(x)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert calls == [55] and all(p.grad is None for p in model.vlm.parameters())
    trunk = model.action_head.model
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trunk.parameters())
    assert out["loss_metrics"]["metric/rtc/prefix_steps_mean"] == 15
    # All four inference forwards preserve the actual previous prefix, without GT.
    model.eval()
    infer = {
        k: v for k, v in x.items() if k not in ["action", "action_mask", "camera_previous_source"]
    }
    torch.manual_seed(11)
    pred = model.get_action(infer).action_pred
    torch.testing.assert_close(pred[:, :15], x["camera_previous"][:, :15], atol=1e-6, rtol=0)
    assert len(calls) == 5
    assert pred.shape == (1, 45, 62) and torch.isfinite(pred).all()
    torch.testing.assert_close(
        pred[..., 18:42].reshape(1, 45, 6, 4).norm(dim=-1), torch.ones(1, 45, 6), atol=1e-5, rtol=0
    )
    handle.remove()
    path = tmp_path / kind
    model.save_pretrained(path, safe_serialization=True)
    other = CameraNativeModel.from_pretrained(path, local_files_only=True)
    other.eval()
    torch.manual_seed(11)
    again = other.get_action(infer).action_pred
    torch.testing.assert_close(pred, again, atol=1e-6, rtol=0)
    assert not any(
        "previous_segment" in k or "g1_spatial_previous_chunk_encoder" in k
        for k in other.state_dict()
    )
    assert type(other.action_head.model).__name__ == "AlternateVLDiT"
    assert not any(
        "gemma_expert" in k or ".native.transformer_blocks" in k for k in other.state_dict()
    )


@pytest.mark.parametrize("kind", ["psi0", "pi05"])
def test_no_GT_prefix_loss_and_native_legacy_ABI_rejected(kind):
    cfg = tiny_config(kind)
    with pytest.raises(ValueError):
        CameraNativeConfig(
            backbone_kind=kind,
            vlm_config=cfg.vlm_config,
            max_state_dim=85,
        )
    torch.manual_seed(7)
    model = CameraNativeModel(cfg)
    model.train()
    model.action_head._g1_spatial_trainer_global_step = 10000
    x = batch(kind)
    torch.manual_seed(22)
    before = model(x)["loss"]
    x["action"][:, :15, :18] += 10
    x["action"][:, :15, 42:] += 4
    torch.manual_seed(22)
    after = model(x)["loss"]
    torch.testing.assert_close(before, after)


@pytest.mark.parametrize("kind", ["psi0", "pi05"])
def test_query_pair_native_gradient_and_budget(kind):
    torch.set_num_threads(1)
    model = CameraNativeModel(tiny_config(kind))
    model.finalize_trainable()
    model.train()
    model.action_head._g1_spatial_trainer_global_step = 9000
    x = batch(kind)
    for key, value in list(x.items()):
        if key == "vlm_inputs":
            x[key] = {k: torch.cat([v, v], dim=0) for k, v in value.items()}
        else:
            x[key] = torch.cat([value, value], dim=0)
    x["camera_previous_source"] = torch.tensor([0, 3])
    x["camera_previous"][0, :, :18] += 0.015
    x["g1_spatial_consistency_pair_count"] = torch.tensor(1)
    x["g1_spatial_trajectory_origin_time_s"] = torch.tensor([1.0, 1.3])
    x["camera_sample_weight"] = torch.ones(2)
    result = model(x)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert all(p.grad is None for p in model.vlm.parameters())
    assert result["loss_metrics"]["metric/temporal/cross_query_enabled"] == 0
    assert not any(k.startswith("loss/consistency/") for k in result["loss_metrics"])
    assert result["loss_metrics"]["metric/temporal/fraction"] <= 0.2
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.action_head.parameters()
    )


def test_pi05_adarms_batch_condition_equals_tokenwise_condition():
    from g1_reference_spatial.native_gemma_decoder import GemmaRMSNorm

    layer = GemmaRMSNorm(8, eps=1e-6, cond_dim=8)
    x = torch.randn(2, 7, 8)
    cond = torch.randn(2, 8)
    a = layer(x, cond)
    b = layer(x, cond[:, None, :].expand(-1, 7, -1))
    torch.testing.assert_close(a[0], b[0])
    torch.testing.assert_close(a[1].expand(-1, 7, -1), b[1])
