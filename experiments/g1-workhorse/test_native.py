"""CPU adapters: real tiny native VLMs, real DiT, and saved HF checkpoints."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import PaliGemmaConfig

from g1_workhorse.native import NativeWorkhorseModel, WorkhorseConfig, load_subset
from g1_workhorse.resize import resize_pi05
from g1_workhorse.transport import MsgSerializer


def tiny_config(kind):
    if kind == "psi0":
        from transformers import Qwen3VLConfig

        native = Qwen3VLConfig(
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
        native = PaliGemmaConfig(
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
    head = json.loads((Path(__file__).parent / "head_config.json").read_text())
    head.update(
        hidden_size=32,
        input_embedding_dim=32,
        backbone_embedding_dim=32,
        max_num_embodiments=1,
        g1_workhorse_calibration_sha256="a" * 64,
        g1_workhorse_normalization_sha256="b" * 64,
    )
    head["diffusion_model_cfg"].update(
        num_layers=2,
        num_attention_heads=4,
        attention_head_dim=8,
        dropout=0.0,
        final_dropout=False,
        output_dim=32,
    )
    return WorkhorseConfig(backbone_kind=kind, vlm_config=native, head_config=head)


def batch(kind):
    if kind == "psi0":
        ids = torch.tensor([[252, 250, 253] * 8 + [5, 6]])
        vlm = dict(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            pixel_values=torch.randn(32, 1536),
            image_grid_thw=torch.tensor([[1, 2, 2]] * 8),
        )
    else:
        vlm = dict(
            input_ids=torch.tensor([[1, 2, 3, 0]]),
            attention_mask=torch.tensor([[1, 1, 1, 0]]),
            images=torch.randn(1, 8, 3, 224, 224),
        )
    return dict(
        vlm_inputs=vlm,
        state=torch.zeros(1, 13, 78),
        state_valid=torch.ones(1, 13, dtype=torch.bool),
        action=torch.randn(1, 45, 74),
        action_mask=torch.ones(1, 45, 74),
        embodiment_id=torch.zeros(1, dtype=torch.long),
    )


@pytest.mark.parametrize("kind", ["psi0", "pi05"])
def test_native_forward_backward_and_checkpoint(kind, tmp_path):
    torch.set_num_threads(2)
    model = NativeWorkhorseModel(tiny_config(kind))
    model.repair_rotary()
    model.train()
    assert not model.vlm.training
    data = batch(kind)
    loss = model(inputs=data)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in model.vlm.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.action_head.parameters()
    )
    model.eval()
    noise = torch.randn(1, 45, 74)
    expected = model.get_action(data, {"initial_noise": noise})["action_pred"]
    # Both the unsharded HF save and the real native backbone must survive reload.
    model.save_pretrained(tmp_path / "checkpoint", max_shard_size="10MB")
    restored = NativeWorkhorseModel.from_pretrained(
        tmp_path / "checkpoint", local_files_only=True
    ).eval()
    restored.repair_rotary()
    actual = restored.get_action(data, {"initial_noise": noise})["action_pred"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    prior = torch.randn_like(noise)
    data.update(workhorse_rtc_prior=prior, workhorse_rtc_weights=torch.ones(1, 45))
    torch.testing.assert_close(restored.get_action(data)["action_pred"], prior, atol=0, rtol=0)


def test_missing_or_wrong_native_weights_are_rejected(tmp_path):
    layer = torch.nn.Linear(3, 4)
    save_file(
        {"vlm_model.weight": layer.weight.detach().clone()}, str(tmp_path / "partial.safetensors")
    )
    with pytest.raises(ValueError, match="Incomplete"):
        load_subset(layer, tmp_path / "partial.safetensors", ("vlm_model.",))
    save_file(
        {"vlm_model.weight": torch.ones(2, 3), "vlm_model.bias": torch.ones(4)},
        str(tmp_path / "bad.safetensors"),
    )
    with pytest.raises(ValueError, match="shape"):
        load_subset(layer, tmp_path / "bad.safetensors", ("vlm_model.",))


def test_pi05_resize_and_safe_wire():
    image = torch.zeros(2, 3, 320, 320, dtype=torch.uint8)
    image[1].fill_(255)
    resized = resize_pi05(image)
    assert resized.shape == (2, 3, 224, 224)
    assert (resized[0] == -1).all() and (resized[1] == 1).all()
    value = dict(image=np.arange(24, dtype=np.float32).reshape(2, 3, 4), t0=0.3)
    decoded = MsgSerializer.from_bytes(MsgSerializer.to_bytes(value))
    np.testing.assert_array_equal(decoded["image"], value["image"])
    with pytest.raises((ValueError, TypeError)):
        MsgSerializer.to_bytes(np.array([object()], dtype=object))
