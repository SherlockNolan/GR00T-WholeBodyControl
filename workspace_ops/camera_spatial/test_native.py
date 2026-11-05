"""Real tiny native decoders: gradients, previous conditioning and exact checkpoint reload."""

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import PaliGemmaConfig

from g1_camera_spatial.native import CameraNativeConfig, CameraNativeModel
from g1_camera_spatial.native_io import load_subset
from g1_camera_spatial.resize import resize_pi05
from g1_camera_spatial.transport import MsgSerializer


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
    head = dict(width=32, spatial_width=32, layers=2, heads=4, head_dim=8)
    if kind == "pi05":
        head["expert_config"] = dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=256,
            hidden_act="gelu_pytorch_tanh",
        )
    return CameraNativeConfig(
        backbone_kind=kind,
        vlm_config=native,
        native_head_config=head,
        g1_camera_spatial_calibration_sha256="a" * 64,
        g1_camera_spatial_normalization_sha256="b" * 64,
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
    state = torch.zeros(1, 3, 85)
    state[..., 38:62] = torch.tensor([0.0, 0.0, 0.0, 1.0] * 6)
    action = torch.randn(1, 45, 62) * 0.01
    action[..., 18:42] = torch.tensor([0.0, 0.0, 0.0, 1.0] * 6)
    return dict(
        vlm_inputs=vlm,
        state=state,
        state_valid=torch.ones(1, 3, dtype=torch.bool),
        action=action,
        action_mask=torch.ones_like(action),
        embodiment_id=torch.zeros(1, dtype=torch.long),
        camera_previous=action[:, :30].clone(),
        camera_previous_reference=action[:, :30].clone(),
        camera_previous_valid=torch.ones(1, 30),
        camera_previous_source=torch.tensor([3]),
        camera_action_offset=torch.zeros(1, 62),
        camera_action_scale=torch.ones(1, 62),
        camera_feedback_requested=torch.zeros(1),
    )


@pytest.mark.parametrize("kind", ["psi0", "pi05"])
def test_native_forward_backward_checkpoint(kind, tmp_path):
    import transformers

    required = "4.57." if kind == "psi0" else "4.53."
    if not transformers.__version__.startswith(required):
        pytest.skip(f"{kind} native tests require its isolated Transformers{required} environment")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = CameraNativeModel(tiny_config(kind))
    model.repair_rotary()
    model.finalize_trainable()
    model.train()
    assert not model.vlm.training
    if kind == "pi05":
        from g1_camera_spatial.native_io import _language

        assert _language(model.vlm).__class__.__module__ == "g1_camera_spatial.native_gemma_decoder"
    data = batch(kind)
    encoded_lengths = []
    hook = model.action_head.action_encoder.register_forward_hook(
        lambda module, args, result: encoded_lengths.append(args[0].shape[1])
    )
    out = model(inputs=data)
    hook.remove()
    assert encoded_lengths == [30, 45]
    assert not hasattr(model.action_head, "previous_encoder")
    loss = out["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None for p in model.vlm.parameters())
    trunk = (
        model.action_head.native.transformer_blocks
        if kind == "psi0"
        else model.action_head.expert.layers
    )
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in trunk.parameters())
    assert (
        model.action_head.previous_segment.grad is not None
        and model.action_head.previous_segment.grad.abs().sum() > 0
    )
    assert model.action_head.state_encoder.frame_projector[1].weight.grad.abs().sum() > 0
    assert float(out["loss_metrics"]["metric/temporal/fraction"]) <= 0.150001
    model.eval()
    torch.manual_seed(91)
    expected = model.get_action(data)["action_pred"]
    assert expected.shape == (1, 45, 62) and torch.isfinite(expected).all()
    # Changing the condition must affect the real native network, not just logging.
    changed = {
        **data,
        "camera_previous": data["camera_previous"]
        + torch.cat((torch.ones(1, 30, 18) * 0.1, torch.zeros(1, 30, 44)), -1),
    }
    torch.manual_seed(91)
    different = model.get_action(changed)["action_pred"]
    assert not torch.equal(different, expected)
    model.save_pretrained(tmp_path / "checkpoint", max_shard_size="10MB")
    restored = CameraNativeModel.from_pretrained(
        tmp_path / "checkpoint", local_files_only=True
    ).eval()
    restored.repair_rotary()
    assert not hasattr(restored.action_head, "previous_encoder")
    assert restored.action_head.action_encoder is (
        restored.action_head.native.action_proj_in
        if kind == "psi0"
        else restored.action_head.action_in_proj
    )
    torch.manual_seed(91)
    actual = restored.get_action(data)["action_pred"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    if kind == "pi05":
        bb = restored.backbone(data)
        cache = bb["prefix_key_values"]
        before = cache.get_seq_length()
        x = restored._head_input(data)
        restored.action_head.get_action(bb, x)
        assert cache.get_seq_length() == before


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


def test_wrong_camera_contract_is_rejected():
    wrong = dict(CameraNativeConfig().g1_camera_spatial_contract)
    wrong["replan_period"] = 0.4
    with pytest.raises(ValueError, match="Incompatible"):
        CameraNativeConfig(g1_camera_spatial_contract=wrong)
    with pytest.raises(ValueError, match="Incompatible"):
        CameraNativeConfig(max_state_dim=78)


def test_pi05_native_image_scaling_and_precision():
    import math

    import transformers

    if not transformers.__version__.startswith("4.53."):
        pytest.skip("Pi0.5 native environment")
    torch.set_num_threads(2)
    model = CameraNativeModel(tiny_config("pi05")).eval()
    image = batch("pi05")["vlm_inputs"]["images"].flatten(0, 1)
    pali = model.vlm.model
    with torch.no_grad():
        expected = pali.multi_modal_projector(pali.vision_tower(image).last_hidden_state)
        actual = model.native_image_features(image)
        hf = pali.get_image_features(image)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(hf, actual / math.sqrt(32), atol=1e-6, rtol=1e-6)
    assert not torch.allclose(hf, actual)
    model.apply_native_precision()
    assert pali.vision_tower.vision_model.embeddings.patch_embedding.weight.dtype == torch.float32
    assert pali.multi_modal_projector.linear.weight.dtype == torch.bfloat16


def test_psi0_backbone_matches_native_hidden_recorder():
    torch.manual_seed(23)
    model = CameraNativeModel(tiny_config("psi0")).eval()
    inputs = batch("psi0")
    with torch.no_grad():
        native = model.vlm(
            **inputs["vlm_inputs"],
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
            logits_to_keep=torch.empty(0, dtype=torch.long),
        ).hidden_states[-1]
        actual = model.backbone(inputs)["backbone_features"]
    torch.testing.assert_close(actual, native.float(), rtol=0, atol=0)
