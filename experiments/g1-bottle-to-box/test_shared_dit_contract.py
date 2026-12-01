"""One head class/seed/weight ABI, strict pretrained loading and mono input."""

import copy
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from g1_reference_spatial.head_factory import create_shared_action_head
from g1_reference_spatial.native import load_shared_action_head
from g1_reference_spatial.native_heads import Pi05SpatialHead, Psi0SpatialHead
from g1_reference_spatial.native_io import NativeProcessor
from g1_reference_spatial.rtc_shared.reference import ReferenceSpatialActionHead
from test_native_rtc import tiny_config


def test_three_backbones_use_identical_head_class_parameters_and_cpu_seed():
    assert Psi0SpatialHead is Pi05SpatialHead is ReferenceSpatialActionHead
    cfg = tiny_config("pi05")
    state = torch.get_rng_state().clone()
    a = create_shared_action_head(cfg)
    assert torch.equal(torch.get_rng_state(), state)
    other = copy.deepcopy(cfg)
    other.backbone_kind = "pi05"
    b = create_shared_action_head(other)
    # GR00T's public module reexports this exact class/factory too.
    c = create_shared_action_head(copy.deepcopy(cfg))
    assert type(a) is type(b) is type(c)
    assert type(a.model).__name__ == "AlternateVLDiT"
    assert a.state_dict().keys() == b.state_dict().keys() == c.state_dict().keys()
    for name, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[name], rtol=0, atol=0)
        torch.testing.assert_close(value, c.state_dict()[name], rtol=0, atol=0)


def test_shared_gr00t_head_load_is_exact_and_incomplete_trunk_is_rejected(tmp_path):
    cfg = tiny_config("pi05")
    head = create_shared_action_head(cfg)
    weights = {
        "action_head." + name: value.clone().contiguous()
        for name, value in head.state_dict().items()
    }
    save_file(weights, tmp_path / "model.safetensors")
    other = create_shared_action_head(cfg)
    with torch.no_grad():
        for value in other.parameters():
            value.add_(1)
    receipt = load_shared_action_head(other, tmp_path)
    assert receipt["missing_trunk_tensors"] == [] and receipt["new_spatial_tensors"] == []
    for name, value in head.state_dict().items():
        torch.testing.assert_close(value, other.state_dict()[name], rtol=0, atol=0)
    key = next(name for name in weights if name.startswith("action_head.model."))
    weights.pop(key)
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="not fully loaded"):
        load_shared_action_head(other, tmp_path)


@pytest.mark.parametrize("views", [1, 2])
def test_pi05_external320_views_are_processed_internally_without_dropping_embodiment(views):
    class Tokenizer:
        def encode(self, text, **kwargs):
            return [1, 2, 3]

    processor = NativeProcessor.__new__(NativeProcessor)
    processor.kind = "pi05"
    processor.max_length = 128
    processor.tokenizer = Tokenizer()
    images = np.zeros((3, views, 320, 320, 3), np.uint8)
    source = dict(
        native_content=dict(
            images=images,
            language="put bottle in bin",
            relative_times=np.tile(np.array([-0.6, -0.3, 0.0])[:, None], (1, views)),
        ),
        embodiment_id=np.int64(31),
    )
    batch = processor.collate([source])["inputs"]
    assert batch["vlm_inputs"]["images"].shape == (1, 3 * views, 3, 224, 224)
    assert batch["embodiment_id"].item() == 31
    assert images.shape == (3, views, 320, 320, 3)


def test_published_profile_has_no_competing_temporal_or_native_decoder_objective():
    cfg = json.loads(files("g1_reference_spatial").joinpath("rtc_native_config.json").read_text())
    assert cfg["g1_spatial_rotation_relative_loss_weight"] == 0
    assert cfg["g1_spatial_physics_loss_weight"] == 0
    assert cfg["g1_spatial_quat_smooth_loss_weight"] == 0
    assert not any(k.startswith("g1_spatial_consistency_") for k in cfg)
    assert cfg["g1_shared_action_head_architecture"] == "gr00t_spatial_dit_v1"
    assert cfg["g1_spatial_unified_temporal_max_total_fraction"] == 0.2
    assert cfg["max_num_embodiments"] == 32
    assert cfg["input_embedding_dim"] == 1536
    assert cfg["diffusion_model_cfg"]["num_layers"] == 32


def test_loss_only_resume_migration_preserves_architecture():
    from types import SimpleNamespace

    from g1_reference_spatial.trajectory_supervision import LOSS_RECIPE, configure_supervision

    config = SimpleNamespace(
        action_horizon=45, hidden_size=1536, g1_spatial_consistency_position_loss_weight=9.0
    )
    receipt = configure_supervision(config)
    assert receipt["recipe"] == LOSS_RECIPE
    assert config.action_horizon == 45 and config.hidden_size == 1536
    assert config.g1_spatial_consistency_position_loss_weight == 0
    assert config.g1_spatial_cross_query_consistency is False
    assert config.g1_spatial_temporal_position_velocity_loss_weight > 0


def test_gr00t_legacy_config_initializes_new_common_head_without_new_seed_fields():
    from types import SimpleNamespace

    from g1_reference_spatial.dataset import initialize_camera_spatial

    cfg = tiny_config("pi05")
    model = SimpleNamespace(config=cfg, action_head=create_shared_action_head(cfg))
    delattr(cfg, "g1_shared_action_head_seed")
    delattr(cfg, "g1_shared_action_head_architecture")
    receipt = initialize_camera_spatial(
        model, calibration_sha256="cal", normalization_sha256="norm"
    )
    assert receipt["copied_compatible_tensors"] > 0
    assert type(model.action_head) is ReferenceSpatialActionHead
    assert cfg.g1_shared_action_head_seed == 42
    assert cfg.g1_reference_spatial_calibration_sha256 == "cal"
    assert cfg.g1_spatial_cross_query_consistency is False
