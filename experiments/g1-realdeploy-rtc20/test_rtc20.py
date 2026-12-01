"""Regression tests for RTC20; uses real tiny DiT/head when dependencies exist."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import pytest
import torch


ROOT = Path(__file__).resolve().parent
REPO = Path(os.environ.get("RTC_REPO", str(Path(__file__).resolve().parents[2])))
sys.path.insert(0, str(REPO))
# Avoid importing unrelated backbone registry/pipelines in CPU unit tests.
package = types.ModuleType("gr00t.model")
package.__path__ = [str(REPO / "gr00t/model")]
sys.modules.setdefault("gr00t.model", package)
from gr00t.model.modules.embodiment_conditioned_mlp import (  # noqa: E402
    MultiEmbodimentActionEncoder,
)
from gr00t.model.modules.g1_spatial_rtc import (  # noqa: E402
    clamp_rtc_prefix,
    prepare_rtc_prefix,
    rtc_suffix_loss_mask,
    rtc_token_timesteps,
)


def previous(batch=2):
    x = torch.randn(batch, 40, 62)
    q = x[..., 18:42].reshape(batch, 40, 6, 4)
    x[..., 18:42] = (q / q.norm(dim=-1, keepdim=True)).reshape(batch, 40, 24)
    return dict(previous=x, valid=torch.ones(batch, 40))


def test_selects_first20_of_aligned_previous_not_tail():
    p = previous()
    prefix, mask = prepare_rtc_prefix(p)
    torch.testing.assert_close(prefix[:, :20], p["previous"][:, :20])
    assert mask[:, :20].all() and not mask[:, 20:].any()


def test_bootstrap_missing_or_holey_prefix_never_invents_actions():
    p = previous()
    p["valid"][0] = 0
    p["valid"][1, 7] = 0
    _, mask = prepare_rtc_prefix(p)
    assert mask.sum(dim=1).tolist() == [0, 7]


def test_known_prefix_is_detached_and_suffix_retains_gradient():
    p = previous()
    p["previous"].requires_grad_()
    prefix, mask = prepare_rtc_prefix(p)
    x = torch.randn(2, 60, 62, requires_grad=True)
    y = clamp_rtc_prefix(x, prefix, mask)
    y.sum().backward()
    assert p["previous"].grad is None
    assert not x.grad[:, :20].any()
    assert (x.grad[:, 20:] == 1).all()


def test_loss_masks_all62_channels_without_mutating_source():
    prefix, mask = prepare_rtc_prefix(previous())
    original = torch.ones_like(prefix)
    loss_mask = rtc_suffix_loss_mask(original, mask)
    assert not loss_mask[:, :20].any()
    assert loss_mask[:, 20:].all() and original.all()


def test_clean_per_token_time_and_legacy_encoder_equivalence():
    _, mask = prepare_rtc_prefix(previous())
    t = torch.tensor([100, 450])
    times = rtc_token_timesteps(t, mask, 1000)
    assert (times[:, :20] == 1000).all()
    assert (times[:, 20:] == t[:, None]).all()
    full = rtc_token_timesteps(t, mask, 1000, state_tokens=1)
    assert full.shape == (2, 61) and (full[:, :1] == 1000).all()
    encoder = MultiEmbodimentActionEncoder(62, 16, 2)
    x = torch.randn(2, 60, 62)
    ids = torch.tensor([0, 1])
    torch.testing.assert_close(encoder(x, t, ids), encoder(x, t[:, None].expand(2, 60), ids))


@pytest.mark.parametrize("failure", ["nan", "zero_quat", "scaled_quat", "wrong_shape"])
def test_invalid_prefix_fails_closed(failure):
    p = previous()
    if failure == "nan":
        p["previous"][0, 0, 0] = float("nan")
    elif failure == "zero_quat":
        p["previous"][0, 0, 18:42] = 0
    elif failure == "scaled_quat":
        p["previous"][0, 0, 18:42] *= 2
    else:
        p["previous"] = p["previous"][:, :20]
    with pytest.raises((ValueError, FloatingPointError)):
        prepare_rtc_prefix(p)


def tiny_head(rtc=True, alternate=False, prefix_source="demonstration"):
    pytest.importorskip("diffusers")
    from transformers.feature_extraction_utils import BatchFeature

    path = REPO / "gr00t/model/gr00t_n1d7/gr00t_n1d7.py"
    # On local CPU use staged state27 model, not the historical main checkout.
    if (ROOT / "training_patch" / path.relative_to(REPO)).exists():
        path = ROOT / "training_patch" / path.relative_to(REPO)
    spec = importlib.util.spec_from_file_location("rtc20_model_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config_path = Path(os.environ.get("RTC_BASE_CONFIG", str(ROOT / "verified_model_config.json")))
    cfg = json.loads(config_path.read_text())
    cfg.update(
        hidden_size=32,
        input_embedding_dim=32,
        backbone_embedding_dim=32,
        max_num_embodiments=2,
        use_alternate_vl_dit=alternate,
        attend_text_every_n_blocks=2,
        vl_self_attention_cfg={"num_layers": 0},
        num_inference_timesteps=3,
        g1_spatial_rtc_enabled=rtc,
        g1_spatial_rtc_prefix_steps=20,
        g1_spatial_rtc_training_prefix_source=prefix_source,
    )
    cfg["diffusion_model_cfg"].update(
        num_attention_heads=2,
        attention_head_dim=16,
        output_dim=32,
        num_layers=2,
        dropout=0.0,
        final_dropout=False,
    )
    head = module.Gr00tN1d7ActionHead(types.SimpleNamespace(**cfg))
    data = previous()
    actions = torch.randn(2, 60, 62)
    q = actions[..., 18:42].reshape(2, 60, 6, 4)
    actions[..., 18:42] = (q / q.norm(dim=-1, keepdim=True)).reshape(2, 60, 24)
    state = torch.zeros(2, 1, 27)
    state[..., 26] = 1
    inp = BatchFeature(
        data=dict(
            state=state,
            action=actions,
            action_mask=torch.ones_like(actions),
            embodiment_id=torch.zeros(2, dtype=torch.long),
            g1_spatial_action_target=actions.clone(),
            g1_spatial_action_offset=torch.zeros(2, 62),
            g1_spatial_action_scale=torch.ones(2, 62),
            g1_spatial_previous_chunk_aligned_action=data["previous"],
            g1_spatial_previous_chunk_valid_mask=data["valid"],
            g1_spatial_previous_chunk_available=torch.ones(2, 1),
        )
    )
    backbone = BatchFeature(
        data=dict(
            backbone_features=torch.randn(2, 6, 32),
            backbone_attention_mask=torch.ones(2, 6, dtype=torch.bool),
            image_mask=torch.tensor([[True, True, True, False, False, False]] * 2),
        )
    )
    return head, inp, backbone


@pytest.mark.parametrize("alternate", [False, True])
def test_real_head_train_gradients_all_losses_suffix_only_and_no_extra40(alternate):
    head, inp, backbone = tiny_head(alternate=alternate)
    head.train()
    captured = []
    handle = head.model.register_forward_pre_hook(
        lambda _, args, kwargs: captured.append(kwargs), with_kwargs=True
    )
    output = head(backbone, inp)
    handle.remove()
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert captured[0]["hidden_states"].shape[1] == 61  # 1 state +60 action; NOT101
    assert captured[0]["timestep"].shape == (2, 61)
    assert head.action_encoder.W1.W.grad is not None
    assert torch.isfinite(head.action_encoder.W1.W.grad).all()
    assert head.g1_spatial_previous_chunk_segment_embedding.grad is None
    metrics = output["loss_metrics"]
    assert metrics["metric/rtc/prefix_steps_mean"] == 20
    assert metrics["metric/rtc/supervised_steps_mean"] == 40
    assert inp.action_mask.all()


def test_real_head_inference_prefix_fixed_every_step_and_suffix_not_frozen():
    head, inp, backbone = tiny_head()
    head.eval()
    del inp["action"]
    captured = []
    handle = head.action_encoder.register_forward_pre_hook(
        lambda _, args: captured.append((args[0].clone(), args[1].clone()))
    )
    output = head.get_action(backbone, inp)
    handle.remove()
    assert len(captured) == 3
    expected = inp.g1_spatial_previous_chunk_aligned_action[:, :20]
    for trajectory, times in captured:
        torch.testing.assert_close(trajectory[:, :20], expected)
        assert (times[:, :20] == head.num_timestep_buckets).all()
    torch.testing.assert_close(output.action_pred[:, :20, :18], expected[..., :18])
    torch.testing.assert_close(output.action_pred[:, :20, 42:], expected[..., 42:])
    actual_q = output.action_pred[:, :20, 18:42].reshape(2, 20, 6, 4)
    expected_q = expected[..., 18:42].reshape(2, 20, 6, 4)
    torch.testing.assert_close(
        (actual_q * expected_q).sum(-1).abs(), torch.ones(2, 20, 6), atol=2e-6, rtol=0
    )
    assert not torch.equal(output.action_pred[:, 20:], captured[0][0][:, 20:])


def test_no_new_parameters_checkpoint_optimizer_abi_preserved():
    rtc, _, _ = tiny_head()
    legacy, _, _ = tiny_head(rtc=False)
    assert {k: tuple(v.shape) for k, v in rtc.state_dict().items()} == {
        k: tuple(v.shape) for k, v in legacy.state_dict().items()
    }
    rtc.load_state_dict(legacy.state_dict(), strict=True)


def test_mixed_prefix_real_head_gradients_metrics_and_frozen20():
    head, inp, backbone = tiny_head(prefix_source="mixed_predicted")
    head.train()
    inp["g1_spatial_predicted_previous"] = torch.tensor([1.0, 0.0])
    inp["g1_spatial_predicted_previous_eligible"] = torch.ones(2)
    inp["g1_spatial_feedback_age_steps"] = torch.tensor([50.0, 0.0])
    inp["g1_spatial_feedback_target_fraction"] = torch.tensor(0.12)
    output = head(backbone, inp)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert torch.isfinite(head.action_encoder.W1.W.grad).all()
    metrics = output["loss_metrics"]
    assert metrics["metric/rtc/external_cache_enabled"] == 1
    assert metrics["metric/rtc/predicted_prefix_fraction"] == 0.5
    assert metrics["metric/rtc/predicted_prefix_target_fraction"] == pytest.approx(0.12)
    assert metrics["metric/previous/predicted_fraction"] == 0.5
    assert metrics["metric/previous/cache_age_steps"] == 50
    assert metrics["metric/rtc/prefix_steps_mean"] == 20
    assert metrics["metric/rtc/supervised_steps_mean"] == 40


def test_real_head_every_loss_ignores_changed_known_prefix_labels_with_paired_consistency():
    head, inp, backbone = tiny_head()
    head.train()
    inp["g1_spatial_consistency_pair_count"] = torch.tensor(1)
    inp["g1_spatial_query_anchor_xy_yaw"] = torch.tensor([[0.0, 0.0, 0.0], [0.2, -0.1, 0.7]])
    inp["g1_spatial_trajectory_origin_time_s"] = torch.tensor([0.0, 0.4])
    head._g1_spatial_trainer_global_step = 8000
    torch.manual_seed(512)
    baseline = head(backbone, inp)
    assert baseline["async_consistency_terms"]
    inp.action[:, :20, :18] += 123
    inp.action[:, :20, 42:] -= 25
    inp.action[:, :20, 18:42] *= -1  # same valid rotation, changed representation
    inp.g1_spatial_action_target[:, :20] = inp.action[:, :20]
    torch.manual_seed(512)
    compared = head(backbone, inp)
    torch.testing.assert_close(baseline["loss"], compared["loss"])
    for key in (
        "keypoint_position_loss",
        "extra_control_loss",
        "rotation_geodesic_loss",
        "physics_loss",
        "async_consistency_loss",
    ):
        torch.testing.assert_close(baseline[key], compared[key])


@pytest.mark.parametrize("step_gap", [20, 25])
def test_real_runtime_anchor_conversion_roundtrip_preserves_world_z_joints_and_times(step_gap):
    import numpy as np

    vla = Path(os.environ.get("RTC_VLA_REPO", str(REPO.parent / "vla-humanoid")))
    sys.path.insert(0, str(vla))
    from humanoidverse.deploy_gripper.groot_spatial_vla_receding_v2_control import (
        build_previous_chunk_absolute40_runtime_metadata,
        decode_query_action_to_world,
    )

    a = previous(1)["previous"][0].numpy()
    # Make a full old60 with distinct rows; the prefix must start at step_gap.
    a = np.concatenate((a, a[:20]), axis=0)
    a[:, :18] = a[:, :18] * 0.1 + np.arange(60, dtype=np.float32)[:, None] / 100
    old = decode_query_action_to_world(
        dict(
            future_heading_xy_world_z_key_pos=a[:, :18],
            future_heading_key_rot=a[:, 18:42],
            extra_control_target=a[:, 42:],
        ),
        request_id=1,
        query_step=100,
        query_root_xyz=np.array([2.0, -3.0, 0.9]),
        query_root_yaw=1.2,
    )
    new_root = np.array([1.5, -2.5, 2.7])
    new_yaw = -1.7
    meta = build_previous_chunk_absolute40_runtime_metadata(
        old, query_step=100 + step_gap, query_root_xyz=new_root, query_root_yaw=new_yaw
    )
    prefix, mask = prepare_rtc_prefix(
        dict(
            previous=torch.from_numpy(meta["g1_spatial_previous_chunk_aligned_action"])[None],
            valid=torch.from_numpy(meta["g1_spatial_previous_chunk_valid_mask"])[None],
        )
    )
    x = prefix[0].numpy()
    # Fill invalid suffix quaternion only for strict public decoder validation.
    x[20:, 18:42] = np.tile([0.0, 0.0, 0.0, 1.0], (40, 6))
    restored = decode_query_action_to_world(
        dict(
            future_heading_xy_world_z_key_pos=x[:, :18],
            future_heading_key_rot=x[:, 18:42],
            extra_control_target=x[:, 42:],
        ),
        request_id=2,
        query_step=100 + step_gap,
        query_root_xyz=new_root,
        query_root_yaw=new_yaw,
    )
    np.testing.assert_allclose(
        restored.world_key_pos[:20], old.world_key_pos[step_gap : step_gap + 20], atol=2e-6
    )
    np.testing.assert_allclose(
        np.abs(
            (
                restored.world_key_rot_xyzw[:20] * old.world_key_rot_xyzw[step_gap : step_gap + 20]
            ).sum(-1)
        ),
        1,
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        restored.extra_control[:20], old.extra_control[step_gap : step_gap + 20]
    )
    np.testing.assert_array_equal(
        restored.control_steps[:20], old.control_steps[step_gap : step_gap + 20]
    )
