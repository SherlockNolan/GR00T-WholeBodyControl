"""Owner recipe: paired exact demand, dimensionless losses, full-query GT derivatives."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from gr00t.data.camera_spatial_feedback import CameraPreviousStore, exact_future_requests
from gr00t.data.camera_spatial_loss_scales import FLOORS, CameraSpatialLossScales
from gr00t.data.camera_spatial_pairs import (
    CameraPairDemandSampler,
    CameraSpatialQueryPairs,
    bind_demand_previous,
    camera_checkpoint_step_end,
)
from gr00t.data.state_action.g1_camera_spatial import build_sample
from gr00t.model.modules.g1_camera_spatial import (
    consistency_weights,
    gt_supervision_weights,
    paired_previous_reference,
    trajectory_error,
    transform_camera_action,
    weighted_action_mse,
)
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch


spec = importlib.util.spec_from_file_location(
    "camera_fixture", Path(__file__).with_name("test_camera_spatial.py")
)
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def test_blend_coefficients_are_not_a_prefix_loss_mask():
    gt = gt_supervision_weights()
    previous = consistency_weights()
    assert not gt[:15].any()
    assert gt[15] > 0 and previous[15] > 0
    torch.testing.assert_close(gt[15:] + previous[15:], torch.ones(30))
    error = torch.ones(2, 45, 18, requires_grad=True)
    # The new target already includes previous at the prefix; its supervision
    # is active there, instead of reusing the GT blend coefficient as a mask.
    weighted_action_mse(error, torch.ones(2, 45), torch.ones(45), torch.ones(2)).backward()
    assert error.grad[:, :15].abs().sum() > 0 and error.grad[:, 16:].abs().sum() > 0
    clean = torch.tensor(build_sample(fixture.episode(), 1.2)["action"])[None]
    prediction = clean.clone()
    prediction[0, 5, 0] += 0.02
    prediction.requires_grad_()
    loss, metrics = trajectory_error(
        prediction, clean, torch.ones(1, 45, dtype=torch.bool), torch.ones(45), orders=(1, 2)
    )
    loss.backward()
    assert metrics["position_order1"] > 0 and metrics["position_order2"] > 0
    assert prediction.grad[0, 5, 0].abs() > 0  # GT derivatives at an unexecuted prefix tick


def test_loss_scales_are_physical_finite_sign_invariant():
    samples = [build_sample(fixture.episode(), t) for t in [0.3, 0.6, 0.9, 1.2]]
    fitted = CameraSpatialLossScales.fit(samples)
    assert np.isfinite(fitted.temporal).all() and (fitted.temporal >= FLOORS - 1e-6).all()
    assert (fitted.rotation >= 0.5 - 1e-6).all()
    flipped = [dict(s, action=s["action"].copy()) for s in samples]
    for s in flipped:
        s["action"][:, 18:42] *= -1
    other = CameraSpatialLossScales.fit(flipped)
    np.testing.assert_allclose(other.rotation, fitted.rotation, atol=1e-6)
    np.testing.assert_allclose(other.temporal, fitted.temporal, atol=1e-6)


def test_per_dimension_normalization_removes_position_units():
    error = torch.zeros(1, 45, 18)
    error[:, :, 0] = 0.03
    scales = torch.full_like(error, 0.01)
    args = (torch.ones(1, 45), gt_supervision_weights(), torch.ones(1))
    a = weighted_action_mse(error / scales, *args)
    b = weighted_action_mse((error * 100) / (scales * 100), *args)
    torch.testing.assert_close(a, b)


def test_constant_channels_keep_physical_scale_floors():
    sample = build_sample(fixture.episode(), 0.6)
    sample["action"] = np.repeat(sample["action"][:1], 45, axis=0)
    fitted = CameraSpatialLossScales.fit([sample])
    np.testing.assert_allclose(fitted.temporal, FLOORS, atol=1e-6)
    np.testing.assert_allclose(fitted.rotation, 0.5, atol=1e-6)
    bad = dict(fitted.statistics, temporal_scale=np.full((3, 56), 1e-8).tolist())
    with pytest.raises(ValueError, match="physical scale floors"):
        CameraSpatialLossScales(bad)


def test_cache_is_late_bound_and_expiration_restores_gt(tmp_path, monkeypatch):
    from gr00t.data.camera_spatial_dataset import CameraSpatialDataset
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7DataCollator
    from gr00t.policy.g1_camera_spatial_policy import SpatialWorldChunk

    sample = build_sample(fixture.episode(), 0.6)
    old = build_sample(fixture.episode(), 0.3)
    old["action"][:, :18] += 0.02
    chunk = SpatialWorldChunk.from_action(
        old["action"],
        observation_time=0.3,
        camera_position=old["anchor_position"],
        camera_quaternion=old["anchor_quaternion"],
    )
    store = CameraPreviousStore(tmp_path, namespace="late")
    store.exact_demand = True
    store.write_training_step(200)
    store.commit(0, 0.6, chunk, checkpoint_step=100)
    data = object.__new__(CameraSpatialDataset)
    data.feedback = store
    data.index = [(0, 0.6)]
    data.augmenter = object()
    data._rng = lambda: np.random.default_rng(3)
    data._planned_source_draw = 0.05
    data.normalizer = SimpleNamespace(
        statistics={"action": dict(offset=np.zeros(62), scale=np.ones(62))}
    )
    calls = []
    real_get = store.get

    def tracked(*args, **kwargs):
        calls.append(args[:2])
        return real_get(*args, **kwargs)

    monkeypatch.setattr(store, "get", tracked)
    feature = data.condition_features(dict(action=sample["action"]), sample, 0)
    assert not calls and feature["camera_previous_source"] == 3
    batch = object.__new__(Gr00tN1d7DataCollator)([feature])["inputs"]
    bind_demand_previous(batch, data, store)
    assert calls == [(0, 0.6)] and batch["camera_previous_source"][0] == 0
    assert not torch.allclose(batch["camera_previous"][0], torch.tensor(sample["action"][:30]))
    # A cached worker hit would be stale now. Rebinding must decline it and
    # restore the real GT/mask, never retain source0 from an earlier call.
    # Even a lagging shared clock cannot make expired feedback eligible: the
    # consuming rank's actual optimizer step is authoritative.
    assert store.training_step() == 200
    bind_demand_previous(batch, data, store, training_step=6601)
    assert batch["camera_previous_source"][0] == 3
    torch.testing.assert_close(batch["camera_previous"][0], torch.tensor(sample["action"][:30]))


def test_pair_transport_uses_full_camera_se3_and_detaches_first_prediction():
    ep = fixture.episode()
    t = ep["camera_times"]
    ep["camera_positions"] = np.stack([0.2 + 0.1 * t, 0.1 + 0.04 * t, 1.2 + 0.01 * t], -1)
    ep["camera_quaternions"] = Rotation.from_euler(
        "xyz", np.stack([0.2 + 0.03 * t, -0.7 + 0.02 * t, 0.5 + 0.1 * t], -1)
    ).as_quat()
    a, b = [build_sample(ep, t) for t in [0.9, 1.2]]
    transformed = transform_camera_action(
        torch.tensor(a["action"][15:])[None],
        torch.tensor(a["anchor_position"])[None],
        torch.tensor(a["anchor_quaternion"])[None],
        torch.tensor(b["anchor_position"])[None],
        torch.tensor(b["anchor_quaternion"])[None],
    )
    torch.testing.assert_close(
        transformed[0], torch.tensor(b["previous_full"][15:]), atol=3e-7, rtol=1e-5
    )
    physical = torch.tensor(np.stack([a["action"], b["action"]]), requires_grad=True)
    inputs = dict(
        g1_spatial_consistency_pair_count=torch.tensor(1),
        camera_anchor_position=torch.tensor(np.stack([a["anchor_position"], b["anchor_position"]])),
        camera_anchor_quaternion=torch.tensor(
            np.stack([a["anchor_quaternion"], b["anchor_quaternion"]])
        ),
        camera_previous_source=torch.tensor([3, 2]),
        action_mask=torch.ones(2, 45, 62),
    )
    ref, _ = paired_previous_reference(
        physical, inputs, physical.detach().clone(), torch.ones(2, 45, dtype=torch.bool)
    )
    assert not ref.requires_grad
    torch.testing.assert_close(ref[1, :30], transformed[0], atol=3e-7, rtol=1e-5)


def test_every_rank_requests_save_at_injection_boundary(tmp_path):
    store = CameraPreviousStore(tmp_path, namespace="save")
    for step in [4999, 5000, 6000]:
        flags = []
        for rank in range(5):
            control = SimpleNamespace(should_save=step == 6000)
            camera_checkpoint_step_end(
                store, step=step, start_step=5000, world_process_zero=rank == 0, control=control
            )
            flags.append(control.should_save)
        assert flags == [step in (5000, 6000)] * 5


class FakeQueries:
    def __init__(self, episodes=50, ticks=31):
        self.index = [(ep, tick * 0.1) for ep in range(episodes) for tick in range(ticks)]
        self._planned_source_draw = None

    def _rng(self):
        return np.random.default_rng(42)

    def __getitem__(self, index):
        return dict(index=np.int64(index), draw=np.float32(self._planned_source_draw))


def test_pair_plan_is_exact_deterministic_bounded_and_uniform(tmp_path):
    data = FakeQueries()
    pairs = CameraSpatialQueryPairs(data)
    for a, b in pairs.pairs:
        assert data.index[a][0] == data.index[b][0]
        assert abs(data.index[b][1] - data.index[a][1] - 0.3) < 1e-7
    store = CameraPreviousStore(tmp_path, namespace="demand")
    sampler = CameraPairDemandSampler(
        pairs,
        global_pairs=132,
        world_size=5,
        feedback=store,
        lookahead_steps=2,
        publish_every_steps=1,
    )
    plan = sampler.plan()
    assert plan == sampler.plan()
    assert len(plan) % 135 == 0
    for start in range(0, len(plan), 135):
        chunk = plan[start : start + 135]
        assert sum(x[3] > 0 for x in chunk) == 132
        assert sum(x[3] for x in chunk) == pytest.approx(135)
    sampler.publish(plan, 0)
    requests = exact_future_requests(store, 0)
    expected = set()
    for pair, a, b, weight in plan[:270]:
        if weight:
            for i, draw in zip(pairs.pairs[pair], (a, b)):
                ep, t = data.index[i]
                if draw < 0.1 and t >= 0.3 - 1e-7:
                    expected.add((ep, t))
    assert {(r["episode"], r["t0"]) for r in requests} == expected
    assert len(requests) < len(data.index) * 0.1
    for pair, a, b, w in plan[:30]:
        features = pairs[(pair, a, b, w)]["g1_spatial_consistency_pair"]
        np.testing.assert_allclose([f["draw"] for f in features], [a, b])
    assert not (store.root / "requests").exists()
    assert not exact_future_requests(store, 100)
    sampler.set_epoch(1)
    assert plan != sampler.plan()


def test_five_rank_zero_fillers_preserve264_observation_mean(tmp_path):
    sampler = CameraPairDemandSampler(
        CameraSpatialQueryPairs(FakeQueries()), global_pairs=132, world_size=5, feedback=None
    )
    chunk = sampler.plan()[:135]
    values = torch.arange(132, dtype=torch.float32).square()
    padded = torch.cat([values, torch.full((3,), 1e6)])
    weights = torch.tensor([x[3] for x in chunk])
    ddp_mean = torch.stack(
        [(padded[i : i + 27] * weights[i : i + 27]).mean() for i in range(0, 135, 27)]
    ).mean()
    torch.testing.assert_close(ddp_mean, values.mean())


def test_native_collator_and_accelerate_shards_preserve_actual_plan(tmp_path):
    from accelerate.data_loader import BatchSamplerShard
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7DataCollator
    from torch.utils.data import BatchSampler

    data = CameraSpatialQueryPairs(FakeQueries())
    sampler = CameraPairDemandSampler(data, global_pairs=132, world_size=5, feedback=None)
    combined = []
    for rank in range(5):
        batches = BatchSamplerShard(
            BatchSampler(sampler, batch_size=27, drop_last=False),
            num_processes=5,
            process_index=rank,
            split_batches=False,
        )
        combined.extend(next(iter(batches)))
        assert len(batches) == sampler.steps_per_epoch
    assert combined == sampler.plan()[:135]
    collator = object.__new__(Gr00tN1d7DataCollator)
    batch = collator([data[p] for p in combined[:3]])["inputs"]
    assert batch["g1_spatial_consistency_pair_count"] == 3
    expected = [data[p]["g1_spatial_consistency_pair"] for p in combined[:3]]
    torch.testing.assert_close(
        batch["index"],
        torch.tensor([row[0]["index"] for row in expected] + [row[1]["index"] for row in expected]),
    )


def test_actual_native_head_trains_on_paired_normalized_batch():
    from transformers.feature_extraction_utils import BatchFeature

    torch.set_num_threads(2)
    head = fixture.small_head(True)
    samples = [build_sample(fixture.episode(), t) for t in [0.9, 1.2]]
    a = torch.tensor(np.stack([s["action"] for s in samples]))
    scales = CameraSpatialLossScales.fit(samples)
    batch = BatchFeature(
        dict(
            action=a,
            action_mask=torch.ones_like(a),
            state=torch.tensor(np.stack([s["state"] for s in samples])),
            state_valid=torch.ones(2, 3, dtype=torch.bool),
            embodiment_id=torch.tensor([0, 0]),
            camera_action_offset=torch.zeros(2, 62),
            camera_action_scale=torch.ones(2, 62),
            camera_previous=a[:, :30].clone(),
            camera_previous_reference=a[:, :30].clone(),
            camera_previous_valid=torch.ones(2, 30),
            camera_previous_source=torch.tensor([3, 2]),
            camera_anchor_position=torch.tensor(np.stack([s["anchor_position"] for s in samples])),
            camera_anchor_quaternion=torch.tensor(
                np.stack([s["anchor_quaternion"] for s in samples])
            ),
            camera_loss_scales=torch.tensor(scales.temporal)[None].repeat(2, 1, 1),
            camera_rotation_loss_scale=torch.tensor(scales.rotation)[None].repeat(2, 1),
            g1_spatial_consistency_pair_count=torch.tensor(1),
            camera_sample_weight=torch.ones(2),
        )
    )
    bb = BatchFeature(
        dict(
            backbone_features=torch.randn(2, 8, 64),
            backbone_attention_mask=torch.ones(2, 8, dtype=torch.bool),
            image_mask=torch.tensor([[1] * 4 + [0] * 4] * 2, dtype=torch.bool),
        )
    )
    out = head(bb, batch)
    out.loss.backward()
    assert out.loss_metrics["metric/temporal/fraction"] <= 0.200001
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in head.parameters()
        if p.requires_grad
    )


def test_resume_preserves_saved_mixed_precision(tmp_path):
    from gr00t.data.camera_spatial_resume import restore_saved_backbone_precision
    from safetensors.torch import save_file

    model = torch.nn.Module()
    model.backbone = torch.nn.Module()
    model.backbone.projection = torch.nn.Parameter(torch.ones(2))
    model.backbone.norm = torch.nn.Parameter(torch.ones(2))
    model.action_head = torch.nn.Linear(2, 2)
    value = torch.full_like(model.action_head.weight, 0.12345678)
    model.action_head.weight.data.copy_(value)
    save_file(
        {
            "backbone.projection": torch.ones(2, dtype=torch.bfloat16),
            "backbone.norm": torch.ones(2, dtype=torch.float32),
            "action_head.weight": value,
        },
        str(tmp_path / "model.safetensors"),
    )
    assert restore_saved_backbone_precision(model, tmp_path) == 2
    assert model.backbone.projection.dtype == torch.bfloat16
    assert model.backbone.norm.dtype == torch.float32
    torch.testing.assert_close(model.action_head.weight, value, atol=0, rtol=0)


def test_resume_requires_complete_optimizer_scheduler_all_rng(tmp_path):
    import json

    from gr00t.data.camera_spatial_resume import validate_camera_resume
    from gr00t.data.state_action.g1_camera_spatial import CONTRACT

    (tmp_path / "config.json").write_text(
        json.dumps(
            dict(
                g1_camera_spatial_contract=CONTRACT.to_dict(),
                g1_camera_spatial_calibration_sha256="cal",
                g1_camera_spatial_normalization_sha256="norm",
            )
        )
    )
    (tmp_path / "trainer_state.json").write_text(json.dumps(dict(global_step=3000)))
    for name in ["optimizer.pt", "scheduler.pt", "model.safetensors", "rng_state_0.pth"]:
        (tmp_path / name).write_bytes(b"test")
    kw = dict(world_size=2, calibration_hash="cal", normalizer_hash="norm")
    with pytest.raises(ValueError, match="RNG"):
        validate_camera_resume(tmp_path, **kw)
    (tmp_path / "rng_state_1.pth").write_bytes(b"test")
    assert validate_camera_resume(tmp_path, **kw)["global_step"] == 3000
    (tmp_path / "optimizer.pt").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        validate_camera_resume(tmp_path, **kw)
