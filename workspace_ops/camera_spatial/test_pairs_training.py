"""Owner recipe: paired exact demand, dimensionless losses, full-query GT derivatives."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from g1_camera_spatial.feedback import CameraPreviousStore, exact_future_requests
from g1_camera_spatial.geometry import build_sample
from g1_camera_spatial.loss_scales import FLOORS, CameraSpatialLossScales
from g1_camera_spatial.objective import (
    consistency_weights,
    gt_supervision_weights,
    paired_previous_reference,
    trajectory_error,
    transform_camera_action,
    weighted_action_mse,
)
from g1_camera_spatial.pairs import (
    CameraPairDemandSampler,
    CameraSpatialQueryPairs,
    bind_demand_previous,
    camera_checkpoint_step_end,
)

spec = importlib.util.spec_from_file_location(
    "camera_fixture", Path(__file__).with_name("test_contract.py")
)
fixture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture)


def test_direct_gt_is_off_before15_but_derivatives_cover_entire_query():
    gt = gt_supervision_weights()
    previous = consistency_weights()
    assert not gt[:15].any()
    assert gt[15] > 0 and previous[15] > 0
    torch.testing.assert_close(gt[15:] + previous[15:], torch.ones(30))
    error = torch.ones(2, 45, 18, requires_grad=True)
    weighted_action_mse(error, torch.ones(2, 45), gt, torch.ones(2)).backward()
    assert not error.grad[:, :15].any() and error.grad[:, 16:].abs().sum() > 0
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
    from g1_camera_spatial.dataset import CameraSpatialDataset
    from g1_camera_spatial.policy import SpatialWorldChunk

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
    batch = {key: torch.as_tensor(np.stack([value])) for key, value in feature.items()}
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


def test_resume_preserves_saved_mixed_precision(tmp_path):
    from safetensors.torch import save_file

    from g1_camera_spatial.resume import restore_saved_backbone_precision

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

    from g1_camera_spatial.geometry import CONTRACT
    from g1_camera_spatial.resume import validate_camera_resume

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


def test_native_processor_collates_pairs_in_the_shared_layout():
    from g1_camera_spatial.native_io import NativeProcessor

    processor = object.__new__(NativeProcessor)
    processor.kind = "pi05"
    processor.max_length = 32
    processor.tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1])

    def sample(index):
        return dict(
            native_content=dict(
                images=np.full((4, 2, 320, 320, 3), index * 20, np.uint8),
                language="test",
                relative_times=np.zeros((4, 2)),
            ),
            query_id=np.int64(index),
            state=np.zeros((13, 85), np.float32),
        )

    result = processor.collate(
        [
            {"g1_spatial_consistency_pair": [sample(0), sample(1)]},
            {"g1_spatial_consistency_pair": [sample(2), sample(3)]},
        ]
    )["inputs"]
    assert result["g1_spatial_consistency_pair_count"] == 2
    assert result["query_id"].tolist() == [0, 2, 1, 3]
    assert result["vlm_inputs"]["images"].shape == (4, 8, 3, 224, 224)
