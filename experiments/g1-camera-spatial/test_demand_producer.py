import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from g1_camera_spatial.producer import CausalRollinCache, EntryIndex, future_requests


def test_sparse_prefixes_preserve_monotone_frontier_and_same_checkpoint():
    c = CausalRollinCache(max_states=100, stride=4)
    c.begin(9000)
    for t in range(0, 121, 3):
        c.put(2, t, ("output", t))
    assert c.predecessor(2, 0, 120) == (111, ("output", 108))
    assert c.predecessor(2, 0, 123) == (123, ("output", 120))
    c.put(2, 3, ("repeat", 3))
    assert c.predecessor(2, 0, 123) == (123, ("output", 120))
    assert len(c.states) <= 12
    c.begin(12000)
    assert c.predecessor(2, 0, 123) == (0, None)


def test_prefix_cache_bound_and_phase_isolation():
    c = CausalRollinCache(max_states=16, stride=2)
    c.begin(1)
    for ep in range(10):
        for t in range(20):
            c.put(ep, t, (ep, t))
    assert len(c.states) <= 16
    for phase in range(3):
        tick, chunk = c.predecessor(9, phase, 20)
        assert tick % 3 == phase and chunk[1] % 3 == phase


def test_future_forecast_lease_and_native_fallback(tmp_path, monkeypatch):
    p = tmp_path / "f.json"
    monkeypatch.setenv("CAMERA_FUTURE_DEMAND_FILE", str(p))
    store = SimpleNamespace(namespace="correct", key=lambda ep, t: (ep, t))
    native = [dict(episode=0, t0=0.3, needed_step=100)]
    slot = dict(
        at=time.time(),
        namespace="correct",
        published_step=100,
        requests=[dict(episode=1, t0=0.6, needed_step=120)],
    )
    p.write_text(json.dumps(slot))
    assert len(future_requests(store, 100, native)) == 2
    slot["at"] = time.time() - 50
    p.write_text(json.dumps(slot))
    assert future_requests(store, 100, native) == native
    slot.update(at=time.time(), namespace="foreign")
    p.write_text(json.dumps(slot))
    with pytest.raises(ValueError):
        future_requests(store, 100, native)


def test_index_does_not_recompute_same_weights_and_enforces_future_age(tmp_path):
    class Store:
        root = tmp_path
        namespace = "test"
        max_age = 6500

        def key(self, ep, t):
            return str((ep, t))

        def commit(self, ep, t, chunk, checkpoint_step):
            return None

    s = Store()
    index = EntryIndex(s)
    r = dict(episode=1, t0=0.3, needed_step=10000)
    assert index.needed(r, 9000, 9000)
    s.commit(1, 0.3, None, checkpoint_step=9000)
    assert not index.needed(r, 10000, 9000)
    assert not index.needed(dict(r, needed_step=16000), 10000, 9000)
    assert index.needed(dict(r, needed_step=15000), 13000, 12000)


def test_index_reconciles_pruned_entries(tmp_path):
    class Store:
        root = tmp_path
        namespace = "test"
        max_age = 6500

        def key(self, ep, t):
            return "deleted"

        def commit(self, ep, t, chunk, checkpoint_step):
            return None

    s = Store()
    index = EntryIndex(s)
    s.commit(1, 0.3, None, checkpoint_step=9000)
    r = dict(episode=1, t0=0.3, needed_step=10000)
    assert not index.needed(r, 9000, 9000)
    index.reconcile()
    assert index.needed(r, 9000, 9000)


def test_forecast_matches_actual_sampler_across_epochs(tmp_path):
    from g1_camera_spatial.demand import ExactDemandForecast
    from g1_camera_spatial.feedback import CameraPreviousStore, save_json
    from g1_camera_spatial.pairs import CameraPairDemandSampler

    data = SimpleNamespace(index=[(ep, round(t * 0.1, 7)) for ep in range(4) for t in range(80)])
    f = ExactDemandForecast(data, global_pairs=8, world_size=3, namespace="exact", seed=42)
    store = CameraPreviousStore(tmp_path, namespace="exact")
    store.start_step = 0
    save_json(tmp_path / "training_step.json", dict(step=f.steps_per_epoch - 2))
    for rank in range(3):
        sampler = CameraPairDemandSampler(
            f.pairs, global_pairs=8, world_size=3, rank=rank, feedback=store, seed=42
        )
        sampler.publish(sampler.plan(), (f.steps_per_epoch - 2) * sampler.padded_pairs)
    assert len(f.validate_slots(tmp_path)) == 3
    first = f.steps_per_epoch - 2
    last = f.steps_per_epoch + 5
    rows = f.requests(first, last)
    expected = {}
    for epoch in [0, 1]:
        for pos, (pair, a, b, weight) in enumerate(f.plan(epoch)):
            step = epoch * f.steps_per_epoch + pos // f.sampler.padded_pairs
            if not first <= step < last or not weight:
                continue
            for idx, draw in zip(f.pairs.pairs[pair], (a, b)):
                ep, t0 = data.index[idx]
                if draw < 0.1 and t0 >= 0.3 - 1e-7:
                    expected.setdefault((ep, t0), step)
    assert {(r["episode"], r["t0"]): r["needed_step"] for r in rows} == expected
    slot = tmp_path / "demand_slots/rank1.json"
    value = json.loads(slot.read_text())
    value["requests"] = [dict(episode=99, t0=99.0, needed_step=first)]
    slot.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="differs"):
        f.validate_slots(tmp_path)
    slot.unlink()
    from g1_camera_spatial.feedback import FeedbackClockUnavailable

    with pytest.raises(FeedbackClockUnavailable):
        f.validate_slots(tmp_path)


def test_hot_batch_size_validates_without_changing_sampler(tmp_path, monkeypatch):
    from g1_camera_spatial.producer import resource_batch_size

    path = tmp_path / "resource.json"
    monkeypatch.setenv("CAMERA_PRODUCER_RESOURCE_FILE", str(path))
    path.write_text('{"batch_size":96}')
    assert resource_batch_size(4) == 96
    for v in [0, -1, True, 2.5]:
        path.write_text(json.dumps(dict(batch_size=v)))
        with pytest.raises(ValueError):
            resource_batch_size(4)


def test_native_pi05_collator_uses_six_physical_views():
    import numpy as np

    from g1_camera_spatial.native_io import NativeProcessor

    class Tokenizer:
        def encode(self, text, add_bos=False):
            return [1, 2] if add_bos else [3]

    p = NativeProcessor.__new__(NativeProcessor)
    p.kind = "pi05"
    p.tokenizer = Tokenizer()
    p.max_length = 128
    contents = dict(
        images=np.zeros((3, 2, 320, 320, 3), np.uint8),
        language="Place the bottle.",
        relative_times=np.array([[-0.6, -0.6], [-0.3, -0.3], [0, 0]]),
    )
    batch = p.collate([dict(native_content=contents, state=np.zeros((3, 85), np.float32))])[
        "inputs"
    ]
    assert batch["vlm_inputs"]["images"].shape == (1, 6, 3, 224, 224)
    assert batch["state"].shape == (1, 3, 85)


def test_forecast_launcher_propagates_native_module_path(tmp_path, monkeypatch):
    import os
    import subprocess

    from g1_camera_spatial.producer import start_forecaster

    captured = {}

    def popen(cmd, **kwargs):
        captured.update(cmd=cmd, **kwargs)
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.delenv("CAMERA_FUTURE_DEMAND_FILE", raising=False)
    args = SimpleNamespace(
        run=tmp_path, manifest=tmp_path / "m.jsonl", demand_lookahead_steps=4096, world_size=None
    )
    child = start_forecaster(args, dict(root=str(tmp_path), exact_future_demand=True, world_size=5))
    assert child.poll() == 0 and captured["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert captured["cmd"][2] == "g1_camera_spatial.demand"
    assert str(Path(__file__).parent) in captured["env"]["PYTHONPATH"]
    assert os.environ["CAMERA_FUTURE_DEMAND_FILE"] == str(tmp_path / "future_demand.json")


def test_forecast_before_injection_start_publishes_empty_not_crash(tmp_path, monkeypatch):
    import hashlib
    import sys

    import g1_camera_spatial.demand as module

    manifest = tmp_path / "m.jsonl"
    manifest.write_text("fake metadata")
    profile = dict(
        exact_future_demand=True,
        query_pool_size=0,
        world_size=1,
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        calibration_sha256="cal",
        namespace="ns",
        global_query_pairs=132,
        root=str(tmp_path),
        training_max_steps=1,
        injection_start_step=5000,
    )
    (tmp_path / "feedback_profile.json").write_text(json.dumps(profile))

    class Forecast:
        def __init__(self, *a, **kw):
            pass

        def validate_slots(self, root):
            return []

        def requests(self, *args):
            raise AssertionError("No requests before injection start")

        def prune_plans(self, current):
            pass

    monkeypatch.setattr(module, "ExactDemandForecast", Forecast)
    monkeypatch.setattr(module, "CameraSpatialDataset", lambda *a, **k: None)
    steps = iter([0, 1])
    monkeypatch.setattr(module, "read_json_retry", lambda p: dict(step=next(steps)))
    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    output = tmp_path / "future.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["demand", "--run", str(tmp_path), "--manifest", str(manifest), "--output", str(output)],
    )
    module.main()
    assert json.loads(output.read_text())["requests"] == []
