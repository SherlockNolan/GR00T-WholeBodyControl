"""Camera SE3/clock/real previous mix and no-stale-cache regression tests."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from transformers import TrainerCallback

from g1_camera_spatial.dataset import CameraSpatialDataset
from g1_camera_spatial.feedback import CameraPreviousStore, save_json
from g1_camera_spatial.geometry import (
    build_sample,
    pack_camera_action,
    previous_random_walk,
    random_walk,
    unpack_camera_action,
)
from g1_camera_spatial.policy import SpatialWorldChunk, aligned_previous


def episode():
    t = np.arange(151) * 0.02
    p = np.zeros((len(t), 6, 3))
    p[..., 0] = t[:, None] * 0.1
    p[..., 2] = 1
    q = np.tile([0, 0, 0, 1], (len(t), 6, 1))
    u = np.zeros((len(t), 20))
    out = {
        k + "_" + s: v
        for k in ("measured", "command")
        for s, v in [("times", t), ("positions", p), ("quaternions", q), ("controls", u)]
    }
    out.update(
        measured_body_joints=np.zeros((len(t), 23)),
        camera_times=t,
        camera_positions=np.tile([0.2, 0.1, 1.2], (len(t), 1)),
        camera_quaternions=np.tile(
            Rotation.from_euler("xyz", [0.2, -0.7, 0.5]).as_quat(), (len(t), 1)
        ),
    )
    return out


def test_full_optical_se3_and_online_previous_agree():
    s = build_sample(episode(), 1.2)
    a = s["action"]
    cp = s["anchor_position"]
    cq = s["anchor_quaternion"]
    p, q, u = unpack_camera_action(a, cp, cq)
    np.testing.assert_allclose(pack_camera_action(p, q, u, cp, cq), a, atol=2e-7)
    old = build_sample(episode(), 0.9)
    chunk = SpatialWorldChunk.from_action(
        old["action"],
        observation_time=0.9,
        camera_position=old["anchor_position"],
        camera_quaternion=old["anchor_quaternion"],
    )
    aligned, valid = aligned_previous(chunk, s)
    assert valid.all()
    np.testing.assert_allclose(aligned, s["previous_full"][15:], atol=3e-7)
    assert build_sample(episode(), 0)["state_valid"].sum() == 1
    assert not build_sample(episode(), 0.2)["previous_valid"].any()
    bad = episode()
    bad.pop("measured_body_joints")
    with pytest.raises(KeyError):
        build_sample(bad, 1.2)


def test_walk_has_correct_direction_and_no_overlap_reset():
    a = build_sample(episode(), 1.2)["previous_full"]
    b = a.copy()
    x = previous_random_walk(a, np.random.default_rng(5))
    assert x.shape == (30, 62) and not np.allclose(x[0, :18], a[15, :18])
    np.testing.assert_array_equal(a, b)
    walk = random_walk(np.random.default_rng(5), 13, 23, 0.02, dt=0.1, backward=True)
    assert walk[0].any()
    np.testing.assert_array_equal(walk[-1], np.zeros(23))
    values = np.stack(
        [random_walk(np.random.default_rng(i), 45, 1, 0.02, dt=0.02)[-1] for i in range(500)]
    )
    assert 0.015 < values.std() < 0.023


def test_mixture_and_clean_reference():
    data = object.__new__(CameraSpatialDataset)
    data.index = [(0, 1.2)]
    data.rows = [dict(seed=123)]
    data.epoch = SimpleNamespace(value=0)
    data.normalizer = SimpleNamespace(
        statistics={"action": dict(offset=np.zeros(62), scale=np.ones(62))}
    )
    rng = np.random.default_rng(3)
    data._rng = lambda: rng
    data.augmenter = object()
    s = build_sample(episode(), 1.2)
    clean = s["previous_full"][15:].copy()

    class Cache:
        def get(self, *args):
            return clean + 0.01, np.ones(30, bool)

    data.feedback = Cache()
    counts = np.zeros(4, int)
    for _ in range(5000):
        out = data.condition_features({}, s, 0)
        source = out["camera_previous_source"]
        counts[source] += 1
        if source == 2:
            np.testing.assert_array_equal(out["camera_previous_reference"], clean)
        if source == 1:
            assert not out["camera_previous_valid"].any()
        if source == 0:
            np.testing.assert_allclose(out["camera_previous_reference"], clean + 0.01)
    np.testing.assert_allclose(counts / 5000, [0.1, 0.1, 0.5, 0.3], atol=0.025)
    data.feedback = None
    for _ in range(50):
        assert data.condition_features({}, s, 0)["camera_previous_source"] != 0


def test_cache_age_namespace_and_causality(tmp_path):
    store = CameraPreviousStore(tmp_path, namespace="test")
    s = build_sample(episode(), 0.6)
    old = build_sample(episode(), 0.3)
    chunk = SpatialWorldChunk.from_action(
        old["action"],
        observation_time=0.3,
        camera_position=old["anchor_position"],
        camera_quaternion=old["anchor_quaternion"],
    )
    store.commit(0, 0.6, chunk, checkpoint_step=100)
    save_json(tmp_path / "training_step.json", dict(step=200))
    assert store.get(0, 0.6, s) is not None
    save_json(tmp_path / "training_step.json", dict(step=6601))
    assert store.get(0, 0.6, s) is None
    save_json(tmp_path / "training_step.json", dict(step=99))
    assert store.get(0, 0.6, s) is None
    with pytest.raises(ValueError):
        store.commit(0, 0.3, chunk, checkpoint_step=100)
    with pytest.raises(ValueError):
        CameraPreviousStore(tmp_path, namespace="foreign")


def test_feedback_clock_retry_and_fail_closed(tmp_path, monkeypatch):
    from g1_camera_spatial.feedback import FeedbackClockUnavailable

    store = CameraPreviousStore(
        tmp_path / "cache", namespace="clock", control_root=tmp_path / "local"
    )
    store.write_training_step(5100)
    read_text = Path.read_text
    calls = 0

    def flaky_read(path, *args, **kwargs):
        nonlocal calls
        if path == store.step_path:
            calls += 1
            if calls <= 2:
                raise FileNotFoundError(2, "NAS replacement race")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_read)
    assert store.training_step() == 5100
    assert calls == 3
    store.step_path.unlink()
    with pytest.raises(FeedbackClockUnavailable):
        store.training_step()
    assert store.get(0, 0.6, build_sample(episode(), 0.6)) is None


def test_feedback_requires_step5000_and_matching_validation_gate(tmp_path):
    gate = tmp_path / "producer_validated.json"
    store = CameraPreviousStore(
        tmp_path / "cache",
        namespace="gated",
        control_root=tmp_path / "local",
        start_step=5000,
        readiness_gate=gate,
    )
    old = build_sample(episode(), 0.3)
    sample = build_sample(episode(), 0.6)
    chunk = SpatialWorldChunk.from_action(
        old["action"],
        observation_time=0.3,
        camera_position=old["anchor_position"],
        camera_quaternion=old["anchor_quaternion"],
    )
    store.commit(0, 0.6, chunk, checkpoint_step=3000)
    save_json(gate, dict(passed=True, namespace="gated"))
    store.write_training_step(4999)
    assert store.get(0, 0.6, sample) is None
    store.write_training_step(5000)
    gate.unlink()
    assert store.get(0, 0.6, sample) is None
    save_json(gate, dict(passed=True, namespace="other"))
    assert store.get(0, 0.6, sample) is None
    save_json(gate, dict(passed=True, namespace="gated"))
    assert store.get(0, 0.6, sample) is not None
    # Private clock controls eligibility even if the NAS monitoring snapshot is stale.
    save_json(store.root / "training_step.json", dict(step=0))
    assert store.get(0, 0.6, sample) is not None
    store.write_training_step(9501)
    assert store.get(0, 0.6, sample) is None


def test_ready_query_plan_is_bounded_random_and_age_checked(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "camera_producer_test",
        Path(__file__).resolve().parent / "produce_previous.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    index = [(ep, float(t)) for ep in range(40) for t in np.arange(0, 3, 0.1)]
    chosen = module.plan_query_pool(index, size=256, seed=42)
    assert len(chosen) == len(set(chosen)) == 256
    assert chosen == module.plan_query_pool(index, size=256, seed=42)
    assert chosen != module.plan_query_pool(index, size=256, seed=43)
    assert all(index[i][1] >= 0.3 - 1e-7 for i in chosen)
    assert len({index[i][0] for i in chosen}) > 15
    store = CameraPreviousStore(tmp_path, namespace="pool", query_pool=True, start_step=5000)
    save_json(
        tmp_path / "READY_QUERY_POOL.json",
        dict(namespace="pool", checkpoint_step=3000, indices=chosen),
    )
    rng = np.random.default_rng(1)
    store.write_training_step(4999)
    assert store.planned_query(rng, len(index)) is None
    store.write_training_step(5000)
    assert all(store.planned_query(rng, len(index)) in chosen for _ in range(100))
    store.write_training_step(9501)
    assert store.planned_query(rng, len(index)) is None


def test_model_query_selection_precedes_all_observation_loading(monkeypatch):
    from g1_camera_spatial.history_dataset import WorkhorseDataset

    data = object.__new__(CameraSpatialDataset)
    data.index = [(0, 0.1), (1, 0.5)]
    data.augmenter = object()
    data._rng = lambda: np.random.default_rng(3)  # first draw < .1
    data.feedback = SimpleNamespace(query_pool=True, planned_query=lambda rng, count: 1)
    observed = []

    def read_whole_query(self, index):
        observed.append((index, self._planned_source_draw))
        return index

    monkeypatch.setattr(WorkhorseDataset, "__getitem__", read_whole_query)
    assert data[0] == 1
    assert observed[0][0] == 1 and observed[0][1] < 0.1
    assert data._planned_source_draw is None


def test_history_augmentation_bridge_preserves_gt_and_current_anchor():
    from g1_camera_spatial.augmentation import (
        AugmentationPlan,
        WorkhorseAugmentationConfig,
        WorkhorseHistoryAugmenter,
    )
    from g1_camera_spatial.dataset import CameraSpatialAugmenter

    calibration = dict(
        eyes={
            eye: dict(
                torso_T_optical=np.eye(4).tolist(),
                outer_crop320=dict(intrinsics=dict(fx=220, fy=220, cx=159.5, cy=159.5)),
            )
            for eye in ["left", "right"]
        }
    )
    cfg = WorkhorseAugmentationConfig(
        joint_measurement_noise_probability=0,
        history_mask_probability=0.5,
        link_mask_probability=0.5,
        maximum_hole_fraction=1.0,
    )
    augmenter = CameraSpatialAugmenter(WorkhorseHistoryAugmenter(calibration, cfg))
    sample = build_sample(episode(), 1.2)
    rgb = np.full((3, 2, 320, 320, 3), 128, np.uint8)
    before = {k: np.array(v, copy=True) for k, v in sample.items()}
    out, image, meta = augmenter.apply(
        sample,
        rgb,
        image_times=np.stack([np.arange(0.6, 1.21, 0.3)] * 2, 1),
        episode=episode(),
        rng=np.random.default_rng(3),
        plan=AugmentationPlan(True, True, True),
        depth=np.ones((3, 2, 320, 320), np.float32),
        labels=None,
    )
    assert out["state"].shape == (3, 85) and image.shape == rgb.shape
    assert np.isfinite(out["state"]).all() and out["state_valid"][-1]
    for key in ["action", "previous_full", "anchor_position", "anchor_quaternion"]:
        np.testing.assert_array_equal(out[key], before[key])
    assert not out["state"][~out["state_valid"]].any()
    # Sensor noise includes the current43 joints; backwards drift itself remains
    # pinned to the actual exposure-time camera and clean future labels.
    assert not np.allclose(out["state"][-1, :20], sample["state"][-1, :20])


def test_batched_feedback_unrolls_from_model_not_gt(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "camera_producer",
        Path(__file__).resolve().parent / "produce_previous.py",
    )
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    samples = [build_sample(episode(), round(i * 0.1, 7)) for i in range(15)]

    class Data:
        index = [(0, round(i * 0.1, 7)) for i in range(15)]

        def geometry(self, i):
            return samples[i]

        def __getitem__(self, i):
            return dict(query=np.float32(i * 0.1))

        normalizer = SimpleNamespace(denormalize=lambda key, a: a)

    class Model:
        device = torch.device("cpu")
        previous_seen = []

        @staticmethod
        def collator(features):
            return dict(inputs=features)

        def get_action(self, inputs):
            out = []
            for x in inputs:
                self.previous_seen.append(x["camera_previous"].copy())
                a = samples[int(round(float(x["query"]) * 10))]["action"].copy()
                # Alter each preceding output. Next query must receive this,
                # never the clean recorded command previous.
                a[:, :18] += 0.01
                out.append(a)
            return SimpleNamespace(action_pred=torch.tensor(np.stack(out)))

    model = Model()
    store = CameraPreviousStore(tmp_path, namespace="causal-test")
    save_json(tmp_path / "training_step.json", dict(step=110))
    n = producer.produce(
        model,
        Data(),
        store,
        [dict(episode=0, t0=0.6), dict(episode=0, t0=0.7)],
        checkpoint_step=100,
        batch_size=2,
    )
    assert n == 2
    for t in [0.6, 0.7]:
        a, _ = store.get(0, t, samples[int(round(t * 10))])
        np.testing.assert_allclose(
            a[:, :18], samples[int(round(t * 10))]["previous_full"][15:, :18] + 0.01, atol=5e-7
        )
    assert sum(not x.any() for x in model.previous_seen) == 2  # two actual bootstraps

    cache = producer.CausalRollinCache(max_states=16)
    model.previous_seen = []
    assert (
        producer.produce(
            model,
            Data(),
            store,
            [dict(episode=0, t0=0.9)],
            checkpoint_step=100,
            batch_size=2,
            rollin_cache=cache,
        )
        == 1
    )
    assert len(model.previous_seen) == 3
    model.previous_seen = []
    assert (
        producer.produce(
            model,
            Data(),
            store,
            [dict(episode=0, t0=1.2)],
            checkpoint_step=100,
            batch_size=2,
            rollin_cache=cache,
        )
        == 1
    )
    assert len(model.previous_seen) == 1  # reuse .0/.3/.6; generate only demanded predecessor .9
    assert len(cache.states) <= 16
    cache.begin(101)
    assert not cache.states  # same weights may be reused; new weights never inherit old states

    class BadModel(Model):
        def get_action(self, inputs):
            result = super().get_action(inputs)
            for i, x in enumerate(inputs):
                if abs(float(x["query"])) < 1e-7:
                    result.action_pred[i, :, :18] = 1000
            return result

    badstore = CameraPreviousStore(tmp_path / "bad", namespace="bad-prediction-test")
    save_json(badstore.root / "training_step.json", dict(step=110))
    count = producer.produce(
        BadModel(),
        Data(),
        badstore,
        [dict(episode=0, t0=0.6), dict(episode=0, t0=0.7)],
        checkpoint_step=100,
        batch_size=2,
    )
    assert count == 1 and badstore.get(0, 0.6, samples[6]) is None
    assert badstore.get(0, 0.7, samples[7]) is not None


def test_injection_milestone_checkpoint_is_requested_on_all_ranks():
    # Exercise the actual published callback for both rank0 and rank1: clock writes
    # are rank0-only, but optimizer/RNG milestone saves must include every rank.
    source = (Path(__file__).parent / "train.py").read_text()
    tree = ast.parse(source)
    node = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "SaveCameraContract"
    )
    written = []
    scope = dict(
        TrainerCallback=TrainerCallback,
        time=__import__("time"),
        args=SimpleNamespace(camera_spatial=True, feedback_start_step=5000),
        data=SimpleNamespace(feedback=SimpleNamespace(write_training_step=written.append)),
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), "actual_save_callback", "exec"), scope)
    for rank0 in [False, True]:
        control = SimpleNamespace(should_save=False)
        scope["SaveCameraContract"]().on_step_end(
            None, SimpleNamespace(global_step=5000, is_world_process_zero=rank0), control
        )
        assert control.should_save
    assert written == [5000]
