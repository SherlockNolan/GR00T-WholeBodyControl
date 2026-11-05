"""Camera ABI, causal previous and actual native Spatial DiT regressions."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.data.camera_spatial_dataset import CameraSpatialDataset
from gr00t.data.camera_spatial_feedback import CameraPreviousStore, save_json
from gr00t.data.state_action.g1_camera_spatial import (
    CONTRACT,
    build_sample,
    pack_camera_action,
    previous_random_walk,
    random_walk,
    unpack_camera_action,
)
from gr00t.model.modules.g1_camera_spatial import CameraSpatialActionHead, consistency_weights
from gr00t.policy.g1_camera_spatial_policy import SpatialWorldChunk, aligned_previous
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch
from transformers.feature_extraction_utils import BatchFeature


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
    from gr00t.data.camera_spatial_feedback import FeedbackClockUnavailable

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
        Path(__file__).resolve().parents[3] / "examples/G1Spatial/produce_camera_previous.py",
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
    from gr00t.data.workhorse_dataset import WorkhorseDataset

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


def small_head(alternate=False):
    cfg = Gr00tN1d7Config(
        backbone_embedding_dim=64,
        hidden_size=64,
        input_embedding_dim=64,
        max_state_dim=85,
        max_action_dim=62,
        action_horizon=45,
        state_history_length=13,
        max_num_embodiments=4,
        max_seq_len=128,
        add_pos_embed=True,
        use_alternate_vl_dit=alternate,
        use_vlln=True,
        attend_text_every_n_blocks=2,
        tune_projector=True,
        tune_diffusion_model=True,
        tune_vlln=True,
        state_dropout_prob=0,
        attn_dropout=0,
        use_g1_camera_spatial_head=True,
        g1_camera_spatial_contract=CONTRACT.to_dict(),
        g1_spatial_action_groups=dict(
            future_heading_xy_world_z_key_pos=18, future_heading_key_rot=24, extra_control_target=20
        ),
        diffusion_model_cfg=dict(
            positional_embeddings=None,
            num_layers=2,
            num_attention_heads=2,
            attention_head_dim=32,
            norm_type="ada_norm",
            dropout=0.0,
            final_dropout=False,
            output_dim=64,
            interleave_self_attention=True,
        ),
    )
    return CameraSpatialActionHead(cfg)


@pytest.mark.parametrize("alternate", [False, True])
def test_native_dit_backward_inference_save_reload(tmp_path, alternate):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    head = small_head(alternate)
    bb = BatchFeature(
        dict(
            backbone_features=torch.randn(2, 8, 64),
            backbone_attention_mask=torch.ones(2, 8, dtype=torch.long),
            image_mask=torch.ones(2, 8, dtype=torch.bool),
        )
    )
    a = torch.tensor(build_sample(episode(), 1.2)["action"])[None].repeat(2, 1, 1)
    batch = BatchFeature(
        dict(
            state=torch.randn(2, 13, 85),
            state_valid=torch.ones(2, 13, dtype=torch.bool),
            action=a,
            action_mask=torch.ones_like(a),
            embodiment_id=torch.tensor([0, 1]),
            camera_previous=a[:, :30].clone(),
            camera_previous_reference=a[:, :30].clone(),
            camera_previous_valid=torch.tensor([[1] * 30, [0] * 30]),
            camera_action_offset=torch.zeros(2, 62),
            camera_action_scale=torch.ones(2, 62),
            camera_previous_source=torch.tensor([2, 1]),
        )
    )
    qsource = head._rotation_source(batch)
    torch.testing.assert_close(qsource[:, 0], qsource[:, -1])
    head.train()
    output = head(bb, batch)
    assert torch.isfinite(output.loss)
    assert output.loss_metrics["metric/temporal/fraction"] <= 0.150001
    output.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
    assert head.g1_spatial_previous_chunk_segment_embedding.grad is not None
    assert head.g1_spatial_conditioner.time_embedding.grad is not None
    assert all(p.grad is not None for p in head.parameters() if p.requires_grad)
    head.eval()
    torch.manual_seed(9)
    action = head.get_action(bb, batch).action_pred
    assert action.shape == (2, 45, 62) and torch.isfinite(action).all()
    torch.testing.assert_close(
        action[..., 18:42].reshape(2, 45, 6, 4).norm(dim=-1), torch.ones(2, 45, 6)
    )
    path = tmp_path / "head.pt"
    torch.save(head.state_dict(), path)
    other = small_head(alternate)
    other.load_state_dict(torch.load(path, weights_only=True))
    other.eval()
    torch.manual_seed(9)
    torch.testing.assert_close(action, other.get_action(bb, batch).action_pred)
    w = consistency_weights()
    assert w[0] == 0.1 and w[14] == 1 and w[15] < 1 and not w[30:].any()
    assert (w[1:15] >= w[:14]).all() and (w[15:31] <= w[14:30]).all()


def test_history_augmentation_bridge_preserves_gt_and_current_anchor():
    from gr00t.data.camera_spatial_dataset import CameraSpatialAugmenter
    from gr00t.data.workhorse_augmentation import (
        AugmentationPlan,
        WorkhorseAugmentationConfig,
        WorkhorseHistoryAugmenter,
    )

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
    rgb = np.full((4, 2, 320, 320, 3), 128, np.uint8)
    before = {k: np.array(v, copy=True) for k, v in sample.items()}
    out, image, meta = augmenter.apply(
        sample,
        rgb,
        image_times=np.stack([np.arange(0.3, 1.21, 0.3)] * 2, 1),
        episode=episode(),
        rng=np.random.default_rng(3),
        plan=AugmentationPlan(True, True, True),
        depth=np.ones((4, 2, 320, 320), np.float32),
        labels=None,
    )
    assert out["state"].shape == (13, 85) and image.shape == rgb.shape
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
        Path(__file__).resolve().parents[3] / "examples/G1Spatial/produce_camera_previous.py",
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


def test_model_factory_config_reload_and_fp32_metadata(tmp_path, monkeypatch):
    import gr00t.model.gr00t_n1d7.gr00t_n1d7 as module
    import gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 as processing

    class Backbone(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.projection = torch.nn.Linear(64, 64)

        def prepare_input(self, inputs):
            return BatchFeature(data=dict(features=inputs["fake_features"]))

    class Collator:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(module, "get_backbone_cls", lambda config: Backbone)
    monkeypatch.setattr(processing, "Gr00tN1d7DataCollator", Collator)
    cfg = small_head().config
    model = module.Gr00tN1d7(cfg)
    assert isinstance(model.action_head, CameraSpatialActionHead)
    model.save_pretrained(tmp_path)
    reloaded = module.Gr00tN1d7.from_pretrained(tmp_path, local_files_only=True)
    assert reloaded.config.g1_camera_spatial_contract == CONTRACT.to_dict()
    assert isinstance(reloaded.action_head, CameraSpatialActionHead)
    reloaded.bfloat16()
    _, prepared = reloaded.prepare_input(
        dict(
            fake_features=torch.ones(1, 2, 64),
            state=torch.ones(1, 13, 85),
            action=torch.ones(1, 45, 62),
            camera_previous=torch.ones(1, 30, 62),
            embodiment_id=torch.zeros(1, dtype=torch.long),
        )
    )
    for key in ["state", "action", "camera_previous"]:
        assert prepared[key].dtype == torch.float32


def test_dense_preparation_mmap_statistics_and_actual_loader(tmp_path, monkeypatch):
    import sys

    from gr00t.data.camera_spatial_dataset import CameraSpatialNormalizer

    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "prepare_camera", root / "examples/G1Spatial/prepare_camera_spatial.py"
    )
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    np.savez(tmp_path / "dense.npz", **episode())
    timestamps = np.arange(31) * 0.1
    for eye in ["left", "right"]:
        np.save(tmp_path / (eye + ".npy"), np.full((31, 320, 320, 3), 128, np.uint8))
    row = dict(
        calibration_sha256="fixture",
        language="fixture only",
        crop_profile="stereo_outer_square_v1",
        dense_npz="dense.npz",
        images={
            eye: dict(physical_eye=eye, path=eye + ".npy", timestamps=timestamps.tolist())
            for eye in ["left", "right"]
        },
    )
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(row) + "\n")
    output = tmp_path / "prepared"
    monkeypatch.setattr(
        sys, "argv", ["prepare", "--source-manifest", str(source), "--output", str(output)]
    )
    prep.main()
    data = CameraSpatialDataset(output / "manifest.jsonl", calibration_sha256="fixture")
    data.normalizer = CameraSpatialNormalizer.fit(data.normalization_samples())
    data.processor = SimpleNamespace(
        processor=SimpleNamespace(
            chat_template="fixture", apply_chat_template=lambda *args, **kwargs: "fixture text"
        )
    )
    first = data[0]
    mid = data[12]
    assert first["state"].shape == (13, 85) and first["state_valid"].sum() == 1
    assert mid["action"].shape == (45, 62) and mid["camera_previous_valid"].all()
    assert len(mid["vlm_content"]["images"]) == 8
    np.testing.assert_allclose(data.geometry(12)["action"], build_sample(episode(), 1.2)["action"])
    assert np.asarray(data.normalizer.statistics["state"]["scale"])[6:20].min() >= 0.02
