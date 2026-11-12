# ruff: noqa: E402
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

A = Path(__file__).resolve().parent
R = A.parents[1]
P = A
sys.path[:0] = [str(P), str(R)]
pkg = types.ModuleType("gr00t.model")
pkg.__path__ = [str(R / "gr00t/model")]
sys.modules.setdefault("gr00t.model", pkg)
from gr00t.model.modules.g1_reference_spatial import ReferenceSpatialActionHead
from gr00t.model.modules.g1_rtc_blended_target import build_rtc_blended_supervision
from gr00t.model.modules.g1_spatial_ref_head import so3_relative_log_xyzw
from transformers.feature_extraction_utils import BatchFeature

from g1_reference_spatial.dataset import CameraSpatialNormalizer
from g1_reference_spatial.geometry import (
    CONTRACT,
    build_sample,
    camera_heading_anchor,
    observe_history,
    pack_camera_action,
    unpack_camera_action,
)


def episode():
    t = np.arange(151) * 0.02
    p = np.zeros((151, 6, 3))
    p[..., 0] = t[:, None] * 0.1 + np.arange(6)[None] * 0.05
    p[..., 2] = 0.8
    q = np.tile([0.0, 0.0, 0.0, 1.0], (151, 6, 1))
    u = np.zeros((151, 20))
    cp = np.c_[t * 0.1, np.zeros(151), np.ones(151) * 1.3]
    cq = np.tile(Rotation.from_euler("y", 75, degrees=True).as_quat(), (151, 1))
    r = {}
    for name in ["measured", "command"]:
        for k, v in [("times", t), ("positions", p), ("quaternions", q), ("controls", u)]:
            r[name + "_" + k] = v.copy()
    r.update(camera_times=t, camera_positions=cp, camera_quaternions=cq)
    return r


def tiny(alternate=False):
    cfg = json.loads((P / "rtc_native_config.json").read_text())
    cfg.update(
        g1_reference_spatial_contract=CONTRACT.to_dict(),
        hidden_size=32,
        input_embedding_dim=32,
        backbone_embedding_dim=32,
        max_num_embodiments=2,
        use_alternate_vl_dit=alternate,
        attend_text_every_n_blocks=2,
        vl_self_attention_cfg={"num_layers": 0},
        num_inference_timesteps=3,
    )
    cfg["diffusion_model_cfg"].update(
        num_attention_heads=2,
        attention_head_dim=16,
        output_dim=32,
        num_layers=2,
        dropout=0.0,
        final_dropout=False,
    )
    head = ReferenceSpatialActionHead(types.SimpleNamespace(**cfg))
    x = torch.randn(2, 45, 62) * 0.05
    x[..., 18:42] = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(6)
    state = torch.zeros(2, 10, 62)
    state[..., 38:62] = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(6)
    inp = BatchFeature(
        data=dict(
            state=state,
            state_valid=torch.ones(2, 10, dtype=torch.bool),
            action=x,
            action_mask=torch.ones_like(x),
            embodiment_id=torch.zeros(2, dtype=torch.long),
            camera_previous=x[:, :30].clone(),
            camera_previous_valid=torch.ones(2, 30),
            camera_previous_source=torch.tensor([3, 0]),
            camera_action_offset=torch.zeros(2, 62),
            camera_action_scale=torch.ones(2, 62),
            camera_anchor_position=torch.tensor([[0.0, 0.0, 1.3], [0.1, -0.1, 1.35]]),
            camera_anchor_quaternion=torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2),
            camera_sample_weight=torch.ones(2),
            g1_spatial_consistency_pair_count=torch.tensor(1),
            g1_spatial_trajectory_origin_time_s=torch.tensor([1.0, 1.3]),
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


def test_heading_is_optical_forward_not_optical_x_axis_and_uses_ground_z():
    q = Rotation.from_euler("zy", [0.7, 1.1]).as_quat()
    p = np.array([1.0, 2.0, 1.4])
    ap, aq = camera_heading_anchor(p, q)
    r = Rotation.from_quat(aq).as_matrix()
    f = Rotation.from_quat(q).as_matrix()[:, 2]
    np.testing.assert_allclose(r[:2, 0], f[:2] / np.linalg.norm(f[:2]), atol=1e-12)
    np.testing.assert_allclose(r[:, 2], [0, 0, 1], atol=1e-12)
    np.testing.assert_array_equal(ap, [p[0], p[1], 0.0])


def test_history10_dense_and_bootstrap_and_anchor_roundtrip():
    e = episode()
    s = build_sample(e, 1.0)
    assert s["state"].shape == (10, 62)
    np.testing.assert_allclose(s["state_times"], np.arange(0.82, 1.001, 0.02), atol=1e-9)
    np.testing.assert_array_equal(s["anchor_position"], [*e["camera_positions"][50, :2], 0.0])
    p, q, u = unpack_camera_action(s["action"], s["anchor_position"], s["anchor_quaternion"])
    np.testing.assert_allclose(p, e["command_positions"][50:95], atol=1e-7)
    np.testing.assert_allclose(u, 0)
    assert observe_history(e, 0)["state_valid"].sum() == 1


def test_different_camera_heights_and_yaws_preserve_world_previous():
    e = episode()
    a = build_sample(e, 1.0)
    b = build_sample(e, 1.3)
    pp, qq, uu = unpack_camera_action(
        a["action"][15:45], a["anchor_position"], a["anchor_quaternion"]
    )
    old = pack_camera_action(pp, qq, uu, b["anchor_position"], b["anchor_quaternion"])
    np.testing.assert_allclose(old, b["action"][:30], atol=2e-6)


@pytest.mark.parametrize("alternate", [False, True])
def test_native_rtc_train_backward_has55_tokens_and_prefix_excluded(alternate):
    h, x, b = tiny(alternate)
    h.train()
    h._g1_spatial_trainer_global_step = 8000
    capt = []
    handle = h.model.register_forward_pre_hook(
        lambda _, args, kw: capt.append(kw), with_kwargs=True
    )
    out = h(b, x)
    handle.remove()
    assert capt[0]["hidden_states"].shape[1] == 55
    assert capt[0]["timestep"].shape == (2, 55)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert h.action_encoder.W1.W.grad is not None
    assert h.g1_spatial_previous_chunk_segment_embedding.grad is None
    assert out["loss_metrics"]["metric/rtc/supervised_steps_mean"] == 30


def test_every_inference_flow_step_clamps15_no_gt_online():
    h, x, b = tiny()
    h.eval()
    del x["action"]
    capt = []
    handle = h.action_encoder.register_forward_pre_hook(lambda _, a: capt.append(a[0].clone()))
    out = h.get_action(b, x)
    handle.remove()
    assert out.action_pred.shape == (2, 45, 62)
    assert len(capt) == 3
    for a in capt:
        torch.testing.assert_close(a[:, :15], x.camera_previous[:, :15])
    torch.testing.assert_close(out.action_pred[:, :15], x.camera_previous[:, :15])


def test_ignored_gt_prefix_cannot_change_any_loss_or_transition_branch():
    h, x, b = tiny()
    h.train()
    h._g1_spatial_trainer_global_step = 8000
    torch.manual_seed(44)
    base = h(b, x)["loss"]
    x.action[:, :15, :18] += 10
    x.action[:, :15, 42:] -= 3
    x.action[:, :15, 18:42] *= -1
    torch.manual_seed(44)
    changed = h(b, x)["loss"]
    torch.testing.assert_close(base, changed)


def test_pi_crossing_so3_transition_has_no_branch_jump_or_antipodal_dependence():
    gt = torch.zeros(1, 45, 62)
    gt[..., 18:42] = torch.tensor([0.0, 0.0, 0.0, 1.0]).repeat(6)
    p = gt[:, :30].clone()
    angles = torch.linspace(2.95, 3.35, 30)
    qs = torch.zeros(30, 6, 4)
    qs[..., 2] = torch.sin(angles[:, None] / 2)
    qs[..., 3] = torch.cos(angles[:, None] / 2)
    p[..., 18:42] = qs.flatten(-2)
    prep = dict(previous=p, valid=torch.ones(1, 30))
    args = (gt, gt, prep, torch.zeros(1, 62), torch.ones(1, 62))
    _, target = build_rtc_blended_supervision(*args)
    q = target[..., 18:42].reshape(1, 45, 6, 4)
    delta = so3_relative_log_xyzw(q[:, :-1], q[:, 1:]).norm(dim=-1)
    assert delta.max() < 0.6, delta.max()
    p[..., 18:42] *= -1
    _, other = build_rtc_blended_supervision(*args)
    qo = other[..., 18:42].reshape_as(q)
    torch.testing.assert_close((q * qo).sum(-1).abs(), torch.ones(1, 45, 6), atol=2e-6, rtol=0)


def test_constant_joint_channels_keep_physical_noise_floors():
    s = build_sample(episode(), 1.0)
    n = CameraSpatialNormalizer.fit([s])
    assert np.asarray(n.statistics["state"]["scale"])[:6].min() >= 0.01
    assert np.asarray(n.statistics["state"]["scale"])[6:20].min() >= 0.02
    assert np.asarray(n.statistics["action"]["scale"])[48:].min() >= 0.02


def test_padded_rank_fillers_have_no_loss_and_global132_is_preserved():
    h, x, b = tiny()
    h.train()
    x["camera_sample_weight"] = torch.zeros(2)
    torch.manual_seed(10)
    out = h(b, x)
    assert out["loss"] == 0
    out["loss"].backward()
    assert all(p.grad is None or not p.grad.any() for p in h.parameters())
    counts = np.array([27, 27, 26, 26, 26])
    factors = counts * 5 / 132
    assert np.isclose(np.mean(factors), 1.0)


def test_flow_rotation_targets_use_a_continuous_lift_through_pi():
    from g1_reference_spatial.rtc_shared import core

    h, x, b = tiny()
    h.train()
    h.config.g1_spatial_rotation_base_noise_std_rad = 0
    angles = torch.linspace(2.95, 3.35, 45)
    q = torch.zeros(45, 6, 4)
    q[..., 2] = torch.sin(angles[:, None] / 2)
    q[..., 3] = torch.cos(angles[:, None] / 2)
    x.action[..., 18:42] = q.flatten(-2)
    x["camera_previous"] = x.action[:, :30].clone()
    original = core.so3_trajectory_log_xyzw
    capt = []

    def capture(*args, **kw):
        out = original(*args, **kw)
        capt.append(out.detach().clone())
        return out

    core.so3_trajectory_log_xyzw = capture
    try:
        h(b, x)
    finally:
        core.so3_trajectory_log_xyzw = original
    assert len(capt) == 1
    assert capt[0][..., 2].abs().max() > torch.pi
    assert capt[0][:, 15:].diff(dim=1).norm(dim=-1).max() < 0.02


def test_ignored_prefix_orientation_cannot_choose_suffix_log_branch():
    h, x, b = tiny()
    h.train()
    h._g1_spatial_trainer_global_step = 8000
    torch.manual_seed(701)
    original = h(b, x)["loss"]
    q = torch.tensor([0.0, 0.0, np.sin(1.0), np.cos(1.0)]).float().repeat(6)
    x.action[:, :15, 18:42] = q
    torch.manual_seed(701)
    new = h(b, x)["loss"]
    torch.testing.assert_close(original, new)


def test_cold_start_prefix_is_unscored_and_cannot_select_flow_log_chart():
    h, x, b = tiny()
    h.train()
    h._g1_spatial_trainer_global_step = 8000
    x["camera_previous_valid"].zero_()
    torch.manual_seed(99)
    a = h(b, x)
    assert a["loss_metrics"]["metric/rtc/supervised_steps_mean"] == 30
    x["action"][:, :15, :18] += 20
    x["action"][:, :15, 42:] += 4
    x["action"][:, :15, 18:42] = (
        torch.tensor([0.0, 0.0, np.sin(1.4), np.cos(1.4)]).float().repeat(6)
    )
    torch.manual_seed(99)
    other = h(b, x)
    torch.testing.assert_close(a["loss"], other["loss"])


import importlib.util

from g1_reference_spatial.feedback import CameraPreviousStore, save_json
from g1_reference_spatial.producer_fast import CausalRollinCache

_spec = importlib.util.spec_from_file_location(
    "active_causal_producer", P / "produce_fast_previous.py"
)
producer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(producer)


@__import__("pytest").mark.parametrize("restart_from_disk", [False, True])
def test_new_demand_reuses_existing_full_causal_prefix(tmp_path, restart_from_disk):

    fixture = types.SimpleNamespace(episode=episode)
    samples = [build_sample(fixture.episode(), round(i * 0.1, 7)) for i in range(20)]

    class Data:
        index = [(0, round(i * 0.1, 7)) for i in range(20)]
        normalizer = types.SimpleNamespace(denormalize=lambda key, x: x, normalize=lambda key, x: x)

        def geometry(self, i):
            return {k: np.array(v, copy=True) for k, v in samples[i].items()}

        def __getitem__(self, i):
            return dict(query=np.int64(i))

    class Model:
        device = torch.device("cpu")
        calls = []

        def collator(self, features):
            return dict(inputs=features)

        def get_action(self, features):
            self.calls.extend(int(v["query"]) for v in features)
            a = np.stack([samples[int(v["query"])]["action"].copy() for v in features])
            a[:, :, :18] += 0.007
            return types.SimpleNamespace(action_pred=torch.tensor(a))

    store = CameraPreviousStore(tmp_path, namespace="same-model")
    save_json(tmp_path / "training_step.json", dict(step=12030))
    cache = CausalRollinCache()
    model = Model()
    data = Data()

    def run(times):
        return producer.produce(
            model,
            data,
            store,
            [dict(episode=0, t0=t) for t in times],
            checkpoint_step=12000,
            batch_size=4,
            rollin_cache=cache,
        )

    assert run([0.6, 0.7]) == 2
    assert run([0.9, 1.0]) == 2
    model.calls.clear()
    if restart_from_disk:
        from g1_reference_spatial.policy import aligned_previous
        from g1_reference_spatial.producer_fast import EntryIndex

        store._entry_index = EntryIndex(store)
        seed = store._entry_index.seed(0, 0, before=12, after=0, checkpoint=12000)
        actual = aligned_previous(seed[1], samples[seed[0]])
        expected = store.get(0, seed[0] * 0.1, samples[seed[0]])
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        cache = CausalRollinCache()
    assert run([0.3, 0.9, 1.2]) == 3
    assert model.calls == ([0, 9] if restart_from_disk else [9]), model.calls
    for t in [0.3, 0.9, 1.2]:
        value = store.get(0, t, samples[int(round(t * 10))])
        assert value is not None
        assert not np.allclose(
            value[0][:, :18], samples[int(round(t * 10))]["previous_full"][15:45, :18]
        )
    # A new checkpoint must NOT reuse old cached predictions.
    save_json(tmp_path / "training_step.json", dict(step=15030))
    model.calls.clear()
    assert (
        producer.produce(
            model,
            data,
            store,
            [dict(episode=0, t0=0.9)],
            checkpoint_step=15000,
            batch_size=4,
            rollin_cache=cache,
        )
        == 1
    )
    assert model.calls == [0, 3, 6]


def test_every_historical_primary_loss_uses_one_blended_target_and_suffix_mask(monkeypatch):
    from g1_reference_spatial.rtc_shared import core

    h, x, b = tiny()
    h.train()
    x["camera_previous"][..., :18] += 0.2
    expected = build_rtc_blended_supervision(
        x.action,
        x.action,
        dict(
            previous=x.camera_previous,
            valid=x.camera_previous_valid,
            transition_rows=x.camera_previous_source == 0,
        ),
        x.camera_action_offset,
        x.camera_action_scale,
    )[1]
    captured = []
    for name in [
        "g1_spatial_keypoint_position_losses",
        "g1_spatial_rotation_losses",
        "g1_spatial_extra_control_losses",
    ]:
        original = getattr(core, name)

        def capture(*args, _original=original, **kwargs):
            captured.append((args[1].clone(), args[5].clone()))
            return _original(*args, **kwargs)

        monkeypatch.setattr(core, name, capture)
    out = h(b, x)
    assert torch.isfinite(out["loss"])
    assert len(captured) == 3
    for target, mask in captured:
        torch.testing.assert_close(target, expected)
        assert not mask[:, :15].any() and mask[:, 15:].all()
    assert not torch.equal(expected[:, 15:29], x.action[:, 15:29])


def test_late_feedback_never_moves_measured_camera_anchor_or_measured_state():
    from g1_reference_spatial.anchor_binding import bind_previous

    e = episode()
    sample = build_sample(e, 1.0)
    norm = CameraSpatialNormalizer.fit([sample])
    state = torch.tensor(norm.normalize("state", sample["state"]))[None]
    action = torch.tensor(norm.normalize("action", sample["action"]))[None]
    ap = torch.tensor(sample["anchor_position"])[None]
    aq = torch.tensor(sample["anchor_quaternion"])[None]
    previous = sample["previous_full"][15:45].copy()
    previous[:, :3] += 1.0
    valid = sample["previous_valid"].astype(np.float32)
    batch = dict(
        state=state.clone(),
        action=action.clone(),
        state_valid=torch.tensor(sample["state_valid"])[None],
        camera_feedback_requested=torch.ones(1),
        camera_feedback_query_index=torch.zeros(1, dtype=torch.long),
        camera_feedback_gt_valid=torch.tensor(valid)[None],
        camera_base_state=state.clone(),
        camera_base_action=action.clone(),
        camera_anchor_position=ap.clone(),
        camera_anchor_quaternion=aq.clone(),
        camera_base_anchor_position=ap.clone(),
        camera_base_anchor_quaternion=aq.clone(),
        camera_previous=torch.tensor(previous)[None],
        camera_previous_reference=torch.tensor(previous)[None],
        camera_gt_previous=torch.tensor(previous)[None],
        camera_previous_valid=torch.tensor(valid)[None],
        camera_previous_source=torch.tensor([3]),
        camera_action_offset=torch.tensor(norm.statistics["action"]["offset"])[None],
        camera_action_scale=torch.tensor(norm.statistics["action"]["scale"])[None],
    )

    class Feedback:
        exact_demand = True

        def get(self, ep, t, anchor, training_step=None):
            np.testing.assert_allclose(
                anchor["anchor_position"], sample["anchor_position"], atol=1e-7
            )
            return previous, valid

    data = types.SimpleNamespace(index=[(0, 1.0)], normalizer=norm)
    bind_previous(batch, data, Feedback(), training_step=6000)
    torch.testing.assert_close(batch["camera_anchor_position"], ap)
    torch.testing.assert_close(batch["camera_anchor_quaternion"], aq)
    torch.testing.assert_close(batch["state"], state)
    torch.testing.assert_close(batch["action"], action)
    assert batch["camera_previous_source"][0] == 0
    np.testing.assert_allclose(batch["camera_previous"][0].numpy(), previous, atol=1e-6)


def test_gt_suffix_is_bit_exact_with_actual_previous_prefix():
    h, x, b = tiny()
    h.train()
    x["camera_previous"][..., :18] += 0.5
    from gr00t.model.modules.g1_rtc_blended_target import build_rtc_blended_supervision

    norm, target = build_rtc_blended_supervision(
        x.action,
        x.action,
        dict(
            previous=x.camera_previous,
            valid=x.camera_previous_valid,
            transition_rows=torch.tensor([False, True]),
        ),
        x.camera_action_offset,
        x.camera_action_scale,
    )
    assert torch.equal(target[0, :15], x.camera_previous[0, :15])
    assert torch.equal(target[0, 15:], x.action[0, 15:])
    assert torch.equal(norm[0, 15:], x.action[0, 15:])
    assert not torch.equal(target[1, 15:29], x.action[1, 15:29])


def test_requested_history_walk_uses30_steps_bounded10cm_rms_and12deg():
    from g1_reference_spatial.augmentation import (
        WorkhorseAugmentationConfig,
        WorkhorseHistoryAugmenter,
        _transforms,
    )
    from g1_reference_spatial.history_geometry import interpolate_stream, pack_history
    from g1_reference_spatial.history_walk_profile import configure_history_walk, contract

    cfg = configure_history_walk(WorkhorseAugmentationConfig(joint_measurement_noise_probability=0))
    cal = json.loads((P / "calibration/camera_parameters.json").read_text())
    aug = WorkhorseHistoryAugmenter(cal, cfg)
    e = episode()
    times = np.arange(20, 51) * 0.02
    pp, qq, uu, _ = interpolate_stream(
        e["measured_times"],
        e["measured_positions"],
        e["measured_quaternions"],
        e["measured_controls"],
        times,
    )
    cp = e["camera_positions"][20:51]
    cq = e["camera_quaternions"][20:51]
    identity = np.array([0.0, 0.0, 0.0, 1.0])
    sample = dict(
        state=pack_history(pp, qq, uu, np.zeros(3), identity, cp, cq),
        state_times=times,
        camera_positions=cp,
        camera_quaternions=cq,
        anchor_position=np.zeros(3),
        anchor_quaternion=identity,
    )
    cameras = _transforms(cp, cq)
    rng = np.random.default_rng(20261108)
    positions = []
    angles = []
    peak = 0
    for _ in range(512):
        _, body, _ = aug.drift_history(sample, rng)
        moved = body @ cameras
        d = np.linalg.norm(moved[:, :3, 3] - cp, axis=-1)
        r = Rotation.from_matrix(body[:, :3, :3]).magnitude()
        positions.append(d[0])
        angles.append(r[0])
        peak = max(peak, float(d.max()))
        assert d[-1] < 1e-10 and r[-1] < 1e-10
        assert d.max() <= 0.120000001 and r.max() <= np.deg2rad(5) + 1e-9
    rms = float(np.sqrt(np.mean(np.square(positions))))
    assert 0.096 < rms < 0.104, rms
    profile = contract()
    assert profile["maximum_motion_multiplier"] == 1
    assert np.isclose(profile["translation_step_axis_sigma_m"], 0.012708534776, atol=1e-11)
    assert np.isclose(profile["rotation_step_axis_sigma_deg"], 5 / np.sqrt(90))


def test_unknown_depth_RGB_is_preserved_without_inventing_translation():
    from g1_reference_spatial.augmentation import first_order_depth_warp

    yy, xx = np.mgrid[:320, :320]
    rgb = np.stack((xx % 256, yy % 256, (xx + yy) % 256), -1).astype(np.uint8)
    k = np.array([[220.0, 0, 159.5], [0, 220.0, 159.5], [0, 0, 1]])
    rays = np.stack(((xx - 159.5) / 220, (yy - 159.5) / 220, np.ones_like(xx)), -1).reshape(-1, 3)
    transform = np.eye(4)
    transform[:3, 3] = [0.1, -0.05, 0.03]
    depth = np.full((320, 320), np.nan, np.float32)
    out, holes = first_order_depth_warp(rgb, depth, transform, k, rays)
    np.testing.assert_array_equal(out, rgb)
    assert not holes.any()


def test_recorded_depth_plane_SE3_warp_matches_independent_plane_homography():
    import cv2

    from g1_reference_spatial.augmentation import first_order_depth_warp

    yy, xx = np.mgrid[:320, :320]
    rgb = np.stack((xx / 2, yy / 2, (xx + yy) / 4), -1).astype(np.uint8)
    k = np.array([[220.0, 0, 159.5], [0, 220.0, 159.5], [0, 0, 1]])
    rays = np.stack(((xx - 159.5) / 220, (yy - 159.5) / 220, np.ones_like(xx)), -1).reshape(-1, 3)
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", [3, 7, -2], degrees=True).as_matrix()
    transform[:3, 3] = [0.08, -0.04, 0.05]
    plane = np.full((320, 320), 2.0, np.float32)
    h = k @ (transform[:3, :3] + np.outer(transform[:3, 3], [0.0, 0.0, 0.5])) @ np.linalg.inv(k)
    expected = cv2.warpPerspective(
        rgb,
        h,
        (320, 320),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(128, 128, 128),
    )
    actual, holes = first_order_depth_warp(rgb, plane, transform, k, rays)
    # Compare only rays with real source support throughout inverse refinement.
    # Neither the plane nor an unobserved depth is extended beyond the image.
    grid = np.stack((xx, yy), -1).astype(np.float64).reshape(-1, 1, 2)
    source_full = cv2.perspectiveTransform(grid, np.linalg.inv(h)).reshape(320, 320, 2)
    rotation_h = k @ transform[:3, :3] @ np.linalg.inv(k)
    source_rotation = cv2.perspectiveTransform(grid, np.linalg.inv(rotation_h)).reshape(320, 320, 2)
    support = (
        (source_full >= 1)
        & (source_full <= 318)
        & (source_rotation >= 1)
        & (source_rotation <= 318)
    ).all(-1)
    assert support.mean() > 0.65
    assert np.abs(actual[support].astype(float) - expected[support]).mean() < 0.05
    # A missing-depth background can still use the exact rotation homography.
    h = k @ transform[:3, :3] @ np.linalg.inv(k)
    expected = cv2.warpPerspective(
        rgb,
        h,
        (320, 320),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(128, 128, 128),
    )
    actual, holes = first_order_depth_warp(rgb, np.full_like(plane, np.nan), transform, k, rays)
    assert np.abs(actual.astype(float) - expected).mean() < 0.15 and 0 < holes.mean() < 0.3


def test_border_padding_separates_FOV_from_invalid_projection_and_keeps_true_pixels():
    import cv2

    from g1_reference_spatial.augmentation import first_order_depth_warp

    yy, xx = np.mgrid[:320, :320]
    rgb = np.stack((xx % 256, yy % 256, (xx + yy) % 256), -1).astype(np.uint8)
    k = np.array([[220.0, 0, 159.5], [0, 220.0, 159.5], [0, 0, 1.0]])
    rays = np.stack(((xx - 159.5) / 220, (yy - 159.5) / 220, np.ones_like(xx)), -1).reshape(-1, 3)
    t = np.eye(4)
    t[0, 3] = 0.36  # Exactly39.6pixel translation at2m.
    out, holes, diagnostic = first_order_depth_warp(
        rgb, np.full((320, 320), 2.0, np.float32), t, k, rays, diagnostics=True
    )
    assert 0.12 < diagnostic["border_fraction"] < 0.13
    assert diagnostic["invalid_fraction"] == 0
    assert np.all(out[holes] == 128)
    homography = k @ (t[:3, :3] + np.outer(t[:3, 3], [0, 0, 0.5])) @ np.linalg.inv(k)
    expected = cv2.warpPerspective(
        rgb,
        homography,
        (320, 320),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(128, 128, 128),
    )
    np.testing.assert_array_equal(out[:, 42:315], expected[:, 42:315])
    clamped, clamped_holes, clamped_diagnostic = first_order_depth_warp(
        rgb,
        np.full((320, 320), 2.0, np.float32),
        t,
        k,
        rays,
        diagnostics=True,
        replicate_border=True,
    )
    np.testing.assert_array_equal(clamped[:, :39], np.repeat(rgb[:, :1], 39, axis=1))
    np.testing.assert_array_equal(clamped[:, 42:315], expected[:, 42:315])
    assert clamped_diagnostic == diagnostic
    assert np.array_equal(clamped_holes, holes)
    # A real internal geometry failure cannot be relabeled as a camera border.
    t[:3, :3] = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    _, _, bad = first_order_depth_warp(
        rgb, np.ones((320, 320), np.float32), t, k, rays, diagnostics=True
    )
    assert bad["invalid_fraction"] > 0.99
    _, _, missing = first_order_depth_warp(
        rgb, np.full((320, 320), np.nan, np.float32), np.eye(4), k, rays, diagnostics=True
    )
    assert missing["invalid_fraction"] == 1
