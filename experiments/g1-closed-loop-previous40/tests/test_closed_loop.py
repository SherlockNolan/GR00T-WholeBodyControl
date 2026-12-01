"""CPU contract/transport/identity regressions; no pretrained weights or GPU."""

import importlib.util
import json
import socket
import struct
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import checkpoint
from protocol import (
    AVAILABLE,
    EYES,
    GROUPS,
    MASK,
    PREVIOUS,
    action_response,
    decode,
    receive,
    send,
    wire_pack,
)
from suite import SCHEMA, freeze, validate


def observation():
    x = dict(
        video={eye: np.full((1, 3, 320, 320, 3), 10 + i, np.uint8) for i, eye in enumerate(EYES)},
        state={k: np.zeros((1, 3, w), np.float32) for k, w in GROUPS.items()},
        language={"task": [["move the bottle"]]},
    )
    x["state"]["measured_key_rot"][..., 3::4] = 1
    for eye in EYES:
        for t in range(3):
            x["video"][eye][:, t] += t * 2
    return x


def valid_action():
    x = np.zeros((60, 62), np.float32)
    x[:, 21:42:4] = 1
    return x


def test_exact_state_and_eye_history_order():
    x = observation()
    for i, k in enumerate(GROUPS):
        if k != "measured_key_rot":
            x["state"][k].fill(i + 0.5)
    out = decode(x)
    assert out["states"].shape == (3, 85)
    np.testing.assert_array_equal(
        out["states"], np.concatenate([x["state"][k][0] for k in GROUPS], -1)
    )
    assert [int(im[0, 0, 0]) for im in out["images"]] == [10, 12, 14, 11, 13, 15]
    assert out["previous"].shape == (40, 62) and not out["available"]


@pytest.mark.parametrize(
    "failure",
    [
        "mono",
        "wrong_size",
        "bgr_float",
        "state79",
        "history5",
        "nan",
        "nonunit",
        "partial_previous",
        "available_mask",
    ],
)
def test_reject_incompatible_wire(failure):
    x = observation()
    if failure == "mono":
        x["video"] = {"ego_view": x["video"]["ego_left"]}
    if failure == "wrong_size":
        x["video"]["ego_left"] = np.zeros((1, 3, 180, 320, 3), np.uint8)
    if failure == "bgr_float":
        x["video"]["ego_left"] = x["video"]["ego_left"].astype(np.float32)
    if failure == "state79":
        x["state"] = {"proprio": np.zeros((1, 5, 79))}
    if failure == "history5":
        x["state"]["wrist_pos"] = np.zeros((1, 5, 6))
    if failure == "nan":
        x["state"]["body_joint_pos"][0, 0, 0] = np.nan
    if failure == "nonunit":
        x["state"]["measured_key_rot"] *= 0.5
    if failure == "partial_previous":
        x["metadata"] = {PREVIOUS: np.zeros((1, 40, 62))}
    if failure == "available_mask":
        x["metadata"] = {
            PREVIOUS: valid_action()[None, :40],
            MASK: np.ones((1, 40), bool),
            AVAILABLE: np.array([[False]]),
        }
    with pytest.raises(ValueError):
        decode(x)


def test_previous40_preserved_no_second_anchor_transform():
    x = observation()
    p = valid_action()[:40]
    p[:, :18] = np.arange(18)[None] * 0.01
    x["metadata"] = {PREVIOUS: p[None], MASK: np.ones((1, 40), bool), AVAILABLE: np.array([[True]])}
    out = decode(x)
    np.testing.assert_array_equal(out["previous"], p)
    assert out["available"] and out["previous_mask"].all()


def test_partial_tcp_header_and_array_roundtrip():
    import pickle

    data = observation()
    payload = pickle.dumps(wire_pack(data))
    frame = struct.pack("!Q", len(payload)) + payload
    left, right = socket.socketpair()

    def transmit():
        with left:
            for b in frame[:8]:
                left.sendall(bytes([b]))
            left.sendall(frame[8:])

    thread = threading.Thread(target=transmit)
    thread.start()
    with right:
        result = receive(right)
    thread.join()
    np.testing.assert_array_equal(decode(result)["states"], decode(data)["states"])


@pytest.mark.parametrize("invalid", ["nan", "shape", "rotation"])
def test_output_validation(invalid):
    x = valid_action()
    if invalid == "nan":
        x[0, 0] = np.nan
    if invalid == "shape":
        x = x[:40]
    if invalid == "rotation":
        x[:, 18:42] = 0
    with pytest.raises(ValueError):
        action_response(x)


def suite_description(tmp_path):
    def put(name, text="content"):
        p = tmp_path / name
        p.write_text(text)
        return str(p)

    source = {
        k: put(k)
        for k in [
            "scene_mjcf_path",
            "scene_metadata_path",
            "task_plan_file",
            "initial_motion_file",
            "source_scene_mjcf_path",
        ]
    }
    p = put("prepared.json", json.dumps(source))
    low = put("tracker.onnx")
    put("config.yaml", "fixture: original tracker training config\n")
    put("tracker.onnx.abi.json", "{}")
    return dict(
        schema=SCHEMA,
        lowlevel=dict(path=low),
        camera_profiles={k: dict(path=put(k)) for k in EYES},
        cases=[
            dict(
                case_id="scene_a_seed1",
                task_id=1,
                scene_id="a",
                seed=1,
                task_semantic="bottle_to_box",
                prepared_manifest=dict(path=p),
            )
        ],
    )


def test_frozen_suite_rejects_changed_camera_or_motion(tmp_path):
    source = suite_description(tmp_path)
    frozen = freeze(source)
    assert validate(frozen) == frozen
    Path(source["camera_profiles"]["ego_left"]["path"]).write_text("camera changed")
    with pytest.raises(ValueError):
        validate(frozen)
    frozen = freeze(source)
    Path(
        json.loads(Path(source["cases"][0]["prepared_manifest"]["path"]).read_text())[
            "initial_motion_file"
        ]
    ).write_text("different robot spawn")
    with pytest.raises(ValueError):
        validate(frozen)


def test_suite_duplicate_scene_seed_rejected(tmp_path):
    d = suite_description(tmp_path)
    d["cases"].append(dict(d["cases"][0], case_id="other"))
    with pytest.raises(ValueError):
        freeze(d)


def test_runtime_overlay_is_private_and_pinned(tmp_path):
    from prepare_runtime import prepare

    base = tmp_path / "original"
    (base / "humanoidverse").mkdir(parents=True)
    (base / "untouched.txt").write_text("original")
    (base / "run_g1_groot_spatial_receding_v2.sh").write_text("original shell")
    out = prepare(base, tmp_path / "private")
    assert (out / "untouched.txt").is_symlink()
    assert (base / "run_g1_groot_spatial_receding_v2.sh").read_text() == "original shell"
    assert (out / "run_g1_groot_spatial_receding_v2.sh").read_text() != "original shell"
    assert prepare(base, out) == out
    (out / "run_g1_groot_spatial_receding_v2.sh").write_text("tampered")
    with pytest.raises(ValueError):
        prepare(base, out)


def native_config():
    return dict(
        g1_spatial_state_dim=85,
        g1_spatial_state_history=3,
        g1_spatial_absolute_previous40=True,
        g1_spatial_previous_chunk_conditioning=True,
        g1_spatial_previous40_condition_recipe=True,
        g1_spatial_self_forcing_anchor=True,
        g1_spatial_rtc_enabled=False,
        g1_spatial_rtc_action_prior=False,
        g1_spatial_residual_previous40=False,
        g1_spatial_rotation_flow_reference="identity",
        action_dim=62,
        action_chunk_size=60,
    )


def field():
    return dict(
        state_dim=85,
        state_history=3,
        uses_spatial_v2_mean_std=True,
        state_mean=[0] * 85,
        state_std=[1] * 85,
        action_mean=[0] * 62,
        action_std=[1] * 62,
    )


def test_psi_checkpoint_inspection_rejects_legacy_and_so3_mismatch(tmp_path):
    run = tmp_path / "run"
    ckpt = run / "checkpoints/ckpt_5000"
    ckpt.mkdir(parents=True)
    (ckpt / "model.safetensors").write_bytes(b"inspection-only fixture, never loaded")
    (run / "argv.txt").write_text("")
    cfg = dict(
        model=native_config(),
        data=dict(
            transform=dict(
                field=field(),
                repack=dict(
                    stereo_image_keys=[
                        "observation.images.ego_left",
                        "observation.images.ego_right",
                    ],
                    state_dim=85,
                    state_history=3,
                ),
                model=dict(resize=dict(size=[320, 320]), center_crop=dict(size=[320, 320])),
            )
        ),
    )
    p = run / "run_config.json"
    p.write_text(json.dumps(cfg))
    m = checkpoint.inspect(ckpt, "psi0")
    assert m["backbone"] == "psi0" and len(m["bindings"]) == 3
    cfg["model"]["g1_spatial_rotation_flow_reference"] = "measured"
    p.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        checkpoint.inspect(ckpt, "psi0")


def test_pi_checkpoint_native_config_is_authoritative(tmp_path):
    import torch

    c = native_config()
    n = dict(c, g1_spatial_stereo=True, action_horizon=60)
    ckpt = tmp_path / "checkpoint-5000"
    ckpt.mkdir()
    payload = dict(
        step=5000, native_config=n, baseline=dict(model=c, data=dict(transform=dict(field=field())))
    )
    torch.save(payload, ckpt / "training.pt")
    assert checkpoint.inspect(ckpt, "pi05")["backbone"] == "pi05"
    n["g1_spatial_state_history"] = 5
    torch.save(payload, ckpt / "training.pt")
    with pytest.raises(ValueError):
        checkpoint.inspect(ckpt, "pi05")


def test_gr00t_checkpoint_saved_processor_is_authoritative(tmp_path):
    cfg = dict(
        action_horizon=60,
        max_action_dim=62,
        state_history_length=3,
        g1_spatial_condition_dim=85,
        g1_spatial_query_anchor_source="reference_pelvis",
        g1_spatial_state_measured_sixpoint_pose=True,
        g1_spatial_state_body_joint_angles=True,
        g1_spatial_absolute_previous40=True,
        g1_spatial_previous_chunk_horizon=40,
        g1_spatial_previous_chunk_conditioning=True,
        g1_spatial_rtc_enabled=False,
        g1_spatial_rtc_action_prior=False,
        g1_spatial_rtc_soft_overlap=False,
        g1_spatial_self_forcing_anchor=True,
        g1_spatial_residual_previous40=False,
        num_inference_timesteps=4,
        g1_spatial_rotation_flow_reference="identity",
    )
    mods = dict(
        video=dict(modality_keys=list(EYES), delta_indices=[-2, -1, 0]),
        state=dict(modality_keys=list(GROUPS), delta_indices=[-2, -1, 0]),
    )
    proc = dict(
        processor_kwargs=dict(
            modality_configs=dict(new_embodiment=mods),
            g1_spatial_video_source_crop_profile="stereo_outer_square_v1",
            shortest_image_edge=320,
            crop_fraction=1,
        )
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "processor_config.json").write_text(json.dumps(proc))
    (tmp_path / "model.safetensors").write_bytes(b"inspection fixture")
    assert checkpoint.inspect(tmp_path, "gr00t")["backbone"] == "gr00t"
    mods["video"]["modality_keys"] = ["ego_view"]
    (tmp_path / "processor_config.json").write_text(json.dumps(proc))
    with pytest.raises(ValueError):
        checkpoint.inspect(tmp_path, "gr00t")


def test_native_psi_inference_uses_saved_affine_once():
    if json.loads((HERE / "backbone.json").read_text())["backbone"] != "psi0":
        pytest.skip("Psi0 adapter only")
    import torch

    import native_policy

    p = native_policy.Policy.__new__(native_policy.Policy)
    p.torch = torch
    p.device = "cpu"

    class Field:
        def normalize_state_func(self, x):
            return x + 3

        def normalize_action_func(self, x, valid_mask=None):
            return x + 7

        def reverse_call(self, x):
            return x - 2

    captured = {}

    class Model:
        def predict_action(self, **kw):
            captured.update(kw)
            return torch.as_tensor(valid_action()[None]) + 2

    p.field = Field()
    p.model = Model()
    sample = decode(observation())
    np.testing.assert_array_equal(p.infer(observation(), sample), valid_action())
    np.testing.assert_array_equal(captured["states"][0].numpy(), sample["states"] + 3)
    assert captured["num_inference_steps"] == 4
    assert [im.getpixel((0, 0))[0] for im in captured["observations"][0]] == [
        10,
        12,
        14,
        11,
        13,
        15,
    ]
    assert tuple(captured["g1_spatial_previous_chunk_available"].shape) == (1, 1)


def test_real_zmq_bridge_reset_infer_and_reject_old_input():
    import msgpack
    import msgpack_numpy as mnp
    import zmq

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    worker_port = listener.getsockname()[1]
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    received = []

    def fake_worker():
        with listener:
            conn, _ = listener.accept()
            with conn:
                while True:
                    try:
                        r = receive(conn)
                    except ConnectionError:
                        return
                    received.append(r["endpoint"])
                    send(
                        conn,
                        dict(evaluation_seed=r["seed"])
                        if r["endpoint"] == "reset"
                        else valid_action(),
                    )

    thread = threading.Thread(target=fake_worker, daemon=True)
    thread.start()
    process = subprocess.Popen(
        [
            sys.executable,
            str(HERE / "bridge.py"),
            "--port",
            str(port),
            "--worker-port",
            str(worker_port),
        ],
        start_new_session=True,
    )
    context = zmq.Context()
    peer = context.socket(zmq.REQ)
    peer.setsockopt(zmq.RCVTIMEO, 10000)
    peer.setsockopt(zmq.SNDTIMEO, 10000)
    peer.connect(f"tcp://127.0.0.1:{port}")

    def request(data):
        peer.send(msgpack.packb(data, default=mnp.encode, use_bin_type=True))
        return msgpack.unpackb(peer.recv(), object_hook=mnp.decode, raw=False)

    try:
        assert request(dict(endpoint="ping")) is True
        assert (
            request(dict(endpoint="reset", data=dict(options=dict(evaluation_seed=42))))[
                "evaluation_seed"
            ]
            == 42
        )
        result = request(dict(endpoint="get_action", data=dict(observation=observation())))
        np.testing.assert_array_equal(result[0]["future_heading_key_rot"], valid_action()[:, 18:42])
        bad = observation()
        bad["video"] = {"ego_view": bad["video"]["ego_left"]}
        assert "error" in request(dict(endpoint="get_action", data=dict(observation=bad)))
        assert received == ["reset", "infer"]
    finally:
        peer.close(linger=0)
        context.term()
        process.terminate()
        process.wait(timeout=10)
        thread.join(timeout=3)


def test_pi_shared_cache_and_policy_sampler():
    if json.loads((HERE / "backbone.json").read_text())["backbone"] != "pi05":
        pytest.skip("Pi0.5 sampler only")
    import torch

    repo = HERE.parents[1]
    base = repo / "scripts/g1_pi05_parity"
    sys.path[:0] = [str(base / "common"), str(base / "experiment")]
    from psi.models import g1_spatial_v2 as spatial
    from sample_previous40 import sample_current_previous40

    calls = []

    class Model:
        native = SimpleNamespace(
            config=SimpleNamespace(
                g1_spatial_previous40_condition_recipe=True,
                g1_spatial_rtc_enabled=False,
                g1_spatial_rtc_action_prior=False,
                g1_spatial_rotation_flow_reference="identity",
                g1_spatial_rotation_noise_std_rad=0.5,
            )
        )

        def __call__(self, **kw):
            calls.append(float(kw["timestep"][0]))
            return SimpleNamespace(action=torch.zeros_like(kw["action_samples"]))

    batch = dict(
        states=torch.zeros(1, 3, 85),
        input_ids=torch.zeros(1, 4, dtype=torch.long),
        attention_mask=torch.ones(1, 4, dtype=torch.bool),
        pixel_values=torch.zeros(1, 6, 3, 224, 224),
        **{
            spatial.RESIDUAL_PREVIOUS_ACTION_KEY: torch.zeros(1, 40, 62),
            spatial.RESIDUAL_PREVIOUS_MASK_KEY: torch.zeros(1, 40, dtype=torch.bool),
            spatial.RESIDUAL_PREVIOUS_AVAILABLE_KEY: torch.zeros(1, 1, dtype=torch.bool),
        },
    )
    norm = SimpleNamespace(reverse_call=lambda x: x)
    torch.manual_seed(7)
    x = sample_current_previous40(Model(), batch, norm)
    torch.manual_seed(7)
    y = sample_current_previous40(Model(), batch, norm)
    torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert calls == [1000, 750, 500, 250] * 2
    torch.testing.assert_close(
        torch.linalg.vector_norm(x[..., 18:42].reshape(1, 60, 6, 4), dim=-1), torch.ones(1, 60, 6)
    )
    with pytest.raises(ValueError):
        sample_current_previous40(Model(), batch, norm, num_steps=10)


def test_supplied_calibration_profiles_load_with_pinned_camera_code():
    path = HERE / "runtime_overlay/humanoidverse/deploy_gripper/real_deploy_camera.py"
    spec = importlib.util.spec_from_file_location("pinned_camera", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for side in ["left", "right"]:
        p = module.load_profile(HERE / f"cameras/camera_{side}_hd720.json")
        assert p["source_camera"] == "head_camera_" + side
        assert p["video_source_crop_profile"] == "stereo_outer_square_v1"


def test_reset_matches_proven_gr00t_deterministic_flags(monkeypatch):
    import os
    import random

    import torch

    from determinism import seed_everything

    old = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    calls = []
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: calls.append(seed))
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    try:
        seed_everything(123)
        first = (random.random(), float(np.random.rand()), torch.randn(3))
        seed_everything(123)
        assert random.random() == first[0] and float(np.random.rand()) == first[1]
        torch.testing.assert_close(torch.randn(3), first[2], rtol=0, atol=0)
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert calls and set(calls) == {123}
    finally:
        torch.use_deterministic_algorithms(old[0], warn_only=old[1])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = old[2:4]
        random.setstate(old[4])
        np.random.set_state(old[5])
        torch.set_rng_state(old[6])


def test_suite_requires_and_binds_original_lowlevel_config(tmp_path):
    source = suite_description(tmp_path)
    frozen = freeze(source)
    assert frozen["lowlevel"]["training_config_sha256"]
    (tmp_path / "config.yaml").write_text("changed actuator gains")
    with pytest.raises(ValueError):
        validate(frozen)
    (tmp_path / "config.yaml").unlink()
    with pytest.raises(FileNotFoundError):
        freeze(source)
