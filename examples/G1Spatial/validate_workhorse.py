#!/usr/bin/env python3
"""CPU geometry, actual DiT backward/inference and RTC/checkpoint canaries.

--minimal-env bypasses ONLY gr00t.model's eager pipeline/vision imports. It
loads the actual model modules and actual diffusers DiT, with no fake network.
This does not claim a full VLM, real-data training, or physical rollout test.
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimal-env", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.minimal_env:
        namespace = ModuleType("gr00t.model")
        namespace.__path__ = [str(Path(__file__).resolve().parents[2] / "gr00t/model")]
        sys.modules["gr00t.model"] = namespace
    from gr00t.data.state_action.g1_workhorse import (
        CONTRACT,
        backward_history_drift,
        build_sample,
        image_indices,
        pack_poses,
        rotation_from_6d,
        rotation_to_6d,
        unpack_poses,
    )
    from gr00t.data.workhorse_dataset import WorkhorseDataset, WorkhorseNormalizer
    from gr00t.model.modules.g1_workhorse import G1WorkhorseActionHead, integrate_flow
    from gr00t.policy.g1_workhorse_runtime import (
        CameraHistory,
        WorldChunk,
        rtc_prior,
        world_to_legacy_action62,
    )

    def episode():
        times = np.arange(201) * 0.02
        p = np.zeros((201, 6, 3))
        p[..., 2] = np.arange(6)[None] * 0.1 + 0.8
        p[..., 0] = times[:, None] * 0.2 + np.arange(6)[None] * 0.12
        q = np.broadcast_to([0.0, 0.0, 0.0, 1.0], (201, 6, 4)).copy()
        u = np.zeros((201, 20))
        cp = p[:, 0] + [0.1, 0.05, 0.5]
        cq = Rotation.from_euler(
            "xyz", np.stack((times * 0.03, times * 0.1 + 0.2, times * 0.04), -1)
        ).as_quat()
        data = dict(camera_times=times, camera_positions=cp, camera_quaternions=cq)
        for prefix in ("measured", "command"):
            data.update(
                {
                    f"{prefix}_times": times,
                    f"{prefix}_positions": p.copy(),
                    f"{prefix}_quaternions": q.copy(),
                    f"{prefix}_controls": u.copy(),
                }
            )
        return data

    def config():
        return SimpleNamespace(
            max_state_dim=78,
            state_history_length=CONTRACT.state_frames,
            max_action_dim=74,
            action_horizon=CONTRACT.horizon,
            num_inference_timesteps=10,
            g1_workhorse_camera_reference="left_optical",
            diffusion_model_cfg=dict(
                positional_embeddings=None,
                num_layers=2,
                num_attention_heads=4,
                attention_head_dim=8,
                norm_type="ada_norm",
                dropout=0.0,
                final_dropout=False,
                output_dim=32,
                interleave_self_attention=True,
            ),
            backbone_embedding_dim=32,
            input_embedding_dim=32,
            hidden_size=32,
            max_num_embodiments=1,
            use_vlln=True,
            num_timestep_buckets=1000,
        )

    class ContractTests(unittest.TestCase):
        def test_dense_rgb_dataset_contract_and_physical_eye_order(self):
            class Formatter:
                chat_template = "test"

                def apply_chat_template(self, conversation, **kwargs):
                    return " ".join(v.get("text", "IMAGE") for v in conversation[0]["content"])

            normalizer = WorkhorseNormalizer.fit([build_sample(episode(), 0.9)])
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                np.savez(root / "dense.npz", **episode())
                row = dict(
                    contract=CONTRACT.version,
                    calibration_sha256="a" * 64,
                    crop_profile="stereo_outer_square_v1",
                    dense_npz="dense.npz",
                    language="Place the bottle in the bin.",
                    query_times=[0.9],
                    embodiment_id=0,
                    images={},
                )
                for eye, base in (("left", 10), ("right", 100)):
                    frames = np.stack(
                        [np.full((320, 320, 3), base + i, np.uint8) for i in range(4)]
                    )
                    np.save(root / f"{eye}.npy", frames)
                    row["images"][eye] = dict(
                        path=f"{eye}.npy", physical_eye=eye, timestamps=[0.0, 0.3, 0.6, 0.9]
                    )
                manifest = root / "manifest.jsonl"
                manifest.write_text(json.dumps(row) + "\n")
                dataset = WorkhorseDataset(
                    manifest,
                    calibration_sha256="a" * 64,
                    processor=SimpleNamespace(processor=Formatter()),
                    normalizer=normalizer,
                )
                sample = dataset[0]
                self.assertEqual(sample["state"].shape, (13, 78))
                self.assertEqual(sample["action"].shape, (45, 74))
                self.assertIn("t=-0.900s left camera", sample["vlm_content"]["text"])
                values = [int(image[0, 0, 0]) for image in sample["vlm_content"]["images"]]
                self.assertEqual(values, [10, 100, 11, 101, 12, 102, 13, 103])
                row["images"]["right"]["physical_eye"] = "left"
                manifest.write_text(json.dumps(row) + "\n")
                with self.assertRaisesRegex(ValueError, "physical eye"):
                    WorkhorseDataset(manifest, calibration_sha256="a" * 64)

        def test_rotation6d_roundtrip(self):
            r = Rotation.random(100, random_state=3).as_matrix()
            np.testing.assert_allclose(rotation_from_6d(rotation_to_6d(r)), r, atol=1e-12)
            zero = rotation_from_6d(np.zeros((2, 6)))
            np.testing.assert_allclose(
                zero @ np.swapaxes(zero, -1, -2), np.broadcast_to(np.eye(3), zero.shape)
            )

        def test_camera_action_world_roundtrip(self):
            sample = build_sample(episode(), 1.2)
            p, q, u = unpack_poses(
                sample["action"], sample["anchor_position"], sample["anchor_quaternion"]
            )
            np.testing.assert_allclose(
                p[..., 0],
                sample["action_times"][:, None] * 0.2 + np.arange(6)[None] * 0.12,
                atol=1e-7,
            )
            np.testing.assert_allclose(
                Rotation.from_quat(q.reshape(-1, 4)).as_matrix(),
                np.broadcast_to(np.eye(3), (CONTRACT.horizon * 6, 3, 3)),
                atol=1e-7,
            )
            np.testing.assert_allclose(
                pack_poses(p, q, u, sample["anchor_position"], sample["anchor_quaternion"]),
                sample["action"],
                atol=1e-7,
            )

        def test_same_physical_motion_in_another_camera(self):
            sample = build_sample(episode(), 1.2)
            p, q, u = unpack_poses(
                sample["action"], sample["anchor_position"], sample["anchor_quaternion"]
            )
            new_p, new_q = [1.0, 2.0, 1.3], Rotation.from_euler("xyz", [0.3, -0.5, 0.7]).as_quat()
            other = pack_poses(p, q, u, new_p, new_q)
            p2, q2, _ = unpack_poses(other, new_p, new_q)
            np.testing.assert_allclose(p2, p, atol=2e-7)
            np.testing.assert_allclose(
                Rotation.from_quat(q2.reshape(-1, 4)).as_matrix(),
                Rotation.from_quat(q.reshape(-1, 4)).as_matrix(),
                atol=2e-7,
            )

        def test_training_online_state_identical(self):
            data = episode()
            history = CameraHistory()
            for i, t in enumerate(data["measured_times"][:61]):
                history.append(
                    t,
                    data["measured_positions"][i],
                    data["measured_quaternions"][i],
                    data["measured_controls"][i],
                    data["camera_positions"][i],
                    data["camera_quaternions"][i],
                )
            online, offline = history.observation(1.2), build_sample(data, 1.2)
            np.testing.assert_allclose(offline["state_times"], np.arange(13) * 0.1, atol=1e-12)
            self.assertAlmostEqual(offline["state_times"][-1] - offline["state_times"][0], 1.2)
            np.testing.assert_array_equal(online["state"], offline["state"])
            np.testing.assert_array_equal(online["state_valid"], offline["state_valid"])
            self.assertFalse(
                np.allclose(offline["anchor_position"], data["measured_positions"][60, 0])
            )
            expected = (
                Rotation.from_quat(data["camera_quaternions"][60]).inv().apply([0.0, 0.0, -1.0])
            )
            np.testing.assert_allclose(offline["state"][-1, 54:57], expected, atol=1e-7)

        def test_sparse_measured_state_rejected(self):
            data = episode()
            for key in list(data):
                if key.startswith("measured_"):
                    data[key] = data[key][::20]
            with self.assertRaisesRegex(ValueError, "Dense measured"):
                build_sample(data, 1.2)

        def test_no_future_rgb_or_state(self):
            times = np.arange(201) * 0.02
            ids, valid = image_indices(times, 1.2)
            np.testing.assert_array_equal(ids, [15, 30, 45, 60])
            self.assertTrue(valid.all())
            with self.assertRaises(ValueError):
                build_sample(episode(), 3.3)
            first = build_sample(episode(), 0.0)
            np.testing.assert_array_equal(first["state_valid"], [False] * 12 + [True])

        def test_drift_camera_identity_at_t0(self):
            data = episode()
            p, q, u, transforms = backward_history_drift(
                data["measured_positions"][:9],
                data["measured_quaternions"][:9],
                data["measured_controls"][:9],
                data["camera_positions"][:9],
                data["camera_quaternions"][:9],
                rng=np.random.default_rng(4),
                translation_step_m=0.01,
                rotation_step_rad=0.01,
            )
            np.testing.assert_array_equal(p[-1], data["measured_positions"][8])
            np.testing.assert_array_equal(transforms[-1], np.eye(4))
            np.testing.assert_allclose(
                p[0],
                (transforms[0, :3, :3] @ data["measured_positions"][0].T).T + transforms[0, :3, 3],
            )

        def test_rtc_reexpresses_world_and_masks_invalid_tail(self):
            first = build_sample(episode(), 1.0)
            previous = WorldChunk.from_action(
                first["action"],
                observation_time=1.0,
                camera_position=first["anchor_position"],
                camera_quaternion=first["anchor_quaternion"],
            )
            current = build_sample(episode(), 1.2)
            prior, weights = rtc_prior(
                previous,
                t0=1.2,
                camera_position=current["anchor_position"],
                camera_quaternion=current["anchor_quaternion"],
                committed_until=1.4,
            )
            p, _, _ = unpack_poses(prior, current["anchor_position"], current["anchor_quaternion"])
            np.testing.assert_allclose(
                p[:20], previous.sample(current["action_times"][:20])[0], atol=1e-7
            )
            self.assertTrue((weights[:10] == 1).all())
            self.assertEqual(weights[-1], 0.0)
            self.assertIsNone(
                rtc_prior(
                    None, t0=1.2, camera_position=None, camera_quaternion=None, committed_until=1.4
                )
            )

        def test_divergent_six_point_reference_is_rejected_before_tracker(self):
            sample = build_sample(episode(), 1.2)
            action = sample["action"].copy()
            action[20, 0] = 5.1
            with self.assertRaisesRegex(ValueError, "5m"):
                WorldChunk.from_action(
                    action,
                    observation_time=1.2,
                    camera_position=sample["anchor_position"],
                    camera_quaternion=sample["anchor_quaternion"],
                )

        def test_singular_rotation_reference_is_rejected_before_tracker(self):
            sample = build_sample(episode(), 1.2)
            action = sample["action"].copy()
            # First link's two rotation6d columns: identity then180deg yaw.
            action[:, 18:24] = [1, 0, 0, 0, 1, 0]
            action[20, 18:24] = [-1, 0, 0, 0, -1, 0]
            with self.assertRaisesRegex(ValueError, "angular step"):
                WorldChunk.from_action(
                    action,
                    observation_time=1.2,
                    camera_position=sample["anchor_position"],
                    camera_quaternion=sample["anchor_quaternion"],
                )

        def test_tracker_skips_expired_prefix(self):
            sample = build_sample(episode(), 1.2)
            chunk = WorldChunk.from_action(
                sample["action"],
                observation_time=1.2,
                camera_position=sample["anchor_position"],
                camera_quaternion=sample["anchor_quaternion"],
            )
            times, p, q, u = chunk.executable_window(1.48)
            self.assertAlmostEqual(times[0], 1.48)
            np.testing.assert_allclose(p[0, 0, 0], 1.48 * 0.2, atol=1e-7)
            old = world_to_legacy_action62(p, q, u, [1.0, 2.0, 100.0], 0.4)
            np.testing.assert_allclose(old[:, 2], p[:, 0, 2], atol=1e-7)
            with self.assertRaises(ValueError):
                chunk.executable_window(2.5)

        def test_45_ticks_cover_300ms_inference_and_replan_with_tracker_lookahead(self):
            self.assertEqual(CONTRACT.horizon, 45)
            self.assertAlmostEqual(CONTRACT.replan_period, 0.3)
            first = build_sample(episode(), 1.0)
            chunk = WorldChunk.from_action(
                first["action"],
                observation_time=1.0,
                camera_position=first["anchor_position"],
                camera_quaternion=first["anchor_quaternion"],
            )
            # At 300ms inference delay, the next result arrives 600ms after t0.
            # Existing tracker still needs its next ten20ms commands then.
            times, _, _, _ = chunk.executable_window(1.0 + 0.3 + CONTRACT.replan_period)
            self.assertAlmostEqual(times[-1], 1.78)
            self.assertAlmostEqual(chunk.times[-1] - times[-1], 0.1)
            current = build_sample(episode(), 1.3)
            prior, weights = rtc_prior(
                chunk,
                t0=1.3,
                camera_position=current["anchor_position"],
                camera_quaternion=current["anchor_quaternion"],
                committed_until=1.6,
            )
            self.assertEqual(prior.shape, (45, 74))
            valid = chunk.sample(current["action_times"])[3]
            self.assertEqual(int(valid.sum()), 30)
            self.assertTrue((weights[:15] == 1).all())
            self.assertTrue((weights[30:] == 0).all())
            phase = (np.arange(15, 30) - 15) / 15
            expected = 1 - phase**3 * (10 - 15 * phase + 6 * phase**2)
            np.testing.assert_allclose(weights[15:30], expected, atol=1e-7)
            self.assertGreater(weights[29], 0)  # Attend to the full real overlap.

        def test_normalization_is_shared_and_preserves_rotations(self):
            samples = [build_sample(episode(), t) for t in [0.0, 0.4, 1.0, 1.2]]
            normalizer = WorkhorseNormalizer.fit(samples)
            for key in ("state", "action"):
                value = samples[-1][key]
                normalized = normalizer.normalize(key, value)
                np.testing.assert_allclose(
                    normalizer.denormalize(key, normalized), value, atol=2e-7
                )
                np.testing.assert_array_equal(normalized[..., 18:54], value[..., 18:54])

        def test_flow_inpainting_committed_prefix(self):
            noise, prior = (
                torch.randn(2, CONTRACT.horizon, 74),
                torch.randn(2, CONTRACT.horizon, 74),
            )
            weights = torch.zeros(2, CONTRACT.horizon)
            weights[:, :8] = 1
            out = integrate_flow(
                lambda x, t: torch.zeros_like(x), noise, prior=prior, weights=weights
            )
            # The irreversible prefix is exactly the previously accepted plan.
            torch.testing.assert_close(out[:, :8], prior[:, :8], rtol=0, atol=0)
            torch.testing.assert_close(out[:, 8:], noise[:, 8:], rtol=0, atol=0)

        def test_actual_dit_backward_inference_and_checkpoint(self):
            torch.manual_seed(3)
            head = G1WorkhorseActionHead(config())
            backbone = dict(
                backbone_features=torch.randn(2, 5, 32),
                backbone_attention_mask=torch.tensor([[1, 1, 1, 0, 0]] * 2),
            )
            inputs = dict(
                state=torch.randn(2, CONTRACT.state_frames, 78),
                state_valid=torch.ones(2, CONTRACT.state_frames, dtype=torch.bool),
                action=torch.randn(2, CONTRACT.horizon, 74),
                action_mask=torch.ones(2, CONTRACT.horizon, 74),
                embodiment_id=torch.zeros(2, dtype=torch.long),
            )
            loss = head(backbone, inputs)["loss"]
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            for name, p in head.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
            head.eval()
            noise = torch.randn(2, CONTRACT.horizon, 74)
            out = head.get_action(backbone, inputs, {"initial_noise": noise})["action_pred"]
            self.assertEqual(tuple(out.shape), (2, 45, 74))
            altered = dict(backbone)
            altered["backbone_features"] = backbone["backbone_features"].clone()
            altered["backbone_features"][:, 3:] = 10000.0 * torch.randn(2, 2, 32)
            masked = head.get_action(altered, inputs, {"initial_noise": noise})["action_pred"]
            torch.testing.assert_close(masked, out, atol=1e-6, rtol=1e-5)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "head.pt"
                torch.save(head.state_dict(), path)
                restored = G1WorkhorseActionHead(config()).eval()
                restored.load_state_dict(torch.load(path, weights_only=True))
                repeat = restored.get_action(backbone, inputs, {"initial_noise": noise})[
                    "action_pred"
                ]
                torch.testing.assert_close(repeat, out, atol=0, rtol=0)

        def test_legacy_previous_flags_fail_closed(self):
            bad = config()
            bad.g1_spatial_previous_chunk_conditioning = True
            with self.assertRaisesRegex(ValueError, "previous_chunk"):
                G1WorkhorseActionHead(bad)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = dict(
        tests=result.testsRun,
        failures=len(result.failures),
        errors=len(result.errors),
        passed=result.wasSuccessful(),
        actual_dit=True,
        device="cpu",
        full_vlm_training_tested=False,
        physical_rollout_tested=False,
        contract=CONTRACT.to_dict(),
    )
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
