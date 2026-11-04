#!/usr/bin/env python3
"""CPU checks for the new Workhorse history path; no legacy noise dependency."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from gr00t.data.state_action.g1_workhorse import CONTRACT, rotation_from_6d
from gr00t.data.workhorse_augmentation import (
    AugmentationPlan,
    WorkhorseAugmentationConfig,
    WorkhorseHistoryAugmenter,
    first_order_depth_warp,
    project_rgbd,
)
from gr00t.data.workhorse_dataset import WorkhorseDataset, WorkhorseNormalizer
import numpy as np
from workhorse_augmentation_fixture import fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    config = replace(
        WorkhorseAugmentationConfig(), history_mask_probability=0, link_mask_probability=0
    )

    class Checks(unittest.TestCase):
        def setUp(self):
            self.episode, self.sample, self.images, self.depth, self.labels, self.times = fixture()
            self.augmenter = WorkhorseHistoryAugmenter(args.calibration, config)

        def apply(self, **kw):
            values = dict(
                image_times=self.times,
                episode=self.episode,
                rng=np.random.default_rng(17),
                depth=self.depth,
                plan=AugmentationPlan(True, True, False),
            )
            values.update(kw)
            return self.augmenter.apply(self.sample, self.images, **values)

        def test_clean_path_exact_identity(self):
            state, rgb, metadata = self.apply(plan=AugmentationPlan(False), depth=None)
            self.assertIs(state, self.sample)
            self.assertIs(rgb, self.images)
            self.assertFalse(metadata["active"])

        def test_latest_state_and_gt_and_anchor_unchanged(self):
            old_state = self.sample["state"].copy()
            old_images = self.images.copy()
            for value in self.sample.values():
                if isinstance(value, np.ndarray):
                    value.setflags(write=False)
            out, rgb, meta = self.apply()
            self.assertTrue(meta["drift_applied"])
            np.testing.assert_array_equal(out["state"][-1], old_state[-1])
            np.testing.assert_array_equal(out["state"][:, 58:], old_state[:, 58:])
            self.assertGreater(np.max(np.abs(out["state"][:-1] - old_state[:-1])), 1e-5)
            np.testing.assert_array_equal(out["action"], self.sample["action"])
            np.testing.assert_array_equal(out["anchor_position"], self.sample["anchor_position"])
            np.testing.assert_array_equal(
                out["anchor_quaternion"], self.sample["anchor_quaternion"]
            )
            np.testing.assert_array_equal(rgb[-1], self.images[-1])
            np.testing.assert_array_equal(self.images, old_images)

        def test_rotation_and_gravity_stay_valid(self):
            out, _, _ = self.apply()
            r = rotation_from_6d(out["state"][:, 18:54].reshape(-1, 6))
            np.testing.assert_allclose(
                r @ np.swapaxes(r, -1, -2), np.broadcast_to(np.eye(3), r.shape), atol=1e-6
            )
            np.testing.assert_allclose(
                np.linalg.norm(out["state"][:, 54:57], axis=-1), 1.0, atol=1e-6
            )

        def test_backward_walk_is_identity_at_current_time(self):
            state, body, parts = self.augmenter.drift_history(self.sample, np.random.default_rng(5))
            np.testing.assert_array_equal(body[-1], np.eye(4))
            np.testing.assert_array_equal(parts[-1], np.broadcast_to(np.eye(4), (6, 4, 4)))
            np.testing.assert_array_equal(state[-1], self.sample["state"][-1])
            self.assertGreater(np.max(np.abs(body[0] - np.eye(4))), 0)

        def test_identity_rgbd_projection_exact(self):
            eye = 0
            out, holes = project_rgbd(
                self.images[0, eye],
                self.depth[0, eye],
                self.labels[0, eye],
                (np.broadcast_to(np.eye(4), (6, 4, 4)), self.augmenter.intrinsics[eye]),
                self.augmenter.rays[eye],
            )
            np.testing.assert_array_equal(out, self.images[0, eye])
            self.assertFalse(holes.any())

        def test_paper_first_order_identity_and_known_translation(self):
            k = self.augmenter.intrinsics[0]
            identity = np.eye(4)
            out, holes = first_order_depth_warp(
                self.images[0, 0], self.depth[0, 0], identity, k, self.augmenter.rays[0]
            )
            np.testing.assert_array_equal(out, self.images[0, 0])
            self.assertFalse(holes.any())
            identity[0, 3] = 4.0 / k[0, 0]
            out, holes = first_order_depth_warp(
                self.images[0, 0], self.depth[0, 0], identity, k, self.augmenter.rays[0]
            )
            np.testing.assert_array_equal(out[:, 2:], self.images[0, 0, :, :-2])
            self.assertTrue(holes[:, :2].all())

        def test_depth_units_and_exact_calibrated_outer_crop(self):
            from gr00t.data.workhorse_rgbd import read_depth

            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                plane = np.broadcast_to(
                    np.arange(1280, dtype=np.uint16)[None, :] + 1000, (720, 1280)
                ).copy()
                np.save(root / "depth.npy", plane[None])
                spec = dict(path="depth.npy", convention="optical_z", unit="mm")
                for eye, offset in [("left", 0), ("right", 560)]:
                    data = read_depth(root, spec, np.array([0]), 1, eye, np.array([True]))
                    ids = np.rint((np.arange(320) + 0.5) * 720 / 320 - 0.5).astype(int) + offset
                    np.testing.assert_allclose(data[0, 0], (1000 + ids) * 0.001, atol=1e-6)

        def test_per_frame_lossless_depth_png_and_no_current_read(self):
            import cv2
            from gr00t.data.workhorse_rgbd import read_depth, validate_depth_source

            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                cv2.imwrite(str(root / "past.png"), np.full((320, 320), 2500, np.uint16))
                cv2.imwrite(str(root / "now.png"), np.full((320, 320), 3000, np.uint16))
                spec = dict(paths=["past.png", "now.png"], convention="optical_z", unit="mm")
                validate_depth_source(root, spec, 2)
                result = read_depth(
                    root, spec, np.array([0, 1]), 2, "left", np.array([True, False])
                )
                np.testing.assert_array_equal(result[0], 2.5)
                np.testing.assert_array_equal(result[1], 1.0)

        def test_euclidean_range_is_not_silently_treated_as_z(self):
            from gr00t.data.workhorse_rgbd import depth_scale

            with self.assertRaisesRegex(ValueError, "optical Z"):
                depth_scale(dict(convention="distance_to_camera", unit="m"))
            with self.assertRaises(ValueError):
                depth_scale(dict(convention="optical_z_m", unit="mm"))

        def test_analytic_camera_translation_pixel_shift(self):
            k = self.augmenter.intrinsics[0]
            transform = np.broadcast_to(np.eye(4), (6, 4, 4)).copy()
            transform[:, 0, 3] = 2.0 * 2.0 / k[0, 0]  # Exactly +2pixels at optical depth2m.
            out, holes = project_rgbd(
                self.images[0, 0],
                self.depth[0, 0],
                np.zeros((320, 320), np.uint8),
                (transform, k),
                self.augmenter.rays[0],
            )
            np.testing.assert_array_equal(out[:, 2:], self.images[0, 0, :, :-2])
            self.assertTrue(holes[:, :2].all())

        def test_missing_depth_fails_no_state_only_noise(self):
            with self.assertRaisesRegex(ValueError, "no state-only fallback"):
                self.apply(depth=None)

        def test_bad_reprojection_rolls_back_state_and_rgb_together(self):
            out, rgb, meta = self.apply(depth=np.zeros_like(self.depth))
            self.assertTrue(meta["drift_rejected"])
            self.assertFalse(meta["drift_applied"])
            np.testing.assert_array_equal(out["state"], self.sample["state"])
            np.testing.assert_array_equal(rgb, self.images)

        def test_photometric_shared_across_history_and_eyes(self):
            out, rgb, _ = self.apply(plan=AugmentationPlan(True, False, True), depth=None)
            for frame in range(4):
                for eye in range(2):
                    np.testing.assert_array_equal(rgb[frame, eye], rgb[0, 0])
            self.assertFalse(np.array_equal(rgb, self.images))
            np.testing.assert_array_equal(out["state"], self.sample["state"])

        def test_history_mask_keeps_current_observation(self):
            self.augmenter = WorkhorseHistoryAugmenter(
                args.calibration, replace(config, history_mask_probability=1.0)
            )
            out, _, _ = self.apply(plan=AugmentationPlan(True, False, False), depth=None)
            self.assertTrue(out["state_valid"][-1])
            self.assertFalse(out["state_valid"][:-1].any())
            np.testing.assert_array_equal(out["state"][-1], self.sample["state"][-1])

        def test_optional_parts_are_opt_in(self):
            self.augmenter = WorkhorseHistoryAugmenter(
                args.calibration, replace(config, rigid_part_reprojection=True)
            )
            with self.assertRaisesRegex(ValueError, "part labels"):
                self.apply()
            _, _, meta = self.apply(labels=self.labels)
            self.assertTrue(meta["drift_applied"])

        def test_dataset_integration_depth_only_and_no_legacy_code(self):
            class Processor:
                chat_template = "test"

                def apply_chat_template(self, conversation, **kwargs):
                    return "test"

            import hashlib

            calibration_hash = hashlib.sha256(args.calibration.read_bytes()).hexdigest()
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                np.savez(root / "dense.npz", **self.episode)
                row = dict(
                    contract=CONTRACT.version,
                    calibration_sha256=calibration_hash,
                    crop_profile="stereo_outer_square_v1",
                    dense_npz="dense.npz",
                    language="Move the bottle.",
                    query_times=[0.9],
                    embodiment_id=0,
                    images={},
                )
                for i, eye in enumerate(("left", "right")):
                    np.save(root / f"{eye}.npy", self.images[:, i])
                    np.save(root / f"{eye}_depth.npy", self.depth[:, i].astype(np.float16))
                    row["images"][eye] = dict(
                        path=f"{eye}.npy",
                        physical_eye=eye,
                        timestamps=[0.0, 0.3, 0.6, 0.9],
                        depth=dict(path=f"{eye}_depth.npy", convention="optical_z_m"),
                    )
                path = root / "manifest.jsonl"
                path.write_text(json.dumps(row) + "\n")
                dataset = WorkhorseDataset(
                    path,
                    calibration_sha256=calibration_hash,
                    processor=SimpleNamespace(processor=Processor()),
                    normalizer=WorkhorseNormalizer.fit([self.sample]),
                )
                baseline = dataset[0]
                dataset.enable_augmentation(args.calibration, config)
                augmented = dataset[0]
                self.assertTrue(dataset.last_augmentation_metadata["drift_applied"])
                np.testing.assert_array_equal(augmented["action"], baseline["action"])
                np.testing.assert_array_equal(augmented["state"][-1], baseline["state"][-1])
                self.assertEqual(augmented["state"].shape, (13, 78))
                self.assertEqual(augmented["action"].shape, (45, 74))
                source = Path(__file__).parents[2] / "gr00t/data/workhorse_augmentation.py"
                self.assertNotIn("g1_state_noise", source.read_text())

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    )
    report = dict(
        passed=result.wasSuccessful(),
        tests=result.testsRun,
        failures=len(result.failures),
        errors=len(result.errors),
    )
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
