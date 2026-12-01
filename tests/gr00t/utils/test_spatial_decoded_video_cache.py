import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from g1_reference_spatial.geometry import CONTRACT
from g1_reference_spatial.history_geometry import image_indices
from g1_reference_spatial.prepare_rgb import video_jobs
from g1_reference_spatial.video_cache import read_cached_frames, write_cache


class SpatialDecodedVideoCacheTest(unittest.TestCase):
    def test_sparse_frames_keep_source_indices_and_history_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "source.mp4"
            video.write_bytes(b"fixture")
            rgb = np.arange(3 * 4 * 4 * 3, dtype=np.uint8).reshape((3, 4, 4, 3))
            cache = root / "decoded"
            write_cache(video, cache, rgb, frame_indices=[0, 5, 13], decoder_version="fixture")
            with patch.dict(
                os.environ,
                {
                    "GROOT_DECODED_VIDEO_CACHE_ROOT": str(cache),
                    "GROOT_DECODED_VIDEO_CACHE_STRICT": "1",
                },
            ):
                actual = read_cached_frames(video, [13, 0, 0, 5], decoder_version="fixture")
                np.testing.assert_array_equal(actual, rgb[[2, 0, 0, 1]])
                actual[:] = 255
                np.testing.assert_array_equal(
                    read_cached_frames(video, [5], decoder_version="fixture"), rgb[[1]]
                )
                for missing in (1, 14):
                    with self.assertRaises(IndexError):
                        read_cached_frames(video, [missing], decoder_version="fixture")
                os.environ["GROOT_DECODED_VIDEO_CACHE_STRICT"] = "0"
                self.assertIsNone(read_cached_frames(video, [1], decoder_version="fixture"))

    def test_prepares_union_of_original_query_history_indices(self):
        manifest = Path("/fixture/manifest.train.jsonl")
        times = np.arange(50, dtype=np.float64) / 10
        indices = [0, 3, 11, 21, 44]
        rows = [
            {
                "query_times": times[group].tolist(),
                "images": {"mono": {"path": "ego.mp4", "timestamps": times.tolist()}},
            }
            for group in (indices[:3], indices[3:])
        ]
        expected = [
            image_indices(times, t, frames=CONTRACT.image_frames, period=CONTRACT.image_period)[0]
            for t in times[indices]
        ]
        [(video, count, actual)] = video_jobs(manifest, rows)
        self.assertEqual(video, manifest.parent / "ego.mp4")
        self.assertEqual(count, len(times))
        np.testing.assert_array_equal(actual, np.unique(expected))


if __name__ == "__main__":
    unittest.main()
