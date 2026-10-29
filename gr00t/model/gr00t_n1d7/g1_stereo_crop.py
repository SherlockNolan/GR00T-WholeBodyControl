"""Explicit source-camera FOV contract; no change to legacy checkpoints."""

import numpy as np


PROFILE = "stereo_outer_square_v1"
CROPS = {"ego_left": [0, 0, 720, 720], "ego_right": [560, 0, 720, 720]}


def validate_profile(profile):
    if profile not in (None, "", PROFILE):
        raise ValueError("Unknown source-camera crop profile: " + str(profile))
    return profile or None


def crop_source(image, key, profile):
    if not validate_profile(profile):
        return image
    if key not in CROPS:
        raise ValueError("Crop contract requires named physical left/right eye")
    a = np.asarray(image)
    if a.ndim < 3 or a.shape[-1] != 3:
        raise ValueError("Expected channels-last RGB")
    h, w = a.shape[-3:-1]
    if (h, w) == (320, 320):
        return image  # Dataset/runtime has already applied this profile.
    if (h, w) != (720, 1280):
        raise ValueError(
            f"Expected native720x1280 or explicitly pre-cropped320square; got{a.shape}"
        )
    x, y, cw, ch = CROPS[key]
    return np.ascontiguousarray(a[..., y : y + ch, x : x + cw, :])
