"""Calibrated native Gaussian history walk; no new per-sample generator."""

import math
from dataclasses import replace

SUPPORT_SECONDS = 0.6
STEP_SECONDS = 0.02
STEPS = 30
TRANSLATION_ENDPOINT_RMS_M = 0.10
TRANSLATION_LIMIT_M = 0.12
ROTATION_NOMINAL_ENDPOINT_RMS_RAD = math.radians(5)
ROTATION_LIMIT_RAD = math.radians(5)


def clipped_endpoint_second_moment(axis_sigma, limit):
    """E[min(||N(0,sigma²I3)||, L)²], including the radial hard cap."""
    y = (limit / axis_sigma) ** 2
    boundary = math.sqrt(2 * y / math.pi) * math.exp(-y / 2)
    cdf3 = math.erf(math.sqrt(y / 2)) - boundary
    cdf5 = cdf3 - y * boundary / 3
    return 3 * axis_sigma**2 * cdf5 + limit**2 * (1 - cdf3)


def translation_step_axis_sigma():
    # Solve once during dataset setup. Plain10cm/sqrt(3N) would undershoot
    # the endpoint after the requested12cm cap; account for that truncation.
    low, high = 1e-6, TRANSLATION_LIMIT_M * 10
    for _ in range(70):
        mid = (low + high) / 2
        if clipped_endpoint_second_moment(mid, TRANSLATION_LIMIT_M) < TRANSLATION_ENDPOINT_RMS_M**2:
            low = mid
        else:
            high = mid
    return (low + high) / (2 * math.sqrt(STEPS))


TRANSLATION_STEP_AXIS_SIGMA_M = translation_step_axis_sigma()
ROTATION_STEP_AXIS_SIGMA_RAD = ROTATION_NOMINAL_ENDPOINT_RMS_RAD / math.sqrt(3 * STEPS)


def configure_history_walk(config):
    # Native implementation scales its100ms reference sigma by sqrt(dt/.1).
    reference_scale = math.sqrt(STEP_SECONDS / 0.1)
    return replace(
        config,
        image_random_walk=False,
        history_mask_probability=0,
        allow_observation_border_padding=True,
        replicate_observation_border=True,
        maximum_border_fraction=1.0,
        link_mask_probability=0,
        body_translation_step_m=TRANSLATION_STEP_AXIS_SIGMA_M / reference_scale,
        body_rotation_step_rad=ROTATION_STEP_AXIS_SIGMA_RAD / reference_scale,
        body_translation_limit_m=TRANSLATION_LIMIT_M,
        body_rotation_limit_rad=ROTATION_LIMIT_RAD,
        maximum_motion_multiplier=1.0,
        limb_translation_step_m=0,
        limb_rotation_step_rad=0,
        limb_translation_limit_m=0,
        limb_rotation_limit_rad=0,
    )


def contract():
    return dict(
        support_seconds=SUPPORT_SECONDS,
        step_seconds=STEP_SECONDS,
        steps=STEPS,
        translation_endpoint_rms_m=TRANSLATION_ENDPOINT_RMS_M,
        translation_limit_m=TRANSLATION_LIMIT_M,
        translation_step_axis_sigma_m=TRANSLATION_STEP_AXIS_SIGMA_M,
        translation_step_vector_rms_m=math.sqrt(3) * TRANSLATION_STEP_AXIS_SIGMA_M,
        rotation_nominal_endpoint_rms_deg=5.0,
        rotation_limit_deg=5.0,
        rotation_step_axis_sigma_deg=math.degrees(ROTATION_STEP_AXIS_SIGMA_RAD),
        rotation_step_vector_rms_deg=math.degrees(math.sqrt(3) * ROTATION_STEP_AXIS_SIGMA_RAD),
        rotation_actual_rms_note="5deg nominal before radial cap; actual RMS is lower after clipping",
        maximum_motion_multiplier=1.0,
        measured_quantity="virtual camera-origin translation and relative rotation of state sensing walk; RGB not moved",
        mode="state_only_sensing_error; recorded_RGB_geometry_unchanged",
        image_random_walk=False,
        depth_required=False,
        internal_invalid_guard_fraction=0.12,
        maximum_noise_draw_attempts=1,
        border_fraction_is_telemetry_not_rejection=True,
        border_fill="disabled in active state-only mode; RGB never reprojected",
        unknown_depth_RGB_policy="rotation_only; metric translation unavailable, never invented",
        holes="not applicable in state-only mode",
    )
