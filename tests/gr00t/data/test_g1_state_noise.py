from gr00t.data.state_action.g1_state_noise import (
    KEYS,
    augment_ground_state27,
    validate_state_noise,
)
import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def state():
    return dict(
        zip(
            KEYS,
            (
                np.zeros((1, 6), np.float32),
                np.zeros((1, 14), np.float32),
                np.array([[0.12, -0.03, 0.76]], np.float32),
                Rotation.from_euler("xyz", [[0.35, -0.2, 1.2]]).as_quat().astype(np.float32),
            ),
        )
    )


def test_eval_is_exact_and_no_rng_consumed():
    values = state()
    rng = np.random.default_rng(42)
    other = np.random.default_rng(42)
    assert (
        augment_ground_state27(values, validate_state_noise({}), training=False, rng=rng) is values
    )
    assert augment_ground_state27(values, {"probability": 1}, training=False, rng=rng) is values
    assert rng.random() == other.random()


def test_left_composition_anchor_frame_not_component_noise():
    class Fixed:
        def random(self):
            return 0.0

        def normal(self, loc, scale, shape):
            return (
                np.broadcast_to([0.04, 0, 0], shape).copy()
                if shape == (1, 3) and scale == 0.02
                else np.zeros(shape)
            )

    values = state()
    original = {k: v.copy() for k, v in values.items()}
    noisy = augment_ground_state27(values, {"probability": 1}, training=True, rng=Fixed())
    expected = Rotation.from_rotvec([[0.04, 0, 0]]) * Rotation.from_quat(values[KEYS[3]])
    np.testing.assert_allclose(noisy[KEYS[3]], expected.as_quat(canonical=True), atol=1e-7)
    for k in KEYS:
        np.testing.assert_array_equal(values[k], original[k])
    np.testing.assert_allclose(np.linalg.norm(noisy[KEYS[3]], axis=-1), 1, atol=1e-7)
    body = Rotation.from_quat(values[KEYS[3]]) * Rotation.from_rotvec([[0.04, 0, 0]])
    assert np.linalg.norm(body.as_quat() - noisy[KEYS[3]]) > 0.01


def test_zero_sigma_and_sign_equivalence():
    cfg = dict(
        probability=1, position_std_m=0, rotation_std_rad=0, wrist_std_rad=0, finger_std_rad=0
    )
    values = state()
    negative = {k: v.copy() for k, v in values.items()}
    negative[KEYS[3]] *= -1
    first = augment_ground_state27(values, cfg, training=True, rng=np.random.default_rng(1))
    second = augment_ground_state27(negative, cfg, training=True, rng=np.random.default_rng(1))
    for k in KEYS:
        np.testing.assert_allclose(first[k], second[k], atol=1e-7)


def test_stress_bounds_units_and_unit_quaternion():
    rng = np.random.default_rng(123)
    values = state()
    cfg = {"probability": 1}
    angles = []
    dx = []
    for _ in range(2000):
        noisy = augment_ground_state27(values, cfg, training=True, rng=rng)
        assert np.max(abs(noisy[KEYS[0]] - values[KEYS[0]])) <= 0.030001
        assert np.max(abs(noisy[KEYS[1]] - values[KEYS[1]])) <= 0.060001
        assert np.max(abs(noisy[KEYS[2]] - values[KEYS[2]])) <= 0.030001
        angle = (
            Rotation.from_quat(noisy[KEYS[3]]) * Rotation.from_quat(values[KEYS[3]]).inv()
        ).magnitude()[0]
        assert angle <= 0.060001
        angles.append(angle)
        dx.append(noisy[KEYS[2]][0] - values[KEYS[2]][0])
        np.testing.assert_allclose(np.linalg.norm(noisy[KEYS[3]], axis=-1), 1, atol=1e-7)
    assert 0.008 < np.std(dx) < 0.012 and 0.02 < np.mean(angles) < 0.04


@pytest.mark.parametrize(
    "cfg", [{"probability": 2}, {"rotation_std_rad": -1}, {"clip_std": 0}, {"unknown": 1}]
)
def test_invalid_config(cfg):
    with pytest.raises(ValueError):
        validate_state_noise(cfg)


def test_reject_historical_and_zero_quaternion():
    values = state()
    values[KEYS[3]][:] = 0
    with pytest.raises(ValueError):
        augment_ground_state27(values, {"probability": 1}, training=True)
    with pytest.raises(ValueError):
        augment_ground_state27({"proprio": np.zeros((1, 3))}, {"probability": 1}, training=True)
