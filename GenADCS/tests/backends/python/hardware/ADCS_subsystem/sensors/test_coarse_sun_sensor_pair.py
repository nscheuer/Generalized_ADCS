"""Numba coarse Sun sensor pair (GenADCS 0.2.2's ``SunPair``) against hand values.

Expected readings are the signed cosine law ``k (a . s)`` worked by hand, with
``k = 0.3`` on the +axis hemisphere and ``0.2`` on the -axis one.
"""

import numpy as np
import pytest

from GenADCS.backends.python.bias import Bias
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensorPair,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
HALF = np.sqrt(0.5)
# 90 degrees about z. Its matrix maps x to y (as in the coarse Sun sensor
# tests), so a sensor x axis is body -y and the inertial -y is body +x.
TURN_Z = np.array([HALF, 0.0, 0.0, HALF])


def make_pair(bias=0.0, variance=1e-4, misalignment=IDENTITY, sensitivity=(0.3, 0.2)):
    return CoarseSunSensorPair(
        np.zeros(3),
        IDENTITY.copy(),
        np.asarray(misalignment, dtype=float),
        np.array([2.0, 0.0, 0.0]),
        sensitivity,
        variance,
        bias,
    )


@pytest.mark.parametrize(
    ("sun", "expected"),
    [
        ((7.0, 0.0, 0.0), 0.3),
        ((-7.0, 0.0, 0.0), -0.2),
        ((0.0, 7.0, 0.0), 0.0),
        ((0.5, np.sqrt(0.75), 0.0), 0.15),  # 60 degrees
        ((-0.5, np.sqrt(0.75), 0.0), -0.1),  # 120 degrees
        ((0.0, 0.0, 0.0), 0.0),  # no Sun vector: no signal, not NaN
    ],
)
def test_signed_cosine_hand_table(sun, expected) -> None:
    pair = make_pair()
    np.testing.assert_allclose(pair.axis, [1.0, 0.0, 0.0])
    value = pair.noiseless_biasfree_measurement(np.array(sun), IDENTITY)
    assert value == pytest.approx(expected, abs=1e-12)


def test_attitude_and_misalignment_rotate_the_axis() -> None:
    pair = make_pair()
    assert pair.noiseless_biasfree_measurement(
        np.array([0.0, -1.0, 0.0]), TURN_Z
    ) == pytest.approx(0.3, abs=1e-12)
    misaligned = make_pair(misalignment=TURN_Z)
    assert misaligned.noiseless_biasfree_measurement(
        np.array([0.0, -1.0, 0.0]), IDENTITY
    ) == pytest.approx(0.3, abs=1e-12)
    assert misaligned.noiseless_biasfree_measurement(
        np.array([0.0, 1.0, 0.0]), IDENTITY
    ) == pytest.approx(-0.2, abs=1e-12)


def test_bias_and_scale_factor_are_not_clipped() -> None:
    pair = make_pair(bias=0.01)
    x = np.array([1.0, 0.0, 0.0])
    assert pair.noiseless_biased_measurement(x, IDENTITY) == pytest.approx(0.31)
    assert pair.noiseless_biased_measurement(-x, IDENTITY) == pytest.approx(-0.19)
    assert pair.noiseless_biasfree_measurement(x, IDENTITY) == pytest.approx(0.3)
    scaled = make_pair(bias=Bias([0.01], [0.0], scale_factor_error=[0.1]))
    sixty = np.array([0.5, np.sqrt(0.75), 0.0])
    assert scaled.noiseless_biased_measurement(sixty, IDENTITY) == pytest.approx(
        1.1 * 0.15 + 0.01, abs=1e-12
    )
    assert scaled.noiseless_biased_measurement(-x, IDENTITY) == pytest.approx(
        1.1 * -0.2 + 0.01, abs=1e-12
    )
    assert pair.jacobian_bias() == 1.0


def test_noise_at_the_perpendicular_is_signed() -> None:
    pair = make_pair(variance=1e-2)
    pair.seed = 11
    values = np.array(
        [pair.noisy_biased_measurement(np.array([0.0, 1.0, 0.0]), IDENTITY) for _ in range(2000)]
    )
    assert abs(values.mean()) < 5 * 0.1 / np.sqrt(values.size)
    assert values.std() == pytest.approx(0.1, rel=0.05)
    assert 0.45 < np.mean(values < 0.0) < 0.55


def test_jacobians_match_the_closed_form() -> None:
    pair = make_pair()
    lit, dark = np.array([0.6, 0.0, 0.8]), np.array([-0.6, 0.0, 0.8])

    def closed_form(k, s):
        # -k a^T [s x] at zero error, with a = x.
        cross = np.array([[0.0, -s[2], s[1]], [s[2], 0.0, -s[0]], [-s[1], s[0], 0.0]])
        return -k * np.array([1.0, 0.0, 0.0]) @ cross

    np.testing.assert_allclose(
        pair.jacobian_relative_angle_vector(lit, IDENTITY, np.zeros(3)),
        closed_form(0.3, lit),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        pair.jacobian_relative_quaternion(lit, IDENTITY, IDENTITY),
        2.0 * closed_form(0.3, lit),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        pair.jacobian_relative_mrp(lit, IDENTITY, np.zeros(3)),
        4.0 * closed_form(0.3, lit),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        pair.jacobian_relative_angle_vector(dark, IDENTITY, np.zeros(3)),
        closed_form(0.2, dark),
        atol=1e-12,
    )
    np.testing.assert_allclose(closed_form(0.3, lit), [0.0, 0.24, 0.0], atol=1e-15)


def test_availability_and_information() -> None:
    pair = make_pair()
    lit, dark = np.array([0.6, 0.0, 0.8]), np.array([-0.6, 0.0, 0.8])
    assert pair.availability(lit, IDENTITY)
    assert not pair.availability(lit, IDENTITY, sun_visible=False)
    assert not pair.availability(np.zeros(3), IDENTITY)
    # k^2 / var (a x s)(a x s)^T with a x s = (0, -0.8, 0).
    expected = np.zeros((3, 3))
    expected[1, 1] = 0.09 / 1e-4 * 0.64
    np.testing.assert_allclose(pair.fisher_information_matrix(lit, IDENTITY), expected)
    expected[1, 1] = 0.04 / 1e-4 * 0.64
    np.testing.assert_allclose(pair.fisher_information_matrix(dark, IDENTITY), expected)
    assert not pair.fisher_information_matrix(lit, IDENTITY, sun_visible=False).any()
    pair.enabled = False
    assert not pair.availability(lit, IDENTITY)


def test_constructor_validation_and_scalar_sensitivity() -> None:
    np.testing.assert_array_equal(make_pair(sensitivity=0.3).sensitivity, [0.3, 0.3])
    with pytest.raises(ValueError):
        make_pair(sensitivity=(0.3, 0.0))
    with pytest.raises(ValueError):
        make_pair(sensitivity=(0.3, 0.2, 0.1))
    with pytest.raises(ValueError):
        make_pair(variance=0.0)
    with pytest.raises(ValueError):
        CoarseSunSensorPair(np.zeros(3), IDENTITY, IDENTITY, np.zeros(3), 0.3, 1e-4, 0.0)
