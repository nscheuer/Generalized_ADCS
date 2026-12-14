"""Earthshine (Earth albedo) on the Numba coarse Sun sensor.

The term is k a (R/|r|)^2 max(r_hat . s_hat_earth, 0) max(n . nadir, 0), the
point-Earth model of GenADCS 0.2.2's ``SunSensorWithEarthshine``. Expected
values are worked by hand from that formula, never from the code under test.
Rotations of 180 degrees have the matrix 2 a a^T - I in either quaternion
convention, so the rotated cases do not depend on one.
"""

from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.bias.bias import Bias
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import CoarseSunSensor
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.kernels import (
    earthshine_measurement,
)

AU = 1.495978707e11  # IAU 2012 Resolution B2, metres
R_EARTH = 6378137.0  # WGS84
R_SAT = 6878137.0  # 500 km altitude
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
POSITION = np.array([R_SAT, 0.0, 0.0])
# Sun over the sub-satellite point; the sensor receives satellite-to-Sun.
NOON_SUN = AU * np.array([1.0, 0.0, 0.0]) - POSITION


def _css(normal: Any, **kwargs: Any) -> CoarseSunSensor:
    sensitivity = kwargs.pop("sensitivity", 0.5)
    saturation = kwargs.pop("saturation", 10.0)
    bias = kwargs.pop("bias", 0.0)
    return CoarseSunSensor(
        np.zeros(3),
        IDENTITY.copy(),
        IDENTITY.copy(),
        np.asarray(normal, dtype=float),
        sensitivity,
        saturation,
        1e-4,
        bias,
        np.pi / 2.0,
        **kwargs,
    )


def test_default_and_zero_albedo_are_the_plain_sensor() -> None:
    plain = _css((-1.0, 0.2, 0.1))
    zero = _css((-1.0, 0.2, 0.1), albedo=0.0)
    assert plain.albedo == 0.0 and plain.earth_radius == R_EARTH
    sun = AU * np.array([0.3, -0.4, 0.8]) - POSITION
    q = np.array([0.9, 0.2, 0.3, 0.1]) / np.linalg.norm([0.9, 0.2, 0.3, 0.1])
    reference = plain.noiseless_biasfree_measurement(sun, q)
    for sensor in (plain, zero):
        assert sensor.noiseless_biasfree_measurement(sun, q, POSITION) == reference
        assert sensor.earthshine_measurement(sun, q, POSITION) == 0.0


def test_nadir_sensor_at_noon_reads_the_closed_form() -> None:
    # Sensor looks at nadir (-x); the Sun is behind it: no direct term.
    sensor = _css((-1.0, 0.0, 0.0), albedo=0.3)
    expected = 0.5 * 0.3 * (R_EARTH / R_SAT) ** 2
    assert expected == pytest.approx(0.128984, abs=1e-6)
    assert sensor.noiseless_biasfree_measurement(NOON_SUN, IDENTITY) == 0.0
    assert sensor.noiseless_biasfree_measurement(
        NOON_SUN, IDENTITY, POSITION
    ) == pytest.approx(expected, rel=1e-13)
    assert sensor.earthshine_measurement(NOON_SUN, IDENTITY, POSITION) == (
        pytest.approx(expected, rel=1e-13)
    )
    kernel = earthshine_measurement(
        NOON_SUN + POSITION,
        POSITION,
        IDENTITY,
        IDENTITY,
        IDENTITY,
        np.array([-1.0, 0.0, 0.0]),
        0.5,
        0.3,
        R_EARTH,
    )
    assert kernel == pytest.approx(expected, rel=1e-13)


def test_night_side_and_away_facing_give_no_earthshine() -> None:
    # Over the night side (r_hat . s_hat_earth = -0.1), still sunlit at 500 km.
    night_position = R_SAT * np.array([-0.1, np.sqrt(0.99), 0.0])
    night_sun = AU * np.array([1.0, 0.0, 0.0]) - night_position
    nadir = -night_position / R_SAT
    facing = _css(nadir, albedo=0.3)
    assert facing.earthshine_measurement(night_sun, IDENTITY, night_position) == 0.0
    # Sensor facing zenith at noon: the full direct term and no earthshine.
    zenith = _css((1.0, 0.0, 0.0), albedo=0.3)
    assert zenith.earthshine_measurement(NOON_SUN, IDENTITY, POSITION) == 0.0
    assert zenith.noiseless_biasfree_measurement(
        NOON_SUN, IDENTITY, POSITION
    ) == pytest.approx(0.5, rel=1e-13)


def test_earthshine_adds_to_a_direct_sun_reading() -> None:
    # 0.2.2's case: Sun 45 deg from the sub-satellite point, axis half-way
    # between +y and nadir; both cosines are 1/sqrt(2).
    sun_from_earth = AU * np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    sun = sun_from_earth - POSITION
    axis = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2.0)
    plain = _css(axis, sensitivity=1.0)
    shine = _css(axis, sensitivity=1.0, albedo=0.3)
    expected = 0.3 * (R_EARTH / R_SAT) ** 2 * 0.5
    extra = shine.noiseless_biasfree_measurement(
        sun, IDENTITY, POSITION
    ) - plain.noiseless_biasfree_measurement(sun, IDENTITY)
    assert extra == pytest.approx(expected, rel=1e-12)
    # +y is orthogonal to nadir: no earthshine though the Earth is lit.
    side = _css((0.0, 1.0, 0.0), sensitivity=1.0, albedo=0.3)
    assert side.earthshine_measurement(sun, IDENTITY, POSITION) == 0.0


def test_rotated_attitude_moves_nadir_into_the_sensor() -> None:
    # 180 deg about (1, 1, 0) maps inertial -x to body -y; a -y sensor sees nadir.
    half = np.sqrt(0.5)
    turn = np.array([0.0, half, half, 0.0])
    sensor = _css((0.0, -1.0, 0.0), albedo=0.3)
    expected = 0.5 * 0.3 * (R_EARTH / R_SAT) ** 2
    assert sensor.earthshine_measurement(NOON_SUN, turn, POSITION) == pytest.approx(
        expected, rel=1e-12
    )


def test_earthshine_falls_off_as_inverse_square_of_radius() -> None:
    sensor = _css((-1.0, 0.0, 0.0), albedo=0.3)
    far = 2.0 * POSITION
    low = sensor.earthshine_measurement(NOON_SUN, IDENTITY, POSITION)
    high = sensor.earthshine_measurement(
        AU * np.array([1.0, 0.0, 0.0]) - far, IDENTITY, far
    )
    assert low / high == pytest.approx(4.0, rel=1e-12)


def test_scale_factor_bias_and_saturation_act_on_the_sum() -> None:
    expected = 0.5 * 0.3 * (R_EARTH / R_SAT) ** 2
    scaled = _css(
        (-1.0, 0.0, 0.0),
        albedo=0.3,
        bias=Bias(0.01, scale_factor_error=0.1),
    )
    assert scaled.noiseless_biased_measurement(
        NOON_SUN, IDENTITY, POSITION
    ) == pytest.approx(1.1 * expected + 0.01, rel=1e-12)
    clipped = _css((-1.0, 0.0, 0.0), albedo=0.3, saturation=0.1)
    assert clipped.noiseless_biasfree_measurement(NOON_SUN, IDENTITY, POSITION) == 0.1


@pytest.mark.parametrize(
    ("method", "delta", "step"),
    [
        ("jacobian_relative_quaternion", np.array([1.0, 0.0, 0.0, 0.0]), "quaternion"),
        ("jacobian_relative_mrp", np.zeros(3), "mrp"),
        ("jacobian_relative_angle_vector", np.zeros(3), "angle"),
    ],
)
def test_jacobian_matches_a_central_difference(
    method: str, delta: np.ndarray, step: str
) -> None:
    from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
        quaternion_to_dcm,
    )

    sun = AU * np.array([0.8, 0.5, 0.3]) - POSITION
    normal = np.array([-1.0, 0.3, 0.2])
    plain = _css(normal, sensitivity=0.6)
    shine = _css(normal, sensitivity=0.6, albedo=0.3)
    q = np.array([0.97, 0.05, -0.1, 0.2]) / np.linalg.norm([0.97, 0.05, -0.1, 0.2])
    jac = getattr(shine, method)(sun, q, delta, POSITION) - getattr(plain, method)(
        sun, q, delta
    )

    def earthshine(e: np.ndarray) -> float:
        if step == "angle":
            angle = np.linalg.norm(e)
            dq = np.r_[np.cos(angle / 2.0), np.sin(angle / 2.0) * e / angle]
        elif step == "mrp":
            s = e @ e
            dq = np.r_[1.0 - s, 2.0 * e] / (1.0 + s)
        else:
            dq = np.r_[np.sqrt(1.0 - e @ e), e]
        # Hand formula with the perturbed nadir, as the filters perturb the
        # body-frame direction: n . R(dq) R(q) nadir.
        nadir_body = quaternion_to_dcm(dq) @ quaternion_to_dcm(q) @ (-POSITION / R_SAT)
        elevation = (sun + POSITION) @ POSITION / (np.linalg.norm(sun + POSITION) * R_SAT)
        unit = normal / np.linalg.norm(normal)
        return 0.6 * 0.3 * (R_EARTH / R_SAT) ** 2 * elevation * max(unit @ nadir_body, 0.0)

    h = 1e-6
    numeric = np.array(
        [(earthshine(h * u) - earthshine(-h * u)) / (2.0 * h) for u in np.eye(3)]
    )
    assert np.all(np.abs(numeric) > 1e-4)
    np.testing.assert_allclose(jac, numeric, rtol=1e-6, atol=1e-9)
    # Facing away from the Earth: no earthshine Jacobian.
    away = _css(-normal, sensitivity=0.6, albedo=0.3)
    np.testing.assert_allclose(
        getattr(away, method)(sun, q, delta, POSITION),
        getattr(_css(-normal, sensitivity=0.6), method)(sun, q, delta),
        atol=0.0,
    )


def test_configuration_and_position_are_validated() -> None:
    with pytest.raises(ValueError, match="albedo"):
        _css((1.0, 0.0, 0.0), albedo=-0.1)
    with pytest.raises(ValueError, match="albedo"):
        _css((1.0, 0.0, 0.0), albedo=np.nan)
    with pytest.raises(ValueError, match="earth_radius"):
        _css((1.0, 0.0, 0.0), earth_radius=0.0)
    sensor = _css((1.0, 0.0, 0.0), albedo=0.25, earth_radius=6.4e6)
    assert sensor.albedo == 0.25 and sensor.earth_radius == 6.4e6
    with pytest.raises(ValueError, match="albedo"):
        sensor.albedo = -1.0
    with pytest.raises(ValueError, match="earth_radius"):
        sensor.earth_radius = np.inf
    assert sensor.albedo == 0.25 and sensor.earth_radius == 6.4e6
    # A unit Sun direction with a position is rejected, not silently wrong.
    with pytest.raises(ValueError, match="satellite-to-Sun"):
        sensor.noiseless_biasfree_measurement(np.array([1.0, 0.0, 0.0]), IDENTITY, POSITION)
