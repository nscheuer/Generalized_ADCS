"""Detailed tests for the Numba coarse photodiode Sun sensor."""

from typing import Any

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import CoarseSunSensor
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    _axis_angle_to_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import mounting_dcm


def make_sensor(
    *,
    normal: Any = None,
    sensitivity: float = 2.0,
    limit: float = 10.0,
    variance: float = 0.01,
    bias: Any = 0.0,
    fov: Any = np.pi / 3.0,
    orientation: Any = None,
    misalignment: Any = None,
) -> CoarseSunSensor:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    return CoarseSunSensor(
        np.zeros(3),
        identity if orientation is None else orientation,
        identity if misalignment is None else misalignment,
        np.array([1.0, 0.0, 0.0]) if normal is None else normal,
        sensitivity,
        limit,
        variance,
        bias,
        fov,
    )


def test_measurement_is_cosine_projection_in_sensor_frame() -> None:
    orientation = _axis_angle_to_quaternion(np.array([0.0, 0.0, 1.0]), np.pi / 2.0)
    misalignment = _axis_angle_to_quaternion(np.array([1.0, 0.0, 0.0]), 0.2)
    sensor = make_sensor(orientation=orientation, misalignment=misalignment)
    sun_i = np.array([0.0, 1.0, 0.0])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    sun_body = sun_i
    normal_body = mounting_dcm(orientation, misalignment).T @ np.array([1.0, 0.0, 0.0])
    expected = 2.0 * max(0.0, np.dot(normal_body, sun_body))
    np.testing.assert_allclose(
        sensor.noiseless_biasfree_measurement(sun_i, q), expected
    )


def test_backside_illumination_reads_zero_and_bias_clamps_nonnegative() -> None:
    sensor = make_sensor(bias=-0.5)
    sun = np.array([-1.0, 0.0, 0.0])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    assert sensor.noiseless_biasfree_measurement(sun, q) == 0.0
    assert sensor.noiseless_biased_measurement(sun, q) == 0.0


def test_sensitivity_bias_and_saturation_are_applied() -> None:
    q = np.array([1.0, 0.0, 0.0, 0.0])
    sun = np.array([1.0, 0.0, 0.0])
    sensor = make_sensor(sensitivity=3.0, limit=2.0, bias=0.25)
    assert sensor.noiseless_biasfree_measurement(sun, q) == 2.0
    assert sensor.noiseless_biased_measurement(sun, q) == 2.0
    assert sensor.jacobian_bias() == 1.0


def test_noise_variants_return_finite_scalar_measurements_in_range() -> None:
    sensor = make_sensor(variance=1e-8, limit=3.0)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    sun = np.array([0.5, 0.0, np.sqrt(0.75)])
    for method in (sensor.noisy_biasfree_measurement, sensor.noisy_biased_measurement):
        result = method(sun, q)
        assert np.isfinite(result)
        assert 0.0 <= result <= sensor.saturation_value


def test_quaternion_mrp_and_angle_jacobians_have_expected_zero_limits() -> None:
    sensor = make_sensor(normal=np.array([0.0, 1.0, 0.0]))
    h = np.sqrt(0.5)
    sun = np.array([0.0, h, h])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    jac_q = sensor.jacobian_relative_quaternion(sun, q, q)
    jac_mrp = sensor.jacobian_relative_mrp(sun, q, np.zeros(3))
    jac_angle = sensor.jacobian_relative_angle_vector(sun, q, np.zeros(3))
    assert jac_q.shape == jac_mrp.shape == jac_angle.shape == (3,)
    np.testing.assert_allclose(jac_q, [-4.0 * h, 0.0, 0.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(jac_mrp, 2.0 * jac_q)
    np.testing.assert_allclose(jac_angle, 0.5 * jac_q)


def test_blocked_sun_has_zero_jacobians() -> None:
    sensor = make_sensor(normal=np.array([0.0, 1.0, 0.0]), fov=0.3)
    h = np.sqrt(0.5)
    sun = np.array([0.0, h, h])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    zero = np.zeros(3)
    assert not sensor.availability(sun, q)
    assert sensor.noiseless_biasfree_measurement(sun, q) == 0.0
    np.testing.assert_array_equal(sensor.jacobian_relative_quaternion(sun, q, q), zero)
    np.testing.assert_array_equal(sensor.jacobian_relative_mrp(sun, q, zero), zero)
    np.testing.assert_array_equal(sensor.jacobian_relative_angle_vector(sun, q, zero), zero)


def test_nonzero_attitude_jacobians_are_finite() -> None:
    sensor = make_sensor()
    sun = np.array([0.8, 0.0, 0.6])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    values = (
        sensor.jacobian_relative_quaternion(
            sun, q, _axis_angle_to_quaternion(np.array([1.0, 0.0, 0.0]), 0.1)
        ),
        sensor.jacobian_relative_mrp(sun, q, np.array([0.02, -0.03, 0.01])),
        sensor.jacobian_relative_angle_vector(sun, q, np.array([0.02, -0.03, 0.01])),
    )
    assert all(value.shape == (3,) and np.all(np.isfinite(value)) for value in values)
    assert all(np.any(value != 0.0) for value in values)


def test_availability_respects_visibility_frontside_and_fov() -> None:
    sensor = make_sensor(normal=np.array([0.0, 0.0, 1.0]), fov=0.3)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    assert sensor.availability(np.array([0.0, 0.0, 1.0]), q)
    assert not sensor.availability(np.array([0.0, 0.0, 1.0]), q, False)
    assert not sensor.availability(np.array([0.0, 0.0, -1.0]), q)
    outside = np.array([np.sin(0.5), 0.0, np.cos(0.5)])
    assert not sensor.availability(outside, q)


def test_fisher_information_is_rank_one_and_zero_when_unavailable() -> None:
    sensor = make_sensor(
        normal=np.array([0.0, 0.0, 1.0]), sensitivity=2.0, variance=0.5
    )
    q = np.array([1.0, 0.0, 0.0, 0.0])
    sun = np.array([0.0, np.sin(0.2), np.cos(0.2)])
    normal_body = np.array([0.0, 0.0, 1.0])
    direction = np.cross(normal_body, sun)
    expected = (2.0**2 / 0.5) * np.outer(direction, direction)
    np.testing.assert_allclose(sensor.fisher_information_matrix(sun, q), expected)
    np.testing.assert_array_equal(
        sensor.fisher_information_matrix(sun, q, False), np.zeros((3, 3))
    )


def test_unnormalized_sun_vector_in_meters_does_not_saturate() -> None:
    sensor = make_sensor(
        normal=np.array([0.0, 0.0, 1.0]), sensitivity=2.0, limit=10.0, fov=0.3
    )
    q = np.array([1.0, 0.0, 0.0, 0.0])
    unit_in_fov = np.array([0.0, np.sin(0.2), np.cos(0.2)])
    unit_out_fov = np.array([np.sin(0.5), 0.0, np.cos(0.5)])
    au = 1.496e11
    np.testing.assert_allclose(
        sensor.noiseless_biasfree_measurement(au * unit_in_fov, q),
        2.0 * np.cos(0.2),
    )
    assert sensor.availability(au * unit_in_fov, q)
    assert not sensor.availability(au * unit_out_fov, q)
    np.testing.assert_allclose(
        sensor.jacobian_relative_quaternion(au * unit_in_fov, q, q),
        sensor.jacobian_relative_quaternion(unit_in_fov, q, q),
    )
    np.testing.assert_allclose(
        sensor.fisher_information_matrix(au * unit_in_fov, q),
        sensor.fisher_information_matrix(unit_in_fov, q),
    )


def test_metre_scale_jacobians_match_hand_values() -> None:
    # Angle-vector Jacobian at zero error is k (s_hat x n) = 2 (0, 0.8, 0) for a
    # Sun along (0.6, 0, 0.8); the quaternion and MRP forms are 2x and 4x that.
    au = 1.495978707e11  # IAU 2012 Resolution B2, metres
    sun_m = au * np.array([0.6, 0.0, 0.8])
    q = np.array([1.0, 0.0, 0.0, 0.0])
    sensor = make_sensor()
    np.testing.assert_allclose(
        sensor.jacobian_relative_angle_vector(sun_m, q, np.zeros(3)),
        [0.0, 1.6, 0.0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        sensor.jacobian_relative_quaternion(sun_m, q, q), [0.0, 3.2, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(
        sensor.jacobian_relative_mrp(sun_m, q, np.zeros(3)),
        [0.0, 6.4, 0.0],
        atol=1e-12,
    )
