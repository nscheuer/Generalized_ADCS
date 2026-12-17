"""Gyroscope rate and vector sensor attitude Jacobians with a tilted mounting.

The attitude Jacobians use a body-frame error ``delta``: the reading is
``M R(delta) R(q) v`` with mounting ``M`` and attitude ``q`` (body from
inertial), the same error the Sun and Earth sensor Jacobians use. Expected
values are a central finite difference of the sensor's own noiseless reading
at the perturbed attitude ``delta (x) q``, and, at zero error, the closed form
``-c M [R(q) v]x`` worked out with NumPy (c = 2 for the quaternion vector
part, 4 for the MRP, 1 for the angle vector). The quaternion product and the
rotation matrix below are written out here, not taken from a backend.
"""

from typing import Any

import numpy as np
import pytest

ATTITUDE = np.array([0.4, -0.5, 0.3, 0.7]) / np.linalg.norm([0.4, -0.5, 0.3, 0.7])
ORIENTATION = np.array([0.8, 0.2, -0.4, 0.4]) / np.linalg.norm([0.8, 0.2, -0.4, 0.4])
MISALIGNMENT = np.array([0.999, 0.02, -0.03, 0.01]) / np.linalg.norm(
    [0.999, 0.02, -0.03, 0.01]
)
FIELD = np.array([2.1e-5, -1.3e-5, 3.2e-5])  # T
ACCELERATION = np.array([0.4, -1.1, 0.7])  # m/s^2
GRAVITY = np.array([-3.0, 5.5, -6.2])  # m/s^2
STEP = 1e-5


def _product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a (x) b, scalar first."""
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    )


def _matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a unit quaternion, so that R(a (x) b) = R(a) R(b)."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _cross_matrix(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def _quaternion_error(vector_part: np.ndarray) -> np.ndarray:
    return np.concatenate(([np.sqrt(1.0 - vector_part @ vector_part)], vector_part))


def _mrp_error(mrp: np.ndarray) -> np.ndarray:
    square = mrp @ mrp
    return np.concatenate(([1.0 - square], 2.0 * mrp)) / (1.0 + square)


def _angle_error(angle: np.ndarray) -> np.ndarray:
    size = np.linalg.norm(angle)
    if size == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.concatenate(([np.cos(size / 2)], np.sin(size / 2) * angle / size))


# name, error quaternion from its 3 parameters, zero-error factor c
PARAMETERS = {
    "quaternion": (_quaternion_error, 2.0),
    "mrp": (_mrp_error, 4.0),
    "angle_vector": (_angle_error, 1.0),
}
ERRORS = (np.zeros(3), np.array([0.05, -0.08, 0.11]))


@pytest.mark.parametrize("kind", ("Gyroscope", "Magnetometer", "Accelerometer"))
def test_vector_sensor_rejects_nan_saturation(adcs_api: Any, kind: str) -> None:
    cls = getattr(adcs_api.sensors, kind)
    args = (np.zeros(3), ORIENTATION, MISALIGNMENT)
    noise, bias = 1e-12 * np.eye(3), np.zeros(3)
    cls(*args, np.inf, noise, bias)
    with pytest.raises(ValueError, match="saturation_value"):
        cls(*args, np.nan, noise, bias)


def _sensor(adcs_api: Any, kind: str) -> Any:
    cls = getattr(adcs_api.sensors, kind)
    return cls(np.zeros(3), ORIENTATION, MISALIGNMENT, 1e3, 1e-12 * np.eye(3), np.zeros(3))


def _reading(sensor: Any, kind: str, attitude: np.ndarray) -> np.ndarray:
    if kind == "Magnetometer":
        return np.asarray(sensor.noiseless_biasfree_measurement(FIELD, attitude))
    return np.asarray(
        sensor.noiseless_biasfree_measurement(ACCELERATION, GRAVITY, attitude)
    )


def _jacobian(sensor: Any, kind: str, name: str, parameter: np.ndarray) -> np.ndarray:
    method = getattr(sensor, f"jacobian_relative_{name}")
    if name == "quaternion":
        parameter = _quaternion_error(parameter)
    if kind == "Magnetometer":
        return np.asarray(method(FIELD, ATTITUDE, parameter))
    return np.asarray(method(ACCELERATION, GRAVITY, ATTITUDE, parameter))


def _vector(kind: str) -> np.ndarray:
    return FIELD if kind == "Magnetometer" else ACCELERATION - GRAVITY


@pytest.mark.parametrize("kind", ("Magnetometer", "Accelerometer"))
@pytest.mark.parametrize("name", tuple(PARAMETERS))
@pytest.mark.parametrize("error", ERRORS, ids=("zero_error", "finite_error"))
def test_attitude_jacobian_matches_finite_difference_with_tilted_mounting(
    adcs_api: Any, kind: str, name: str, error: np.ndarray
) -> None:
    sensor = _sensor(adcs_api, kind)
    to_quaternion, _ = PARAMETERS[name]
    expected = np.empty((3, 3))
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = STEP
        plus = _reading(sensor, kind, _product(to_quaternion(error + step), ATTITUDE))
        minus = _reading(sensor, kind, _product(to_quaternion(error - step), ATTITUDE))
        expected[:, axis] = (plus - minus) / (2.0 * STEP)
    scale = np.linalg.norm(_vector(kind))
    np.testing.assert_allclose(
        _jacobian(sensor, kind, name, error), expected, rtol=0.0, atol=1e-8 * scale
    )


@pytest.mark.parametrize("kind", ("Magnetometer", "Accelerometer"))
@pytest.mark.parametrize("name", tuple(PARAMETERS))
def test_zero_error_jacobian_is_mounting_times_body_cross_matrix(
    adcs_api: Any, kind: str, name: str
) -> None:
    sensor = _sensor(adcs_api, kind)
    mounting = _matrix(_product(MISALIGNMENT, ORIENTATION))
    body = _matrix(ATTITUDE) @ _vector(kind)
    expected = -PARAMETERS[name][1] * mounting @ _cross_matrix(body)
    np.testing.assert_allclose(
        _jacobian(sensor, kind, name, np.zeros(3)),
        expected,
        rtol=0.0,
        atol=1e-13 * np.linalg.norm(body),
    )


def test_magnetometer_information_rotates_inertial_field_covariance(adcs_api: Any) -> None:
    """Anisotropy makes the reference frame matter in the Fisher matrix."""
    sensor = _sensor(adcs_api, "Magnetometer")
    body = _matrix(ATTITUDE)
    mounting = _matrix(MISALIGNMENT) @ _matrix(ORIENTATION)
    field_covariance = np.diag([1.0, 4.0, 16.0]) * 1e-12
    rotation = mounting @ body
    measurement_covariance = 1e-12 * np.eye(3) + rotation @ field_covariance @ rotation.T
    jacobian = -mounting @ _cross_matrix(body @ FIELD)
    expected = jacobian.T @ np.linalg.solve(measurement_covariance, jacobian)
    actual = sensor.fisher_information_matrix(FIELD, ATTITUDE, field_covariance)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_gyroscope_rate_jacobian_maps_body_to_sensor_axes(adcs_api: Any) -> None:
    sensor = _sensor(adcs_api, "Gyroscope")
    expected = _matrix(MISALIGNMENT) @ _matrix(ORIENTATION)
    jacobian = sensor.jacobian_angular_velocity()
    np.testing.assert_allclose(jacobian, expected, atol=1e-14, rtol=0.0)
    np.testing.assert_array_equal(sensor.jacobian_bias(), np.eye(3))
    rate = np.array([0.1, -0.2, 0.3])
    np.testing.assert_allclose(
        jacobian @ rate, sensor.noiseless_biasfree_measurement(rate), atol=1e-14, rtol=0.0
    )
