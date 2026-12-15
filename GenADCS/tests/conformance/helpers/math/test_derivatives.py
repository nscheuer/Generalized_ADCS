"""Mathematical and validation contract for derivatives across backends."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest


def _rotate_raw(q: np.ndarray, vector: np.ndarray) -> np.ndarray:
    scalar, qv = q[0], q[1:]
    return vector + 2.0 * (
        scalar * np.cross(qv, vector) + np.cross(qv, np.cross(qv, vector))
    )


def _finite_difference(
    function: Callable[[np.ndarray], np.ndarray], x: np.ndarray, step: float = 1e-7
) -> np.ndarray:
    result = np.empty((np.asarray(function(x)).size, x.size))
    for column in range(x.size):
        delta = np.zeros_like(x)
        delta[column] = step
        result[:, column] = (function(x + delta) - function(x - delta)) / (2.0 * step)
    return result


def test_quaternion_rate_and_inverse_contract(math_api: Any) -> None:
    q = np.array([0.7, -0.2, 0.3, 0.6])
    q /= np.linalg.norm(q)
    omega = np.array([0.4, -0.7, 0.2])
    qdot = math_api.quaternion_derivative(q, omega)
    rate = math_api.quaternion_rate_matrix(q)
    assert rate.shape == (4, 3)
    np.testing.assert_allclose(qdot, rate @ omega, atol=2e-14)
    np.testing.assert_allclose(
        math_api.angular_velocity_from_quaternion_derivative(q, qdot), omega, atol=2e-14
    )
    assert np.dot(q, qdot) == pytest.approx(0.0, abs=2e-14)


def test_quaternion_normalization_jacobian_is_the_derivative_of_normalize(math_api: Any) -> None:
    q = np.array([0.4, -1.2, 0.7, 2.0])
    actual = math_api.quaternion_normalization_jacobian(q)
    expected = _finite_difference(lambda x: x / np.linalg.norm(x), q)
    np.testing.assert_allclose(actual, expected, rtol=3e-8, atol=3e-9)
    np.testing.assert_allclose(actual @ q, np.zeros(4), atol=2e-14)


def test_rotated_vector_jacobian_matches_finite_difference(math_api: Any) -> None:
    q = np.array([0.8, -0.1, 0.3, 0.5])
    q /= np.linalg.norm(q)
    vector = np.array([1.3, -0.7, 2.1])
    actual = math_api.rotated_vector_quaternion_jacobian(q, vector)
    expected = _finite_difference(lambda x: _rotate_raw(x, vector), q)
    np.testing.assert_allclose(actual, expected, rtol=4e-7, atol=4e-8)


def test_rotated_vector_with_input_normalization(math_api: Any) -> None:
    raw = np.array([1.6, -0.2, 0.6, 1.0])
    unit = raw / np.linalg.norm(raw)
    vector = np.array([1.3, -0.7, 2.1])
    rotation = math_api.rotated_vector_quaternion_jacobian(unit, vector)
    derivative = rotation @ math_api.quaternion_normalization_jacobian(raw)
    expected = _finite_difference(lambda x: _rotate_raw(x / np.linalg.norm(x), vector), raw)
    np.testing.assert_allclose(derivative, expected, rtol=4e-7, atol=4e-8)
    np.testing.assert_allclose(derivative @ raw, np.zeros(3), atol=2e-14)
    assert np.linalg.norm(rotation @ raw) > 1e-3


def _r1(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def _r2(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def _r3(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _body_from_inertial_quaternion(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Quaternion [w, x, y, z] of [BN] = R1(roll) R2(pitch) R3(yaw), built by hand.

    [BN] maps inertial components to body components. The quaternion is read
    off the matrix with the trace formula (valid here: every case has w > 0.3).
    """
    bn = _r1(roll) @ _r2(pitch) @ _r3(yaw)
    w = 0.5 * np.sqrt(1.0 + np.trace(bn))
    assert w > 0.3
    return np.array(
        [
            w,
            (bn[2, 1] - bn[1, 2]) / (4.0 * w),
            (bn[0, 2] - bn[2, 0]) / (4.0 * w),
            (bn[1, 0] - bn[0, 1]) / (4.0 * w),
        ]
    )


_EULER321_CASES = [
    # (roll, pitch, yaw), tolerance
    ((0.0, 0.0, 0.0), 1e-14),
    ((0.0, 0.0, np.pi / 2), 1e-14),  # body yawed +90 deg about +z
    ((np.pi / 2, 0.0, 0.0), 1e-14),
    ((0.0, 0.7, 0.0), 1e-14),
    ((0.4, -0.3, 1.1), 1e-14),  # general case
    ((-2.5, 1.2, -2.9), 1e-13),
    ((0.4, np.pi / 2 - 1e-3, 1.1), 1e-9),  # near gimbal lock
    ((0.4, -np.pi / 2 + 1e-3, 1.1), 1e-9),
]


@pytest.mark.parametrize("angles,tolerance", _EULER321_CASES)
def test_euler321_returns_body_relative_to_inertial_angles(
    math_api: Any, angles: tuple[float, float, float], tolerance: float
) -> None:
    q = _body_from_inertial_quaternion(*angles)
    # The hand-built quaternion is the library's body-from-inertial quaternion.
    np.testing.assert_allclose(
        math_api.inertial_to_body_matrix(q),
        _r1(angles[0]) @ _r2(angles[1]) @ _r3(angles[2]),
        atol=1e-14,
    )
    np.testing.assert_allclose(
        math_api.quaternion_to_euler321(q), angles, rtol=0.0, atol=tolerance
    )


def test_euler321_reference_rotations_and_zero_quaternion_validation(math_api: Any) -> None:
    # q_body_from_inertial of a body rolled / yawed +90 deg has a negative
    # vector part.
    half = np.sqrt(0.5)
    np.testing.assert_allclose(
        math_api.quaternion_to_euler321([1.0, 0.0, 0.0, 0.0]),
        [0.0, 0.0, 0.0],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        math_api.quaternion_to_euler321([half, -half, 0.0, 0.0]),
        [np.pi / 2, 0, 0],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        math_api.quaternion_to_euler321([half, 0.0, 0.0, -half]),
        [0, 0, np.pi / 2],
        atol=1e-14,
    )
    with pytest.raises(ValueError, match="nonzero norm"):
        math_api.quaternion_normalization_jacobian(np.zeros(4))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_euler321_pitch_singularity_is_finite_with_clamped_pitch(
    math_api: Any, sign: float
) -> None:
    q = [np.sqrt(0.5), 0.0, -sign * (np.sqrt(0.5) + 1e-15), 0.0]
    result = np.asarray(math_api.quaternion_to_euler321(q))
    assert np.all(np.isfinite(result))
    assert result[1] == pytest.approx(sign * np.pi / 2)
