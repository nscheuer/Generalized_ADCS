"""Fine Sun/Earth sensor "reading expected" kernels against independent references.

The references are closed forms for simple geometries and, for a general
geometry, a numpy finite difference of the plain ``atan2`` angle model written
in this file. Conventions: scalar-first ``q_body<-inertial``, left error
``q_true = Exp(e) * q_hat`` with ``e`` in the body frame.
"""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.kernels import (
    fine_direction_angle_sigma,
    fine_direction_expected,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
# General geometry shared with the C++ and Rust tests. The expected spread
# (0.03020828, 0.02237417) rad is the finite-difference value from this file;
# 200000 Monte Carlo draws of the error give (0.03018, 0.02229).
GENERAL_COVARIANCE = np.array(
    [[4e-4, 1e-4, -5e-5], [1e-4, 9e-4, 2e-4], [-5e-5, 2e-4, 2.5e-4]]
)
GENERAL_SIGMA = np.array([0.03020828, 0.02237417])


def _axis_angle(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    unit = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * unit))


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    )


def _rotm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _angles(q, orientation, misalignment, direction) -> np.ndarray:
    s = _rotm(_qmul(misalignment, orientation)) @ (_rotm(q) @ direction)
    return np.array([np.arctan2(s[0], s[2]), np.arctan2(s[1], s[2])])


def _reference_sigma(q, orientation, misalignment, direction, covariance) -> np.ndarray:
    step = 1e-6
    jacobian = np.zeros((2, 3))
    for axis in range(3):
        error = np.zeros(3)
        error[axis] = step
        plus = _qmul(_axis_angle(tuple(error), step), q)
        minus = _qmul(_axis_angle(tuple(error), -step), q)
        jacobian[:, axis] = (
            _angles(plus, orientation, misalignment, direction)
            - _angles(minus, orientation, misalignment, direction)
        ) / (2 * step)
    return np.sqrt(np.diag(jacobian @ covariance @ jacobian.T))


def test_boresight_spread_is_the_cross_axis_attitude_sigma() -> None:
    # On boresight a rotation about body y moves the first angle and a
    # rotation about body x the second; a rotation about z moves neither.
    sigma = fine_direction_angle_sigma(
        np.array([0.0, 0.0, 1.0]), IDENTITY, IDENTITY, IDENTITY, np.diag([4e-4, 9e-4, 1.0])
    )
    np.testing.assert_allclose(sigma, [0.03, 0.02], rtol=1e-12)


def test_off_axis_spread_matches_the_closed_form() -> None:
    # Target at angle a from boresight in the x-z plane:
    # var0 = Pyy, var1 = Pxx + Pzz tan(a)^2 - 2 Pxz tan(a).
    a = 0.4
    p = GENERAL_COVARIANCE
    sigma = fine_direction_angle_sigma(
        np.array([np.sin(a), 0.0, np.cos(a)]) * 7.0e6, IDENTITY, IDENTITY, IDENTITY, p
    )
    expected = np.sqrt(
        [p[1, 1], p[0, 0] + p[2, 2] * np.tan(a) ** 2 - 2 * p[0, 2] * np.tan(a)]
    )
    np.testing.assert_allclose(sigma, expected, rtol=1e-12)


def test_general_geometry_matches_finite_differences() -> None:
    orientation = _axis_angle((0, 1, 0), 0.2)
    misalignment = _axis_angle((1, 0, 0), -0.1)
    attitude = _axis_angle((0, 0, 1), 0.3)
    direction = np.array([0.2, -0.1, 0.97])
    sigma = fine_direction_angle_sigma(
        direction, attitude, orientation, misalignment, GENERAL_COVARIANCE
    )
    reference = _reference_sigma(
        attitude, orientation, misalignment, direction, GENERAL_COVARIANCE
    )
    np.testing.assert_allclose(reference, GENERAL_SIGMA, atol=5e-9)
    np.testing.assert_allclose(sigma, reference, atol=1e-8)


def test_random_geometries_match_finite_differences() -> None:
    rng = np.random.default_rng(5)
    for _ in range(50):
        orientation, misalignment, attitude = (
            q / np.linalg.norm(q) for q in rng.normal(size=(3, 4))
        )
        # Keep the target in front of the sensor, where the angles are smooth.
        s = np.array([*rng.uniform(-0.6, 0.6, 2), 1.0])
        direction = _rotm(attitude).T @ _rotm(_qmul(misalignment, orientation)).T @ s
        root = rng.normal(size=(3, 3)) * 0.02
        covariance = root @ root.T
        np.testing.assert_allclose(
            fine_direction_angle_sigma(
                direction, attitude, orientation, misalignment, covariance
            ),
            _reference_sigma(attitude, orientation, misalignment, direction, covariance),
            rtol=1e-6,
        )


@pytest.mark.parametrize(
    ("sigma_deg", "expected"),
    # Target 20 deg off boresight, 30 deg half-angle, margin 3 sigma:
    # 20 + 3 * 3.3 = 29.9 is inside, 20 + 3 * 3.4 = 30.2 is not.
    [(0.0, True), (3.3, True), (3.4, False), (10.0, False)],
)
def test_expected_needs_the_margin_inside_the_field_of_view(
    sigma_deg: float, expected: bool
) -> None:
    a = np.deg2rad(20.0)
    covariance = np.diag([0.0, np.deg2rad(sigma_deg) ** 2, 0.0])
    args = (
        np.array([np.sin(a), 0.0, np.cos(a)]),
        IDENTITY,
        IDENTITY,
        IDENTITY,
        np.deg2rad([30.0, 30.0]),
        covariance,
        3.0,
    )
    assert fine_direction_expected(*args, True, True) is expected
    assert fine_direction_expected(*args, False, True) is False  # sensor off
    assert fine_direction_expected(*args, True, False) is False  # eclipse


def test_expected_checks_each_axis_and_the_side_of_the_sensor() -> None:
    fov = np.deg2rad([30.0, 10.0])
    covariance = np.eye(3) * np.deg2rad(1.0) ** 2

    def expected(direction: tuple[float, float, float]) -> bool:
        return fine_direction_expected(
            np.array(direction), IDENTITY, IDENTITY, IDENTITY, fov, covariance, 3.0, True, True
        )

    a = np.deg2rad(20.0)
    assert expected((np.sin(a), 0.0, np.cos(a)))  # 20 + 3 < 30 on the wide axis
    assert not expected((0.0, np.sin(a), np.cos(a)))  # 20 > 10 on the narrow axis
    assert not expected((0.0, 0.0, -1.0))  # behind the sensor
    assert not expected((0.0, 0.0, 0.0))  # no direction
