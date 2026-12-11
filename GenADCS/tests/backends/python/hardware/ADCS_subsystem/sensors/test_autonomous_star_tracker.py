"""Detailed tests for the Numba autonomous star-tracker model."""

from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import _multiply
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    _axis_angle_to_quaternion,
)


def make_tracker(
    noise: Any = None,
    orientation: Any = None,
    misalignment: Any = None,
    *,
    earth_limb_margin: float = 0.0,
) -> AutonomousStarTracker:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    return AutonomousStarTracker(
        np.zeros(3),
        identity if orientation is None else orientation,
        identity if misalignment is None else misalignment,
        1.0,
        np.eye(3) * 1e-8 if noise is None else noise,
        np.zeros(3),
        earth_limb_margin=earth_limb_margin,
    )


def test_fov_limits_tracker_availability_for_the_sun_only() -> None:
    tracker = make_tracker()
    tracker.fov_half_angle = 0.2
    attitude = np.array([1.0, 0.0, 0.0, 0.0])
    assert tracker.availability(attitude, sun_inertial=np.array([1.0, 0.0, 0.0]))
    assert not tracker.availability(attitude, sun_inertial=np.array([0.0, 0.0, 1.0]))
    # Earth's center 10 degrees off the boresight at GEO lies inside the
    # 11.5 degree cone but outside the 8.7 degree disk: the cone no longer
    # applies to Earth.
    geo = 42_164_000.0 * np.array([np.sin(0.1745), 0.0, np.cos(0.1745)])
    assert tracker.availability(attitude, earth_inertial=geo)


def test_earth_limb_tracks_range_and_keeps_sun_cone_independent() -> None:
    radius = 6_378_137.0
    attitude = np.array([1.0, 0.0, 0.0, 0.0])

    def direction(degrees: float) -> np.ndarray:
        angle = np.deg2rad(degrees)
        return np.array([np.sin(angle), 0.0, np.cos(angle)])

    limb = make_tracker()
    assert limb.earth_limb_margin == 0.0
    limb.fov_half_angle = np.deg2rad(20.0)
    low = radius + 500_000.0
    near = low * direction(45.0)
    far = 2 * radius * direction(45.0)
    # Outside the 20 degree cone but inside the 68 degree disk at 500 km.
    assert not limb.availability(attitude, near)
    assert limb.availability(np.array([0.0, 1.0, 0.0, 0.0]), near)
    assert limb.availability(attitude, far, direction(21.0))
    assert not limb.availability(attitude, far, direction(19.0))

    # At two Earth radii the limb is exactly 30 degrees from nadir.
    for margin in (0.0, 5.0):
        tracker = make_tracker(earth_limb_margin=np.deg2rad(margin))
        for offset in (-1e-6, 0.0, 1e-6):
            earth = 2 * radius * direction(30.0 + margin + offset)
            assert tracker.availability(attitude, earth) == (offset > 0)

    # At 500 km the 68-degree disk plus clearance extends behind the sensor.
    wide = make_tracker(earth_limb_margin=np.deg2rad(30.0))
    assert not wide.availability(attitude, low * direction(95.0))
    assert wide.availability(attitude, low * direction(100.0))
    blocked = make_tracker(earth_limb_margin=np.pi)
    assert not blocked.availability(attitude, low * direction(180.0))


def test_earth_limb_rejects_invalid_margin_or_range() -> None:
    for margin in (-0.01, np.pi + 0.01, np.inf, np.nan):
        with pytest.raises(ValueError):
            make_tracker(earth_limb_margin=margin)
    tracker = make_tracker()
    attitude = np.array([1.0, 0.0, 0.0, 0.0])
    for distance in (0.0, 1.0, 6_378_137.0, np.inf, np.nan):
        assert not tracker.availability(attitude, np.array([0.0, 0.0, -distance]))


def test_noiseless_quaternion_measurement_applies_mounting_in_declared_order() -> None:
    q_mount = _axis_angle_to_quaternion(np.array([0.0, 0.0, 1.0]), 0.3)
    q_misalign = _axis_angle_to_quaternion(np.array([1.0, 0.0, 0.0]), -0.2)
    q_att = _axis_angle_to_quaternion(np.array([0.0, 1.0, 0.0]), 0.5)
    tracker = make_tracker(orientation=q_mount, misalignment=q_misalign)
    actual = tracker.noiseless_biasfree_measurement(q_att)
    expected = _multiply(q_misalign, _multiply(q_mount, q_att))
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(actual), 1.0)
    np.testing.assert_allclose(tracker.noiseless_biased_measurement(q_att), expected)


def test_noisy_measurement_is_normalized_and_close_at_small_covariance() -> None:
    tracker = make_tracker(noise=np.eye(3) * 1e-12)
    q = _axis_angle_to_quaternion(np.array([1.0, 2.0, -1.0]), 0.7)
    measured = tracker.noisy_biasfree_measurement(q)
    assert measured.shape == (4,)
    assert np.all(np.isfinite(measured))
    np.testing.assert_allclose(np.linalg.norm(measured), 1.0, atol=1e-14)
    assert min(np.linalg.norm(measured - q), np.linalg.norm(measured + q)) < 1e-5


def test_noisy_biased_and_biased_measurement_follow_attitude_only_model() -> None:
    tracker = make_tracker()
    q = np.array([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(tracker.noiseless_biased_measurement(q), q)
    result = tracker.noisy_biased_measurement(q)
    assert result.shape == (4,)
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(np.linalg.norm(result), 1.0, atol=1e-14)


def test_residual_is_zero_for_equal_quaternions_and_sign_invariant() -> None:
    tracker = make_tracker()
    q = _axis_angle_to_quaternion(np.array([1.0, -2.0, 3.0]), 0.4)
    np.testing.assert_allclose(tracker.residual(q, q), np.zeros(3), atol=1e-14)
    np.testing.assert_allclose(tracker.residual(-q, q), np.zeros(3), atol=1e-14)


def test_residual_recovers_small_rotation_vector_to_first_order() -> None:
    tracker = make_tracker()
    estimate = np.array([1.0, 0.0, 0.0, 0.0])
    delta = np.array([2e-4, -3e-4, 1e-4])
    measured = _axis_angle_to_quaternion(
        delta / np.linalg.norm(delta), np.linalg.norm(delta)
    )
    np.testing.assert_allclose(tracker.residual(measured, estimate), delta, atol=1e-11)


def test_quaternion_and_mrp_jacobians_match_spec_at_zero() -> None:
    tracker = make_tracker()
    np.testing.assert_array_equal(
        tracker.jacobian_relative_quaternion(), 2.0 * np.eye(3)
    )
    np.testing.assert_array_equal(
        tracker.jacobian_relative_mrp(np.zeros(3)), 4.0 * np.eye(3)
    )


def test_angle_jacobian_is_identity_at_zero_and_finite_away_from_zero() -> None:
    tracker = make_tracker()
    np.testing.assert_allclose(
        tracker.jacobian_relative_angle_vector(np.zeros(3)), np.eye(3)
    )
    result = tracker.jacobian_relative_angle_vector(np.array([0.1, -0.2, 0.05]))
    assert result.shape == (3, 3)
    assert np.all(np.isfinite(result))


def test_mrp_jacobian_matches_residual_finite_difference_away_from_zero() -> None:
    tracker = make_tracker()
    parameters = np.array([0.12, -0.08, 0.04])
    step = 1e-6
    finite_difference = np.empty((3, 3))
    for column in range(3):
        perturbation = np.zeros(3)
        perturbation[column] = step
        plus = (
            4
            * (parameters + perturbation)
            / (1 + np.dot(parameters + perturbation, parameters + perturbation))
        )
        minus = (
            4
            * (parameters - perturbation)
            / (1 + np.dot(parameters - perturbation, parameters - perturbation))
        )
        finite_difference[:, column] = (plus - minus) / (2 * step)
    np.testing.assert_allclose(
        tracker.jacobian_relative_mrp(parameters),
        finite_difference,
        rtol=1e-8,
        atol=1e-9,
    )


def test_availability_and_mounting_adjusted_fisher_information() -> None:
    covariance = np.diag([0.2, 0.3, 0.5])
    orientation = _axis_angle_to_quaternion(np.array([0.0, 0.0, 1.0]), 0.4)
    misalignment = _axis_angle_to_quaternion(np.array([1.0, 0.0, 0.0]), -0.2)
    tracker = make_tracker(
        noise=covariance, orientation=orientation, misalignment=misalignment
    )
    assert tracker.availability()
    from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
        mounting_dcm,
    )

    rotation = mounting_dcm(orientation, misalignment)
    expected = rotation.T @ np.linalg.solve(covariance, rotation)
    np.testing.assert_allclose(tracker.fisher_information_matrix(), expected)
