"""Detailed tests for the Numba autonomous star-tracker model."""

from typing import Any

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import _multiply
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    _axis_angle_to_quaternion,
)


def make_tracker(
    noise: Any = None, orientation: Any = None, misalignment: Any = None
) -> AutonomousStarTracker:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    return AutonomousStarTracker(
        np.zeros(3),
        identity if orientation is None else orientation,
        identity if misalignment is None else misalignment,
        1.0,
        np.eye(3) * 1e-8 if noise is None else noise,
        np.zeros(3),
    )


def test_fov_limits_tracker_availability() -> None:
    tracker = make_tracker()
    tracker.fov_half_angle = 0.2
    attitude = np.array([1.0, 0.0, 0.0, 0.0])
    assert tracker.availability(attitude, earth_inertial=np.array([1.0, 0.0, 0.0]))
    assert not tracker.availability(attitude, earth_inertial=np.array([0.0, 0.0, 1.0]))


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


# Star-field gates. Expected values come from hand geometry: with the
# identity mounting the tracker +Z axis in inertial coordinates is the third
# row of the attitude's active rotation matrix.
def _tilted(degrees: float) -> np.ndarray:
    """+Z tilted toward +X by ``degrees`` (explicit rotation about +Y)."""
    a = np.deg2rad(degrees)
    return np.array([np.sin(a), 0.0, np.cos(a)])


def _five_stars():
    from GenADCS.backends.python.environment import StarCatalogue

    return StarCatalogue([_tilted(d) for d in (0, 2, 4, 6, 8)], [1.0, 2.0, 3.0, 4.0, 5.0])


def _gated(**kwargs: Any) -> AutonomousStarTracker:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    return AutonomousStarTracker(
        np.zeros(3), identity, identity, 1.0, np.eye(3) * 1e-8, np.zeros(3), **kwargs
    )


def test_star_gates_default_off() -> None:
    tracker = make_tracker()
    assert tracker.min_stars == 0 and tracker.moon_exclusion_half_angle == 0.0
    assert tracker.star_catalogue is None
    assert tracker.star_fov_half_angle == np.deg2rad(10.0)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    assert tracker.availability(identity, moon_inertial=np.array([0.0, 0.0, 3.844e8]))
    assert len(_gated(min_stars=1).star_catalogue) == 30


def test_boresight_matches_hand_rotation() -> None:
    from GenADCS.backends.python.environment.star_catalogue.kernels import (
        sensor_boresight_inertial,
    )

    q = _axis_angle_to_quaternion(np.array([1.0, 0.0, 0.0]), np.deg2rad(30.0))
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    # R = [[1,0,0],[0,c,-s],[0,s,c]]; its third row is [0, sin 30, cos 30].
    np.testing.assert_allclose(
        sensor_boresight_inertial(q, identity, identity), [0.0, 0.5, np.sqrt(3) / 2], atol=1e-15
    )


def test_min_stars_thresholds_on_synthetic_catalogue() -> None:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    for min_stars, expected in ((4, True), (5, True), (6, False)):
        tracker = _gated(min_stars=min_stars, star_catalogue=_five_stars())
        assert tracker.availability(identity) is expected
    assert not _gated(min_stars=5, star_fov_half_angle=np.deg2rad(7.0), star_catalogue=_five_stars()).availability(identity)
    # At 7000 km on -Z the Earth hides the +Z sky; on +Z it does not.
    tracker = _gated(min_stars=1, star_catalogue=_five_stars())
    assert tracker.availability(identity, position=np.array([0.0, 0.0, 7.0e6]))
    assert not tracker.availability(identity, position=np.array([0.0, 0.0, -7.0e6]))


def test_moon_exclusion_cone_by_hand() -> None:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    tracker = _gated(moon_exclusion_half_angle=np.deg2rad(10.0))
    assert not tracker.availability(identity, moon_inertial=3.844e8 * _tilted(9.0))
    assert tracker.availability(identity, moon_inertial=3.844e8 * _tilted(11.0))
    assert tracker.availability(identity)


def test_star_gate_arguments_are_validated() -> None:
    import pytest

    for kwargs in (
        {"min_stars": -1},
        {"min_stars": 1.5},
        {"star_fov_half_angle": 0.0},
        {"moon_exclusion_half_angle": -0.1},
    ):
        with pytest.raises(ValueError):
            _gated(**kwargs)


def test_sampler_packs_star_gates_per_tracker() -> None:
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        prepare_sensor_errors,
    )

    trackers = [
        _gated(min_stars=2, star_fov_half_angle=0.1, star_catalogue=_five_stars()),
        make_tracker(),
        _gated(min_stars=1, moon_exclusion_half_angle=0.3),
    ]
    errors = prepare_sensor_errors(trackers, 1.0)
    gate, rows, directions = errors[8], errors[9], errors[10]
    np.testing.assert_array_equal(
        gate, [[2, 0.1, 0.0], [0, np.deg2rad(10.0), 0.0], [1, np.deg2rad(10.0), 0.3]]
    )
    np.testing.assert_array_equal(rows, [[0, 5], [0, 0], [5, 30]])
    np.testing.assert_array_equal(directions[:5], _five_stars().directions)
    assert directions.shape == (35, 3)
