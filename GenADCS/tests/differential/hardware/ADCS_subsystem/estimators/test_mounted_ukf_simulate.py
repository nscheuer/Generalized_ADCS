"""Mounted gyro and star tracker diagnostics through the plain UKF family."""

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

import GenADCS as g
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.plain_ukf_simulate_scenarios import (
    EPOCH_UTC_JD,
    FILTERS,
    IDENTITY,
    TRACK_POSITION_M,
    TRACK_VELOCITY_M_S,
)

GYRO = Rotation.from_euler("z", 63, degrees=True)
GYRO_ERROR = Rotation.from_euler("x", 7, degrees=True)
TRACKER = Rotation.from_euler("y", 18, degrees=True)
TRACKER_ERROR = Rotation.from_euler("x", -5, degrees=True)
GYRO_R = np.diag([2e-6, 5e-6, 3e-6])
TRACKER_R = np.diag([2e-5, 7e-5, 4e-5])
PRIOR_W = np.array([0.012, 0.006, -0.009])
PRIOR_Q = Rotation.from_rotvec([0.04, -0.03, 0.02])
PRIOR_P = np.diag([0.001, 0.002, 0.003, 1e-4, 3e-4, 2e-4])
TRUE_W = np.array([-0.01, 0.015, 0.021])
FIELDS = (
    "gyroscope_reading",
    "autonomous_star_tracker_reading",
    "estimated_attitude",
    "estimated_rate",
    "estimated_covariance",
    "measurement_innovation",
    "measurement_innovation_covariance",
    "normalized_innovation_squared",
    "normalized_estimation_error_squared",
    "measurement_residual",
    "kalman_gain",
)


def _quat(rotation: Rotation) -> np.ndarray:
    return rotation.as_quat()[[3, 0, 1, 2]]


def _rot(quaternion: np.ndarray) -> Rotation:
    return Rotation.from_quat(quaternion[..., [1, 2, 3, 0]])


def _run(filter_name: str, backend: str, gyro_first: bool) -> dict[str, np.ndarray]:
    gyro = Gyroscope(
        np.zeros(3), _quat(GYRO), _quat(GYRO_ERROR), 1.0, GYRO_R, np.zeros(3)
    )
    tracker = AutonomousStarTracker(
        np.zeros(3),
        _quat(TRACKER),
        _quat(TRACKER_ERROR),
        1.0,
        TRACKER_R,
        np.zeros(3),
        fov_half_angle=0.3,
    )
    estimator = FILTERS[filter_name](
        _quat(PRIOR_Q), PRIOR_W.copy(), PRIOR_P.copy(), 1e-8, alpha=0.7
    )
    satellite = g.Satellite(
        g.SatelliteGeometry(4.0, np.eye(3)),
        g.ADCSSubsystem(
            sensors=[gyro, tracker] if gyro_first else [tracker, gyro],
            estimator=estimator,
        ),
    )
    state = g.State(
        g.AttitudeState(IDENTITY, TRUE_W),
        g.OrbitalState.from_cartesian(
            TRACK_POSITION_M, TRACK_VELOCITY_M_S, EPOCH_UTC_JD
        ),
    )
    result = g.simulate(
        satellite,
        g.Environment(ephemeris=g.DE421()),
        g.DynamicsConfig(),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=3.0, progress=False),
        backend=backend,
        seed=37,
        model_satellite=satellite,  # the filter knows both misalignments
        resultsformat=g.ResultsFormat(
            **dict.fromkeys(FIELDS, True),
            satellite_attitude=True,
            satellite_rate=True,
        ),
    )
    return result.satellites["sat_000"].fields


def _check_first_tick(
    fields: dict[str, np.ndarray], batched: bool, gyro_first: bool
) -> None:
    # At t=0 the prior has independent attitude and rate errors. The tracker
    # rotates the attitude error into its frame, and the gyro rotates rate.
    # Solve the two independent observations in tracker, gyro order.
    tracker = TRACKER_ERROR * TRACKER
    gyro = (GYRO_ERROR * GYRO).as_matrix()
    star_reading = _rot(fields["autonomous_star_tracker_reading"][0])
    gyro_reading = fields["gyroscope_reading"][0]
    # The true attitude starts at identity. Bound the seeded measurement
    # noise so a shared sensor/estimator mount error cannot pass unnoticed.
    assert np.all(np.abs(gyro_reading - gyro @ TRUE_W) < 6 * np.sqrt(GYRO_R.diagonal()))
    star_noise = (star_reading * tracker.inv()).as_rotvec()
    assert np.all(np.abs(star_noise) < 6 * np.sqrt(TRACKER_R.diagonal()))
    innovation = np.r_[
        (star_reading * (tracker * PRIOR_Q).inv()).as_rotvec(),
        gyro_reading - gyro @ PRIOR_W,
    ]
    h = block_diag(tracker.as_matrix(), gyro)
    s = h @ PRIOR_P @ h.T + block_diag(TRACKER_R, GYRO_R)
    gain = np.linalg.solve(s, h @ PRIOR_P).T
    correction = gain @ innovation
    attitude = Rotation.from_rotvec(correction[:3]) * PRIOR_Q
    rate = PRIOR_W + correction[3:]
    np.testing.assert_allclose(
        fields["estimated_attitude"][0], _quat(attitude), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(fields["estimated_rate"][0], rate, atol=1e-12, rtol=0)

    # The sequential filters record the last sensor. The batched filter
    # records the first three rows, but its NIS scores the joint innovation.
    gyro_recorded = gyro_first if batched else not gyro_first
    rows = slice(3, 6) if gyro_recorded else slice(0, 3)
    if batched:
        residual = (innovation - h @ correction)[rows]
        nis = innovation @ np.linalg.solve(s, innovation)
    else:
        residual = (
            gyro_reading - gyro @ rate
            if gyro_recorded
            else (star_reading * (tracker * attitude).inv()).as_rotvec()
        )
        nis = innovation[rows] @ np.linalg.solve(s[rows, rows], innovation[rows])

    expected = {
        "measurement_innovation": innovation[rows],
        "measurement_innovation_covariance": s[rows, rows].ravel(),
        "measurement_residual": residual,
        "kalman_gain": gain[:, rows].ravel(),
        "normalized_innovation_squared": [nis],
    }
    for name, value in expected.items():
        np.testing.assert_allclose(
            fields[name][0], value, rtol=1e-9, atol=1e-12, err_msg=name
        )


def _check_nees(fields: dict[str, np.ndarray]) -> None:
    # Left attitude error and body-rate error must include the cross terms
    # that appear once the propagation couples attitude and rate.
    attitude = (
        _rot(fields["satellite_attitude"]) * _rot(fields["estimated_attitude"]).inv()
    )
    rate = fields["satellite_rate"] - fields["estimated_rate"]
    error = np.column_stack((attitude.as_rotvec(), rate))
    covariance = fields["estimated_covariance"].reshape(-1, 6, 6)
    expected = [e @ np.linalg.solve(p, e) for e, p in zip(error, covariance)]
    np.testing.assert_allclose(
        fields["normalized_estimation_error_squared"][:, 0], expected, rtol=1e-9
    )


@pytest.mark.parametrize("filter_name", FILTERS)
@pytest.mark.parametrize(
    "gyro_first", (True, False), ids=("gyro-first", "tracker-first")
)
def test_mounted_ukf_diagnostics(filter_name: str, gyro_first: bool) -> None:
    runs = {
        name: _run(filter_name, name, gyro_first) for name in ("Python", "C", "Rust")
    }
    for backend, fields in runs.items():
        for name in FIELDS:
            assert fields[name].shape[0] == 7
            assert np.isfinite(fields[name]).all(), (backend, name)
            if backend != "Python":
                np.testing.assert_allclose(
                    fields[name],
                    runs["Python"][name],
                    rtol=1e-9,
                    atol=1e-11,
                    err_msg=f"{backend} {name}",
                )
        _check_first_tick(fields, filter_name == "batched_ukf", gyro_first)
        _check_nees(fields)
