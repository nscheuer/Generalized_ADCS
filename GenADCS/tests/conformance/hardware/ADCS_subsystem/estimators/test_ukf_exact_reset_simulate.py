"""Conformance: the first update of the unscented filters from a loose prior, through simulate().

A gyroscope and a star tracker (identity mounts) and a prior that is 0.88 rad
from the truth with 0.5 rad standard deviation per axis. The satellite and the
estimator are built from the public Python API and handed to
``simulate(backend=...)`` for the five unscented filters.

The first update happens at t = 0 with no prediction before it. Both sensors
are linear in the error chart ``q_true = Exp(e) q_est``, so the update before
the reset is the linear Kalman update, written out in numpy here from the
recorded readings (no GenADCS estimator code): the gyroscope first, then the
star tracker. The star tracker moves the estimate by about 0.88 rad, and the
covariance is then reset with the left Jacobian of SO(3), ``J_l(delta)``.

Checks, per backend and filter:

* the recorded estimate and covariance at t = 0 equal the numpy posterior;
* the NEES at t = 0 (computed here from the recorded truth, estimate and
  covariance, and equal to the recorded NEES where the filter records one)
  equals the NEES of the numpy posterior against
  the recorded truth, and differs from the NEES that the first-order reset
  ``I + [delta x] / 2`` would give by more than the tolerance;
* over 12 seeds and the first five updates the mean NEES (6 states) stays
  inside the 99.9% interval of a consistent filter.
"""

from typing import Any

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeBatchedUKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("Python", "C", "Rust")
KINDS = (
    AttitudeSequentialUKF,
    AttitudeSequentialSRUKF,
    AttitudeBatchedUKF,
    AugmentedAttitudeUKF,
    AugmentedAttitudeSRUKF,
)
SEEDS = 12

TRUE_Q = np.array([0.82, 0.31, -0.42, 0.23]) / np.linalg.norm([0.82, 0.31, -0.42, 0.23])
TRUE_RATE = np.array([0.004, -0.006, 0.005])
PRIOR_ERROR = np.array([0.5, -0.6, 0.4])  # rotation vector, 0.88 rad
PRIOR_RATE_ERROR = np.array([0.003, -0.002, 0.004])
PRIOR_P = np.diag([0.25, 0.25, 0.25, 2.5e-5, 2.5e-5, 2.5e-5])
GYRO_NOISE = np.eye(3) * 1e-8
TRACKER_NOISE = np.eye(3) * 1e-6


def _cross_matrix(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _exp(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.concatenate(([1.0], 0.5 * v))
    return np.concatenate(([np.cos(0.5 * angle)], np.sin(0.5 * angle) * v / angle))


def _log(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    norm = float(np.linalg.norm(q[1:]))
    if norm < 1e-15:
        return 2.0 * q[1:]
    return 2.0 * np.arctan2(norm, q[0]) * q[1:] / norm


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate(
        (
            [a[0] * b[0] - a[1:] @ b[1:]],
            a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]),
        )
    )


def _conjugate(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def _left_jacobian(v: np.ndarray) -> np.ndarray:
    """J_l(v) = I + (1 - cos t)/t^2 [v x] + (t - sin t)/t^3 [v x]^2, t = |v|."""
    t = float(np.linalg.norm(v))
    k = _cross_matrix(v)
    return np.eye(3) + (1.0 - np.cos(t)) / t**2 * k + (t - np.sin(t)) / t**3 * k @ k


PRIOR_Q = _mul(_exp(-PRIOR_ERROR), TRUE_Q)
PRIOR_RATE = TRUE_RATE - PRIOR_RATE_ERROR


def _first_update(
    gyro_reading: np.ndarray, tracker_reading: np.ndarray, exact_reset: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posterior (q, w, P) at t = 0: linear gyroscope update, then star tracker update and reset."""
    h_rate = np.hstack((np.zeros((3, 3)), np.eye(3)))
    h_att = np.hstack((np.eye(3), np.zeros((3, 3))))
    # Gyroscope: the prior has no attitude-rate correlation, so the attitude does not move.
    s = h_rate @ PRIOR_P @ h_rate.T + GYRO_NOISE
    gain = PRIOR_P @ h_rate.T @ np.linalg.inv(s)
    w = PRIOR_RATE + (gain @ (gyro_reading - PRIOR_RATE))[3:]
    p = PRIOR_P - gain @ s @ gain.T
    # Star tracker: residual Log(z q_est^-1), then the reset about the moved estimate.
    s = h_att @ p @ h_att.T + TRACKER_NOISE
    gain = p @ h_att.T @ np.linalg.inv(s)
    delta = gain @ _log(_mul(tracker_reading, _conjugate(PRIOR_Q)))
    p = p - gain @ s @ gain.T
    reset = np.eye(6)
    if exact_reset:
        reset[:3, :3] = _left_jacobian(delta[:3])
    else:
        reset[:3, :3] += 0.5 * _cross_matrix(delta[:3])
    return _mul(_exp(delta[:3]), PRIOR_Q), w + delta[3:], reset @ p @ reset.T


def _nees(truth_q: Any, truth_w: Any, q: Any, w: Any, p: Any) -> float:
    error = np.concatenate((_log(_mul(np.asarray(truth_q), _conjugate(np.asarray(q)))), truth_w - w))
    return float(error @ np.linalg.solve(np.asarray(p).reshape(6, 6), error))


def _run(cls: Any, backend: str, seed: int) -> dict[str, np.ndarray]:
    estimator = cls(PRIOR_Q, PRIOR_RATE, PRIOR_P, 1e-10)
    sensors = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, GYRO_NOISE, np.zeros(3)),
        AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 10.0, TRACKER_NOISE, np.zeros(3)),
    ]
    satellite = Satellite(
        SatelliteGeometry(10.0, np.diag([0.1, 0.1, 0.1]), []),
        ADCSSubsystem(sensors=sensors, estimator=estimator),
    )
    state = State(
        AttitudeState(TRUE_Q, TRUE_RATE),
        OrbitalState.from_cartesian((6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=2.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            gyroscope_reading=True,
            autonomous_star_tracker_reading=True,
            estimated_attitude=True,
            estimated_rate=True,
            estimated_covariance=True,
            normalized_estimation_error_squared=True,
        ),
        seed=seed,
    )
    return next(iter(result.satellites.values())).fields


@pytest.mark.parametrize("cls", KINDS, ids=[cls.__name__ for cls in KINDS])
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_first_update_from_a_loose_prior(backend: str, cls: Any) -> None:
    mean_nees = []
    for seed in range(SEEDS):
        fields = _run(cls, backend, seed)
        truth_q, truth_w = fields["satellite_attitude"], fields["satellite_rate"]
        recorded = np.asarray(fields["normalized_estimation_error_squared"]).reshape(-1)
        nees = [
            _nees(
                truth_q[k], truth_w[k], fields["estimated_attitude"][k],
                fields["estimated_rate"][k], fields["estimated_covariance"][k],
            )
            for k in range(5)
        ]
        # The augmented filters do not record the NEES on every backend; where
        # it is recorded it must equal the value computed here.
        if np.all(np.isfinite(recorded[:5])):
            np.testing.assert_allclose(recorded[:5], nees, rtol=1e-6)
        else:
            assert cls in (AugmentedAttitudeUKF, AugmentedAttitudeSRUKF)
        mean_nees.append(np.mean(nees))

        gyro = np.asarray(fields["gyroscope_reading"][0]).reshape(-1)
        tracker = np.asarray(fields["autonomous_star_tracker_reading"][0]).reshape(-1)
        q_ref, w_ref, p_ref = _first_update(gyro, tracker)
        assert np.linalg.norm(_log(_mul(q_ref, _conjugate(PRIOR_Q)))) > 0.85
        assert (
            np.linalg.norm(_log(_mul(np.asarray(fields["estimated_attitude"][0]), _conjugate(q_ref))))
            < 1e-9
        )
        np.testing.assert_allclose(fields["estimated_rate"][0], w_ref, atol=1e-10)
        p0 = np.asarray(fields["estimated_covariance"][0]).reshape(6, 6)
        np.testing.assert_allclose(p0, p_ref, rtol=1e-6, atol=1e-13)

        # NEES at the first update: equal to the numpy value, and not the value
        # of the first-order reset.
        expected = _nees(truth_q[0], truth_w[0], q_ref, w_ref, p_ref)
        first_order = _nees(truth_q[0], truth_w[0], *_first_update(gyro, tracker, exact_reset=False))
        assert nees[0] == pytest.approx(expected, rel=1e-5)
        assert abs(first_order - expected) > 1e-3 * expected

    # 60 values of a 6-state NEES: a consistent filter has mean 6. The 99.9%
    # interval of the mean of 60 independent chi-square(6) values is 4.6 to 7.5;
    # the five ticks of a run are correlated, so the bounds are a little wider.
    assert 4.0 < float(np.mean(mean_nees)) < 8.5
