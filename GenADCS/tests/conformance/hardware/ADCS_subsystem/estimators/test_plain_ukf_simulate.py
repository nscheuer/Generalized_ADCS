"""Plain UKF-family filters through ``simulate()`` on every backend and solver.

``AttitudeSequentialUKF``, ``AttitudeSequentialSRUKF`` and ``AttitudeBatchedUKF``
(there is no batched square-root filter) run on the split, coupled RK4 and
coupled DOP853 solvers. Two checks, neither of which uses one backend as the
reference for another:

* Gyro only. The filters run with ``propagation="constant_rate"``: a constant
  rate with white angular acceleration, and a body-aligned gyroscope reads the rate, so the rate
  estimate and its covariance follow the linear Kalman recursion exactly: the
  unscented transform is exact for a linear map. The recursion is written in
  NumPy from the configured prior, noise and the recorded readings.
* Known truth. With a spherical inertia and no torque the true rate is
  constant. A gyroscope, a magnetometer and a star tracker with noise must
  bring a first guess that is 0.44 rad off to within stated multiples of the
  sensor noise.
"""

import numpy as np
import pytest

from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.plain_ukf_simulate_scenarios import (
    ACCELERATION_PSD,
    BACKENDS,
    FILTERS,
    GYRO_COVARIANCE,
    GYRO_DT,
    GYRO_EVERY,
    GYRO_TF,
    PRIOR_RATE,
    PRIOR_RATE_COVARIANCE,
    SOLVERS,
    STAR_TRACKER_SIGMA,
    TRACK_DT,
    TRACK_EVERY,
    TRACK_GYRO_SIGMA,
    TRACK_PRIOR_ROTATION,
    TRACK_TF,
    run_gyro_only,
    run_tracking,
)


def _kalman_rate_reference(readings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rate estimate and rate covariance after every gyro update."""
    rate = PRIOR_RATE.copy()
    covariance = PRIOR_RATE_COVARIANCE.copy()
    rates, covariances = [], []
    for k, reading in enumerate(readings):
        if k:
            covariance = covariance + ACCELERATION_PSD * (GYRO_DT * GYRO_EVERY)
        innovation_covariance = covariance + GYRO_COVARIANCE
        gain = covariance @ np.linalg.inv(innovation_covariance)
        rate = rate + gain @ (reading - rate)
        covariance = covariance - gain @ innovation_covariance @ gain.T
        rates.append(rate)
        covariances.append(covariance)
    return np.array(rates), np.array(covariances)


def _angle_between(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Rotation angle [rad] between rows of two unit-quaternion arrays."""
    return 2.0 * np.arccos(np.clip(np.abs(np.sum(first * second, axis=1)), 0.0, 1.0))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("filter_name", FILTERS)
def test_gyro_only_rate_follows_the_linear_kalman_recursion(
    filter_name: str, solver_name: str, backend: str
) -> None:
    fields = run_gyro_only(filter_name, solver_name, backend)
    rows = int(round(GYRO_TF / (GYRO_DT * GYRO_EVERY))) + 1
    readings = fields["gyroscope_reading"]
    assert readings.shape == (rows, 3)
    rate, covariance = _kalman_rate_reference(readings)

    # The prior rate is 0.04 rad/s off about x, forty gyro sigmas, so a filter
    # that skipped or misweighted the update cannot pass by being close.
    assert np.abs(readings[0] - PRIOR_RATE).max() > 0.03

    # Rates are about 1e-2 rad/s and the recursion is 21 linear updates, so
    # only rounding separates the two (worst seen 6e-17 rad/s and 7e-13).
    np.testing.assert_allclose(fields["estimated_rate"], rate, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(
        fields["estimated_rate_covariance"].reshape(rows, 3, 3),
        covariance,
        rtol=1e-10,
        atol=1e-18,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("filter_name", FILTERS)
def test_noisy_sensors_bring_a_wrong_first_guess_to_the_truth(
    filter_name: str, solver_name: str, backend: str
) -> None:
    fields = run_tracking(filter_name, solver_name, backend)
    rows = int(round(TRACK_TF / (TRACK_DT * TRACK_EVERY))) + 1
    truth = fields["satellite_attitude"]
    assert truth.shape == (rows, 4)
    # The scenario keeps the star tracker clear of the Sun and the Earth limb.
    assert np.all(np.isfinite(fields["autonomous_star_tracker_reading"]))
    # Truth starts at the identity, so the first guess is off by |rotation|.
    assert np.linalg.norm(TRACK_PRIOR_ROTATION) > 0.4

    attitude_error = _angle_between(fields["estimated_attitude"], truth)
    rate_error = np.abs(fields["estimated_rate"] - fields["satellite_rate"])
    settled = slice(rows // 2, None)
    # Total attitude error below five star-tracker sigmas (1e-4 rad per axis)
    # and each rate component below one gyro sigma (1e-4 rad/s) over the
    # second half of the run; worst seen 1.9e-4 rad and 3.0e-5 rad/s.
    assert attitude_error[settled].max() < 5.0 * STAR_TRACKER_SIGMA
    assert rate_error[settled].max() < TRACK_GYRO_SIGMA

    # The filter's own covariance agrees with that error: positive, and the
    # error stays inside five of its sigmas.
    covariance = fields["estimated_attitude_covariance"].reshape(rows, 3, 3)
    sigma = np.sqrt(np.trace(covariance, axis1=1, axis2=2))
    assert np.all(np.linalg.eigvalsh(covariance[settled]) > 0.0)
    assert np.all(attitude_error[settled] < 5.0 * sigma[settled])
