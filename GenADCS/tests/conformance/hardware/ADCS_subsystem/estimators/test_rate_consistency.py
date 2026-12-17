"""Multi-tick consistency of the observable rate or rate-plus-bias gyro signal."""

import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.stats import chi2

from GenADCS import (
    ADCSSubsystem,
    DynamicsConfig,
    Environment,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeEstimator,
    AttitudeMEKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.plain_ukf_simulate_scenarios import (
    BACKENDS,
    IDENTITY,
    _solver,
    _state,
)

AUGMENTED = (AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF)
FILTERS = (
    AttitudeMEKF,
    AttitudeEKF,
    AttitudeBatchedUKF,
    AttitudeSequentialUKF,
    AttitudeSequentialSRUKF,
    *AUGMENTED,
)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cls", FILTERS, ids=[cls.__name__ for cls in FILTERS])
def test_gyro_rate_consistency(backend: str, cls: type[AttitudeEstimator]) -> None:
    """A torque-free spherical body has constant rate, independent of attitude.

    In the sensor frame z = M w + b + noise. Augmented filters estimate the
    constant gyro bias jointly with rate. The observations cannot separate
    them, so the posterior must retain their cross-covariance.
    """
    augmented = cls in AUGMENTED
    trials, ticks = 64, 4
    rng = np.random.default_rng(4321)
    rate = np.array([0.01, -0.02, 0.005])
    rate_cov = 1e-7 * np.array([[2, 1, 0], [1, 5, 1], [0, 1, 3]])
    bias_cov = np.diag([2e-8, 1e-8, 3e-8])
    noise = 1e-8 * np.array([[3, 0, 1], [0, 4, -1], [1, -1, 2]])
    # The gyro is mounted at +90 degrees about body z.
    mount = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    h = np.hstack((mount, np.eye(3))) if augmented else mount
    mean = np.r_[rate, np.zeros(3)] if augmented else rate
    prior = block_diag(rate_cov, bias_cov) if augmented else rate_cov
    n_att = 4 if cls is AttitudeEKF else 3
    covariance = block_diag(1e-5 * np.eye(n_att), prior)
    estimator = cls(IDENTITY, rate, covariance, 0.0)
    fmt = ResultsFormat(
        gyroscope_reading=True,
        estimated_rate=True,
        estimated_covariance=True,
        estimated_sensor_biases=augmented,
        normalized_innovation_squared=not augmented,
    )
    # Accumulate independent information from each reading, with zero process noise.
    precision = np.linalg.inv(prior)
    weight = np.linalg.solve(noise, h).T
    posterior = np.array(
        [np.linalg.inv(precision + k * (weight @ h)) for k in range(ticks + 1)]
    )
    nis = np.empty((trials, ticks))
    rate_nees = np.empty_like(nis)
    for i, truth in enumerate(rng.multivariate_normal(mean, prior, size=trials)):
        gyro = Gyroscope(
            np.zeros(3),
            np.array([1.0, 0, 0, 1.0]) / np.sqrt(2),
            IDENTITY,
            1.0,
            noise,
            truth[3:] if augmented else np.zeros(3),
            estimate_bias=augmented,
        )
        satellite = Satellite(
            SatelliteGeometry(4.0, np.eye(3)),
            ADCSSubsystem(sensors=[gyro], estimator=estimator, N=1),
        )
        run = simulate(
            satellite,
            Environment(),
            DynamicsConfig(forces=[], torques=[]),
            _state(truth[:3]),
            _solver("rk4", 0.25, 0.25 * (ticks - 1)),
            backend=backend,
            resultsformat=fmt,
            seed=137 + i,
        ).satellites["sat_000"]
        estimates = run.estimated_rate
        if augmented:
            estimates = np.hstack((estimates, run.estimated_sensor_biases))
        size = len(covariance)
        blocks = run.estimated_covariance.reshape(ticks, size, size)[:, n_att:, n_att:]
        np.testing.assert_allclose(blocks, posterior[1:], rtol=1e-9, atol=2e-18)
        assert run.gyroscope_reading.shape == (ticks, 3)
        information = precision @ mean
        for k, reading in enumerate(run.gyroscope_reading):
            prediction = posterior[k] @ information
            residual = reading - h @ prediction
            innovation_cov = noise + h @ posterior[k] @ h.T
            expected_nis = residual @ np.linalg.solve(innovation_cov, residual)
            if augmented:
                # These filters lack a recorded NIS. With no process noise,
                # the previous posterior predicts the next rate and bias.
                predicted = estimates[k - 1] if k else mean
                covariance_before = blocks[k - 1] if k else prior
                innovation = reading - h @ predicted
                s = noise + h @ covariance_before @ h.T
                nis[i, k] = innovation @ np.linalg.solve(s, innovation)
            else:
                nis[i, k] = run.normalized_innovation_squared[k, 0]
            np.testing.assert_allclose(nis[i, k], expected_nis, rtol=1e-9, atol=1e-10)
            information += weight @ reading
            expected = posterior[k + 1] @ information
            np.testing.assert_allclose(estimates[k], expected, rtol=0, atol=1e-13)
            error = truth[:3] - estimates[k, :3]
            rate_nees[i, k] = error @ np.linalg.solve(blocks[k, :3, :3], error)

    # At each tick the trials are independent. Successive posterior errors
    # in one trial are correlated, so do not pool their degrees of freedom.
    low, high = chi2.interval(1 - 1e-6, df=3 * trials)
    for statistic in (nis, rate_nees):
        totals = statistic.sum(axis=0)
        assert np.all((low < totals) & (totals < high)), totals / trials
