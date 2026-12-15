"""Independent, single-tick MEKF consistency experiment through simulate()."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_mekf_gyro_posterior_and_consistency(backend: str) -> None:
    """A mounted gyro observes only rate at t=0, with no time propagation.

    Independent attitude and rate priors make this an exact Gaussian rate
    update. The attitude stays at its prior, but its sampled error contributes
    three degrees of freedom to the six-state NEES.
    """
    n = 128
    rng = np.random.default_rng(7401)
    prior_q = Rotation.from_euler("y", 90, degrees=True)
    prior_w = np.array([0.01, -0.02, 0.005])
    attitude_cov = np.diag([1e-4, 4e-4, 9e-4])
    rate_cov = 1e-6 * np.array([[5, 1, -1], [1, 4, 0], [-1, 0, 3]])
    noise = 1e-6 * np.array([[2, 0, 1], [0, 3, -1], [1, -1, 4]])
    prior = np.zeros((6, 6))
    prior[:3, :3] = attitude_cov
    prior[3:, 3:] = rate_cov
    # Body to sensor is a +90 degree rotation about Z.
    mount = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    gyro = Gyroscope(
        np.zeros(3),
        np.array([1.0, 0, 0, 1.0]) / np.sqrt(2),
        np.array([1.0, 0, 0, 0]),
        1.0,
        noise,
        np.zeros(3),
    )
    estimator = AttitudeMEKF(prior_q.as_quat()[[3, 0, 1, 2]], prior_w, prior, 0.0)
    satellite = Satellite(
        SatelliteGeometry(4.0, np.eye(3)),
        ADCSSubsystem(sensors=[gyro], estimator=estimator),
    )
    fmt = ResultsFormat(
        gyroscope_reading=True,
        estimated_rate=True,
        estimated_covariance=True,
        normalized_innovation_squared=True,
        normalized_estimation_error_squared=True,
    )
    # Compute the posterior by adding independent information matrices.
    precision = np.linalg.inv(rate_cov) + mount.T @ np.linalg.solve(noise, mount)
    expected_cov = prior.copy()
    expected_cov[3:, 3:] = np.linalg.inv(precision)
    innovation_cov = mount @ rate_cov @ mount.T + noise
    nis = np.empty(n)
    nees = np.empty(n)
    for i, error in enumerate(rng.multivariate_normal(np.zeros(6), prior, size=n)):
        # Left attitude errors are expressed in the body frame. A nonidentity
        # prior and unequal axis variances expose a frame swap in the NEES.
        truth_q = Rotation.from_rotvec(error[:3]) * prior_q
        truth_w = prior_w + error[3:]
        state = State(
            AttitudeState(truth_q.as_quat()[[3, 0, 1, 2]], truth_w),
            OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2461000.5),
        )
        result = simulate(
            satellite,
            Environment(),
            DynamicsConfig(),
            state,
            CoupledSolver(CoupledRK4Propagator(0.25), tf=0.0, progress=False),
            backend=backend,
            resultsformat=fmt,
            seed=101 + i,
        )
        fields = result.satellites["sat_000"].fields
        measurement = fields["gyroscope_reading"][0]
        expected_w = np.linalg.solve(
            precision,
            np.linalg.solve(rate_cov, prior_w)
            + mount.T @ np.linalg.solve(noise, measurement),
        )
        np.testing.assert_allclose(
            fields["estimated_rate"][0], expected_w, rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(
            fields["estimated_covariance"][0].reshape(6, 6),
            expected_cov,
            rtol=0,
            atol=1e-16,
        )
        residual = measurement - mount @ prior_w
        rate_error = truth_w - expected_w
        nis[i] = fields["normalized_innovation_squared"][0, 0]
        nees[i] = fields["normalized_estimation_error_squared"][0, 0]
        np.testing.assert_allclose(
            nis[i], residual @ np.linalg.solve(innovation_cov, residual), rtol=1e-10
        )
        np.testing.assert_allclose(
            nees[i],
            error[:3] @ np.linalg.solve(attitude_cov, error[:3])
            + rate_error @ precision @ rate_error,
            rtol=1e-10,
        )

    # Each trial draws fresh truth and independent gyro noise. For chi-square
    # k, the mean of n trials has standard deviation sqrt(2k/n).
    for statistic, k in ((nis, 3), (nees, 6)):
        assert abs(np.mean(statistic) - k) < 5 * np.sqrt(2 * k / n)
