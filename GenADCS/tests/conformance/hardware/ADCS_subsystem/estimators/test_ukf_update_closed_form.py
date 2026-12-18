"""Single UKF-family updates against closed-form gains, weights and diagnostics.

A gyroscope reading is linear in the rate, so the unscented update equals the
Kalman update for any sigma-point spread. A magnetometer reading is non-linear
in the attitude, so the central covariance weight enters its innovation
covariance. The expected values are written out here with NumPy. No
GenADCS filter code computes them. ``alpha = 0.5`` makes that weight negative,
which the square-root filter must apply as a downdate.
"""

import numpy as np
import pytest

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.plain_ukf_simulate_scenarios import (
    BACKENDS,
    EPOCH_UTC_JD,
    FILTERS,
    IDENTITY,
    POSITION_M,
    VELOCITY_M_S,
)

TRUE_RATE = np.array([0.01, -0.015, 0.02])  # rad/s
PRIOR_RATE = np.array([0.05, -0.02, 0.03])  # rad/s
PRIOR_RATE_COVARIANCE = np.diag([1e-3, 2e-3, 3e-3])  # (rad/s)^2
PRIOR_ATTITUDE_VARIANCE = 1e-2  # rad^2
GYRO_BIAS = np.array([2e-3, -1e-3, 5e-4])  # rad/s, constant and known
# Lower-triangular factor of a gyro covariance with correlated axes. R = L L^T
# differs from L^T L, so a transposed factor gives a different update.
GYRO_FACTOR = np.array([[1e-3, 0.0, 0.0], [8e-4, 2e-3, 0.0], [-6e-4, 1e-3, 1.5e-3]])  # rad/s
GYRO_COVARIANCE = GYRO_FACTOR @ GYRO_FACTOR.T


def _state(rate: np.ndarray) -> State:
    return State(
        AttitudeState(IDENTITY, rate),
        OrbitalState.from_cartesian(POSITION_M, VELOCITY_M_S, EPOCH_UTC_JD),
    )


def _squared_distance(residual: np.ndarray, covariance: np.ndarray) -> float:
    weighted: np.ndarray = np.linalg.solve(covariance, residual)
    return float(np.dot(residual, weighted))


def _first_update(
    backend: str,
    kind: str,
    gyro: Gyroscope,
    prior_rate: np.ndarray,
    prior: np.ndarray,
    alpha: float,
) -> dict[str, np.ndarray]:
    estimator = FILTERS[kind](IDENTITY, prior_rate, prior, 0.0, alpha=alpha)
    satellite = Satellite(
        SatelliteGeometry(10.0, np.eye(3), []),
        ADCSSubsystem(sensors=[gyro], estimator=estimator),
    )
    return (
        simulate(
            satellite,
            Environment(),
            DynamicsConfig(forces=[], torques=[]),
            _state(TRUE_RATE),
            CoupledSolver(CoupledRK4Propagator(0.25), tf=0.0, progress=False),
            backend=backend,
            seed=23,
            # The analytical update assumes a calibrated, known gyro bias.
            model_satellite=satellite,
            resultsformat=ResultsFormat(
                gyroscope_reading=True,
                estimated_attitude=True,
                estimated_rate=True,
                estimated_covariance=True,
                measurement_innovation=True,
                measurement_innovation_covariance=True,
                normalized_innovation_squared=True,
                normalized_estimation_error_squared=True,
                measurement_residual=True,
                kalman_gain=True,
            ),
        )
        .satellites["sat_000"]
        .fields
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_biased_gyro_with_correlated_noise_matches_kalman_update(
    backend: str, kind: str, alpha: float
) -> None:
    """Body-aligned biased gyro, correlated noise: every recorded quantity."""
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, GYRO_COVARIANCE, GYRO_BIAS)
    prior = np.zeros((6, 6))
    prior[:3, :3] = PRIOR_ATTITUDE_VARIANCE * np.eye(3)
    prior[3:, 3:] = PRIOR_RATE_COVARIANCE
    fields = _first_update(backend, kind, gyro, PRIOR_RATE, prior, alpha)

    z = fields["gyroscope_reading"][0]
    # Kalman update with H = [0 I] and the known bias removed from the reading.
    innovation = z - GYRO_BIAS - PRIOR_RATE
    s = PRIOR_RATE_COVARIANCE + GYRO_COVARIANCE
    gain_rate = PRIOR_RATE_COVARIANCE @ np.linalg.inv(s)
    rate = PRIOR_RATE + gain_rate @ innovation
    rate_covariance = PRIOR_RATE_COVARIANCE - gain_rate @ s @ gain_rate.T
    gain = np.vstack((np.zeros((3, 3)), gain_rate))
    covariance = prior.copy()
    covariance[3:, 3:] = rate_covariance
    rate_error = TRUE_RATE - rate
    # The attitude is uncorrelated with the rate, so it is not moved.

    np.testing.assert_allclose(fields["estimated_attitude"][0], IDENTITY, atol=1e-15)
    np.testing.assert_allclose(fields["estimated_rate"][0], rate, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        fields["estimated_covariance"][0].reshape(6, 6), covariance, rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(fields["measurement_innovation"][0], innovation, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        fields["measurement_innovation_covariance"][0].reshape(3, 3), s, rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        fields["normalized_innovation_squared"][0, 0],
        _squared_distance(innovation, s),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        fields["measurement_residual"][0], z - GYRO_BIAS - rate, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(fields["kalman_gain"][0].reshape(6, 3), gain, rtol=0, atol=1e-11)
    np.testing.assert_allclose(
        fields["normalized_estimation_error_squared"][0, 0],
        _squared_distance(rate_error, rate_covariance),
        rtol=1e-9,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_magnetometer_innovation_covariance_uses_scaled_weights(
    backend: str, kind: str, alpha: float
) -> None:
    """Innovation covariance of one magnetometer update from the scaled UT.

    The field is non-linear in the attitude, so the central deviation from
    the sigma-point mean is not zero and its weight ``W0c`` counts; with
    ``alpha = 0.5`` it is negative (-0.25). The sigma points come in +- pairs,
    so the expected value does not depend on the sign convention of the
    attitude offsets. The weights are those of the standard scaled unscented
    transform with n = 6, beta = 2, kappa = 0.
    """
    variance = 0.04  # rad^2 per attitude axis
    noise = 4e-12 * np.eye(3)  # T^2
    estimator = FILTERS[kind](
        IDENTITY, np.zeros(3), np.diag([variance] * 3 + [1e-4] * 3), 0.0, alpha=alpha
    )
    sensor = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, noise, np.zeros(3))
    satellite = Satellite(
        SatelliteGeometry(4.0, np.eye(3)),
        ADCSSubsystem(sensors=[sensor], estimator=estimator),
    )
    fields = (
        simulate(
            satellite,
            Environment(magnetic_field=IGRF14()),
            DynamicsConfig(),
            _state(np.zeros(3)),
            CoupledSolver(CoupledRK4Propagator(0.25), tf=0.0, progress=False),
            onboard_inputs=OnboardInputs(orbit="ideal"),
            backend=backend,
            seed=7,
            resultsformat=ResultsFormat(
                magnetometer_clean=True, measurement_innovation_covariance=True
            ),
        )
        .satellites["sat_000"]
        .fields
    )

    n, beta = 6, 2.0
    lam = alpha**2 * n - n
    w_i = 0.5 / (n + lam)
    w_m0 = lam / (n + lam)
    w_c0 = w_m0 + 1.0 - alpha**2 + beta
    angle = np.sqrt((n + lam) * variance)
    clean = fields["magnetometer_clean"][0]
    # Six rate sigma points see the central field.
    # Rodrigues' formula for equal and opposite rotations about each Cartesian axis.
    axes = np.eye(3)
    parallel = axes * clean
    even = parallel + np.cos(angle) * (clean - parallel)
    odd = np.sin(angle) * np.cross(axes, clean)
    attitude_points = np.vstack((even + odd, even - odd))
    points = np.vstack((clean, attitude_points, np.tile(clean, (6, 1))))
    weights_m = np.concatenate(([w_m0], np.full(12, w_i)))
    weights_c = np.concatenate(([w_c0], np.full(12, w_i)))
    mean = weights_m @ points
    dz = points - mean
    expected = noise + (dz.T * weights_c) @ dz
    assert np.linalg.norm(dz[0]) > 1e-3 * np.linalg.norm(clean)
    recorded = fields["measurement_innovation_covariance"][0].reshape(3, 3)
    np.testing.assert_allclose(recorded, expected, rtol=0, atol=1e-9 * np.abs(expected).max())
