"""One gyroscope update of the UKF-family filters against the linear Kalman filter.

A gyroscope reading is linear in the rate, so the unscented update equals the
Kalman update for any sigma-point spread. The expected values are the textbook
Kalman equations written out here with numpy; no GenADCS code computes them.
The cases use what the other filter tests leave at defaults: a non-diagonal
noise covariance, a sensor bias, a rotated mount and ``alpha = 0.5``, where the
central covariance weight is negative.
"""

from typing import Any

import numpy as np
import pytest

from scipy.spatial.transform import Rotation

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    DynamicsConfig,
    Environment,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.plain_ukf_simulate_scenarios import (
    BACKENDS,
    FILTERS,
    IDENTITY,
    _solver,
    _state,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.test_attitude_batched_ukf import (
    _batched_ukf_kernels,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.test_attitude_sequential_srukf import (
    _srukf_kernels,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.test_attitude_sequential_ukf import (
    _build_sensors,
    _ukf_kernels,
)

TRUE_RATE = np.array([0.01, -0.015, 0.02])  # rad/s
PRIOR_RATE = np.array([0.05, -0.02, 0.03])  # rad/s
PRIOR_RATE_COVARIANCE = np.diag([1e-3, 2e-3, 3e-3])  # (rad/s)^2
PRIOR_ATTITUDE_VARIANCE = 1e-2  # rad^2
GYRO_BIAS = np.array([2e-3, -1e-3, 5e-4])  # rad/s, constant and known
# Lower-triangular factor of a gyro covariance with correlated axes. R = L L^T
# differs from L^T L, so a transposed factor gives a different update.
GYRO_FACTOR = np.array(
    [[1e-3, 0.0, 0.0], [8e-4, 2e-3, 0.0], [-6e-4, 1e-3, 1.5e-3]]
)  # rad/s
GYRO_COVARIANCE = GYRO_FACTOR @ GYRO_FACTOR.T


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
    return simulate(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        _state(TRUE_RATE),
        _solver("rk4", 0.25, 0.0),
        backend=backend,
        seed=23,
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
    ).satellites["sat_000"].fields


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_biased_gyro_with_correlated_noise_matches_kalman_update(
    backend: str, kind: str, alpha: float
) -> None:
    """Body-aligned biased gyro, correlated noise: every recorded quantity."""
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, GYRO_COVARIANCE, GYRO_BIAS
    )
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
    np.testing.assert_allclose(
        fields["measurement_innovation"][0], innovation, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        fields["measurement_innovation_covariance"][0].reshape(3, 3), s, rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        fields["normalized_innovation_squared"][0, 0],
        innovation @ np.linalg.solve(s, innovation),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        fields["measurement_residual"][0], z - GYRO_BIAS - rate, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        fields["kalman_gain"][0].reshape(6, 3), gain, rtol=0, atol=1e-11
    )
    np.testing.assert_allclose(
        fields["normalized_estimation_error_squared"][0, 0],
        rate_error @ np.linalg.solve(rate_covariance, rate_error),
        rtol=1e-9,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
def test_rotated_gyro_mount_recovers_the_body_rate(backend: str, kind: str) -> None:
    """A precise gyro turned 120 deg about (1, 1, 1) gives back the true body rate.

    With an isotropic noise and prior the posterior covariance does not depend
    on the mount, and a precise reading pins the rate to the truth within a
    few noise sigmas, whatever the mount convention. Reading the mount
    backwards (the transpose) turns the rate by a further 120 deg instead.
    """
    sigma = 1e-5  # rad/s
    prior_variance = 1e-3  # (rad/s)^2
    mount = np.array([0.5, 0.5, 0.5, 0.5])  # 120 deg about (1, 1, 1)/sqrt(3)
    gyro = Gyroscope(
        np.zeros(3), mount, IDENTITY, 10.0, sigma**2 * np.eye(3), GYRO_BIAS
    )
    prior = np.diag([PRIOR_ATTITUDE_VARIANCE] * 3 + [prior_variance] * 3)
    fields = _first_update(backend, kind, gyro, PRIOR_RATE, prior, 1.0)

    posterior_variance = 1.0 / (1.0 / prior_variance + 1.0 / sigma**2)
    np.testing.assert_allclose(
        fields["estimated_covariance"][0].reshape(6, 6)[3:, 3:],
        posterior_variance * np.eye(3),
        rtol=1e-6,
        atol=1e-20,
    )
    # The prior pulls by sigma^2/prior_variance * |prior - truth| ~ 5e-9.
    np.testing.assert_allclose(
        fields["estimated_rate"][0], TRUE_RATE, rtol=0, atol=10 * sigma
    )


@pytest.mark.parametrize(
    "kernels", [_ukf_kernels, _srukf_kernels, _batched_ukf_kernels],
    ids=["sequential_ukf", "sequential_srukf", "batched_ukf"],
)
def test_partly_missing_gyro_reading_is_skipped(adcs_api: Any, kernels: Any) -> None:
    """A gyro reading with one NaN axis is not used, like an all-NaN reading.

    The star tracker slot holds the all-zero "no reading" quaternion, so with
    the gyro skipped the step is the prediction alone.
    """
    predict_fn, step_fn, sensor_cls = kernels(adcs_api)
    sensors = _build_sensors(sensor_cls)
    q0 = np.array([0.9984379, 0.04997396, -0.02498698, 0.00999479])
    q0 /= np.linalg.norm(q0)
    w0 = np.array([0.15, -0.08, 0.04])
    p0 = np.eye(6) * 0.05
    psd = np.diag([1e-5, 2e-5, 1.5e-5])
    tracker_none = np.zeros(4)
    q_ref, w_ref, p_ref = predict_fn(q0, w0, p0, psd, 0.1)
    for gyro in ([np.nan, 0.1, -0.2], [0.1, np.nan, np.nan], [np.nan] * 3):
        readings = np.concatenate((gyro, tracker_none))
        q1, w1, p1 = step_fn(q0, w0, p0, psd, 0.1, readings, sensors)
        np.testing.assert_allclose(q1, q_ref, rtol=0, atol=1e-15)
        np.testing.assert_allclose(w1, w_ref, rtol=0, atol=1e-15)
        np.testing.assert_allclose(p1, p_ref, rtol=0, atol=1e-15)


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
    attitude offsets. Weights from Wan and van der Merwe's scaled unscented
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
    fields = simulate(
        satellite,
        Environment(magnetic_field=IGRF14()),
        DynamicsConfig(),
        _state(np.zeros(3)),
        _solver("rk4", 0.25, 0.0),
        backend=backend,
        seed=7,
        resultsformat=ResultsFormat(
            magnetometer_clean=True, measurement_innovation_covariance=True
        ),
    ).satellites["sat_000"].fields

    n, beta = 6, 2.0
    lam = alpha**2 * n - n
    w_i = 0.5 / (n + lam)
    w_m0 = lam / (n + lam)
    w_c0 = w_m0 + 1.0 - alpha**2 + beta
    offsets = np.sqrt((n + lam) * variance) * np.eye(3)
    clean = fields["magnetometer_clean"][0]
    # Six rate sigma points see the central field.
    attitude_points = Rotation.from_rotvec(np.vstack((offsets, -offsets))).apply(clean)
    points = np.vstack((clean, attitude_points, np.tile(clean, (6, 1))))
    weights_m = np.concatenate(([w_m0], np.full(12, w_i)))
    weights_c = np.concatenate(([w_c0], np.full(12, w_i)))
    mean = weights_m @ points
    dz = points - mean
    expected = noise + (dz.T * weights_c) @ dz
    assert np.linalg.norm(dz[0]) > 1e-3 * np.linalg.norm(clean)
    recorded = fields["measurement_innovation_covariance"][0].reshape(3, 3)
    np.testing.assert_allclose(
        recorded, expected, rtol=0, atol=1e-9 * np.abs(expected).max()
    )
