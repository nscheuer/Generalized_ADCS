"""Independent checks on estimator precision, measurement order and diagnostics."""

from collections.abc import Callable
from itertools import permutations
from types import ModuleType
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
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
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
    _ukf_kernels,
)


@pytest.mark.parametrize("backend", BACKENDS)
def test_ekf_nees_with_precise_rate_prior(backend: str) -> None:
    """A small positive tangent covariance still gives a finite score."""
    sigma = 1e-9
    rate_error = sigma * np.array([1.0, -2.0, 3.0])
    # The scalar quaternion component is constrained. Its null direction
    # disappears upon projection into the six physical error coordinates.
    prior = np.diag([0.0, 0.25, 0.25, 0.25, 1.0, 1.0, 1.0]) * sigma**2
    estimator = AttitudeEKF(IDENTITY, np.zeros(3), prior, 0.0)
    satellite = Satellite(
        SatelliteGeometry(4.0, np.eye(3)), ADCSSubsystem(estimator=estimator)
    )
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(),
        _state(rate_error),
        _solver("rk4", 0.25, 0.0),
        backend=backend,
        resultsformat=ResultsFormat(normalized_estimation_error_squared=True),
    ).satellites["sat_000"]
    np.testing.assert_allclose(
        result.normalized_estimation_error_squared[0, 0], 14.0, rtol=1e-12, atol=0
    )


@pytest.mark.parametrize("kernel", [_ukf_kernels, _srukf_kernels, _batched_ukf_kernels])
def test_precise_gyros_in_every_order(
    adcs_api: ModuleType, kernel: Callable[[ModuleType], tuple[Any, Any, Any]]
) -> None:
    """Permute the same three observations together with their covariances."""
    _, step, native_sensor = kernel(adcs_api)
    sigmas = np.array([1e-8, 2e-8, 3e-8])
    readings = 1e-8 * np.array([[1.0, 2.0, -2.0], [2.0, -3.0, -1.0], [3.0, 1.0, 2.0]])
    rate_variance = 5e-16
    prior = np.diag([1e-4] * 3 + [rate_variance] * 3)
    # Independent Gaussian observations add precision. With a block
    # diagonal prior the gyro has no information about the attitude.
    precision = sigmas**-2
    variance = 1.0 / (1.0 / rate_variance + precision.sum())
    expected_rate = variance * (precision @ readings)
    expected_covariance = np.diag([1e-4] * 3 + [variance] * 3)
    scale = np.sqrt(np.diag(expected_covariance))

    for order in permutations(range(3)):
        sensors: list[Any] = []
        for offset, i in enumerate(order):
            if native_sensor is None:
                sensor = Gyroscope(
                    np.zeros(3),
                    IDENTITY,
                    IDENTITY,
                    1.0,
                    sigmas[i] ** 2 * np.eye(3),
                    np.zeros(3),
                )
            else:
                sensor = native_sensor()
                sensor.code = 0
                sensor.offset = 3 * offset
                sensor.noise_cholesky = sigmas[i] * np.eye(3)
            sensors.append(sensor)
        config = (
            prepare_sensors(sensors, Environment())
            if native_sensor is None
            else sensors
        )
        _, rate, covariance = step(
            IDENTITY,
            np.zeros(3),
            prior.copy(),
            np.zeros((3, 3)),
            0.0,
            readings[list(order)].ravel(),
            config,
        )
        assert np.linalg.eigvalsh(covariance)[0] > 0.0
        np.testing.assert_allclose(rate, expected_rate, rtol=1e-9, atol=1e-19)
        scaled_error = (np.asarray(covariance) - expected_covariance) / np.outer(
            scale, scale
        )
        np.testing.assert_allclose(scaled_error, 0.0, rtol=0, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", FILTERS)
def test_single_magnetometer_residual(backend: str, kind: str) -> None:
    """Check the recorded residual against the two different update definitions."""
    variance = 0.04
    noise = 4e-12 * np.eye(3)
    estimator = FILTERS[kind](
        IDENTITY, np.zeros(3), np.diag([variance] * 3 + [1e-4] * 3), 0.0
    )
    sensor = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, noise, np.zeros(3))
    satellite = Satellite(
        SatelliteGeometry(4.0, np.eye(3)),
        ADCSSubsystem(sensors=[sensor], estimator=estimator),
    )
    result = simulate(
        satellite,
        Environment(magnetic_field=IGRF14()),
        DynamicsConfig(),
        _state(np.zeros(3)),
        _solver("rk4", 0.25, 0.0),
        backend=backend,
        seed=7,
        resultsformat=ResultsFormat(
            magnetometer_clean=True,
            magnetometer_reading=True,
            measurement_innovation=True,
            measurement_residual=True,
        ),
    ).satellites["sat_000"]

    # With true and prior attitude both identity, the clean measurement is
    # the input field. Rotate it independently by each attitude sigma point.
    # Six rate points give the same field as the central point.
    offsets = np.sqrt(6 * variance) * np.eye(3)
    rotations = np.vstack((np.zeros((7, 3)), offsets, -offsets))
    predictions = Rotation.from_rotvec(rotations).apply(result.magnetometer_clean[0])
    mean = predictions[1:].mean(axis=0)
    dz = predictions - mean
    innovation = result.magnetometer_reading[0] - mean
    # Default six-state weights are 1/12 off-centre, 0 for the central
    # mean and 2 for the central covariance.
    s = noise + dz[1:].T @ dz[1:] / 12 + 2 * np.outer(dz[0], dz[0])
    cross = rotations.T @ dz / 12
    correction = cross @ np.linalg.solve(s, innovation)
    linear = innovation - cross.T @ correction / variance
    exact = result.magnetometer_reading[0] - Rotation.from_rotvec(correction).apply(
        result.magnetometer_clean[0]
    )
    assert np.linalg.norm(linear - exact) > 1e-8
    expected = linear if kind == "batched_ukf" else exact
    np.testing.assert_allclose(
        result.measurement_innovation[0], innovation, rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        result.measurement_residual[0], expected, rtol=0, atol=1e-15
    )
