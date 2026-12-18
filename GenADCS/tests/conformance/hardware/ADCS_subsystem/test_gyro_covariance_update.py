"""Precise gyros must leave the six-state filters with a usable covariance."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import DE421
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import AutonomousStarTracker, Gyroscope
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

# Use independent SciPy rotation and matrix exponential references.
Rotation = import_module("scipy.spatial.transform").Rotation
expm = import_module("scipy.linalg").expm


def _kernel(adcs_api: Any, kind: str) -> tuple[Any, Any]:
    backend = adcs_api.__name__.split(".")[2]
    package = f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.estimator.attitude_estimator"
    if backend == "python":
        module = import_module(f"{package}.attitude_{kind}")
        return module.step, None
    module = import_module(package + ("._attitude_estimator" if backend == "cpp" else ""))
    return getattr(module, kind.removeprefix("sequential_") + "_step"), (
        module.Sensor if backend == "cpp" else None
    )


def _scalar_first(rotation: Any) -> NDArray[np.float64]:
    return np.roll(rotation.as_quat(), 1)


def _left_reset(delta: NDArray[np.float64]) -> NDArray[np.float64]:
    # The top right block of exp([[D, I], [0, 0]]) is the integral of
    # exp(t D) from 0 to 1, the left Jacobian of the rotation increment.
    x, y, z = delta
    generator = np.zeros((6, 6))
    generator[:3, :3] = [[0, -z, y], [z, 0, -x], [-y, x, 0]]
    generator[:3, 3:] = np.eye(3)
    reset = np.eye(6)
    reset[:3, :3] = expm(generator)[:3, 3:]
    return reset


@pytest.mark.parametrize(
    "kind,count",
    [
        pytest.param("sequential_ukf", 1, id="sequential"),
        pytest.param("sequential_srukf", 1, id="square-root"),
        pytest.param("batched_ukf", 1, id="batched"),
        pytest.param("batched_ukf", 2, id="two-gyro-batch"),
    ],
)
def test_precise_gyro_posterior(adcs_api: Any, kind: str, count: int) -> None:
    """A rate reading also corrects attitude through a known cross covariance."""
    update, sensor_cls = _kernel(adcs_api, kind)
    attitude = Rotation.from_rotvec([0.31, -0.19, 0.11])
    rate = np.array([0.10, -0.15, 0.03])

    # Construct the prior as angle error = A @ rate error + independent error.
    # Gyros update the rate distribution. The conditional angle law stays fixed.
    a = np.array([[0.4, -0.2, 0.5], [0.1, 0.8, -0.3], [-0.7, 0.2, 0.1]])
    independent = np.diag([0.07, 0.05, 0.06]) ** 2
    rate_prior = np.diag([0.02, 0.035, 0.05]) ** 2
    lift = np.vstack((a, np.eye(3)))
    prior = lift @ rate_prior @ lift.T
    prior[:3, :3] += independent

    mounts = ([0.18, -0.47, 0.92], [-0.49, 0.23, 0.6])
    biases = ([1e-3, -2e-3, 1e-4], [-3e-4, 1e-4, 6e-4])
    errors = ([0.4, -0.5, 1.2], [-0.8, 0.7, 0.3])
    shift = np.array([0.012, -0.019, 0.008])
    precision = np.diag(1.0 / rate_prior.diagonal())
    rhs = np.zeros(3)
    # Stress the single-gyro update near machine precision. The pair uses
    # larger noise so that all six innovation pivots clear the singular gate.
    sigma = 1e-9 if count == 1 else 1e-6
    gyros: list[Any] = []
    readings: list[NDArray[np.float64]] = []
    for i in range(count):
        mount = Rotation.from_rotvec(mounts[i])
        bias = np.array(biases[i])
        # Different, correlated sensor axes and independent instruments.
        root = (i + 1) * sigma * np.array([[1, 0, 0], [0.2, 2, 0], [-0.3, 0.4, 1.5]])
        noise = root @ root.T
        residual = np.asarray(mount.apply(shift), dtype=np.float64) + root @ errors[i]
        readings.append(mount.apply(rate) + bias + residual)
        if sensor_cls is None:
            gyro = Gyroscope(
                np.zeros(3), _scalar_first(mount), np.array([1.0, 0, 0, 0]), 1.0, noise, bias
            )
        else:
            gyro = sensor_cls()
            gyro.code = 0
            gyro.offset = 3 * i
            gyro.orientation = _scalar_first(mount)
            gyro.bias = bias
            gyro.noise_cholesky = root
        gyros.append(gyro)

        # Information form in three rate coordinates avoids subtracting nearly
        # equal covariances or solving a poorly conditioned six-row batch.
        matrix = np.asarray(mount.as_matrix(), dtype=np.float64)
        precision += matrix.T @ np.linalg.solve(noise, matrix)
        rhs += matrix.T @ np.linalg.solve(noise, residual)

    delta_rate = np.linalg.solve(precision, rhs)
    delta_angle = a @ delta_rate
    expected_attitude = Rotation.from_rotvec(delta_angle) * attitude
    raw = lift @ np.linalg.solve(precision, lift.T)
    raw[:3, :3] += independent
    reset = _left_reset(delta_angle)
    expected_covariance = reset @ raw @ reset.T

    config = prepare_sensors(gyros, Environment()) if sensor_cls is None else gyros
    q, w, covariance = update(
        _scalar_first(attitude),
        rate,
        prior,
        np.zeros((3, 3)),
        0.0,
        np.concatenate(readings),
        config,
    )
    error = Rotation.from_quat(np.roll(q, -1)) * expected_attitude.inv()
    assert abs(float(np.linalg.norm(np.asarray(q, dtype=np.float64))) - 1.0) < 1e-12
    assert float(error.magnitude()) < 1e-11
    np.testing.assert_allclose(w, rate + delta_rate, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(covariance, expected_covariance, atol=1e-14, rtol=0.0)
    # The rate block is far smaller than the attitude block. Check it in
    # sensor-variance units so a zero or inflated posterior cannot pass.
    np.testing.assert_allclose(
        covariance[3:, 3:] / sigma**2,
        expected_covariance[3:, 3:] / sigma**2,
        atol=1e-7,
        rtol=0.0,
    )
    scale = np.sqrt(np.diag(expected_covariance))
    assert np.linalg.eigvalsh(covariance / np.outer(scale, scale)).min() > 0.0


@pytest.mark.parametrize("singular", [False, True])
def test_tracker_does_not_erase_independent_gyro_variance(adcs_api: Any, singular: bool) -> None:
    """The first block is a rotated tracker. Dropping it compacts the gain."""
    update, sensor_cls = _kernel(adcs_api, "batched_ukf")
    q = np.array([1.0, 0.0, 0.0, 0.0])
    rate = np.array([0.1, -0.15, 0.03])
    angle_var = 0.0 if singular else 0.05**2
    rate_var = 0.02**2
    prior = np.diag([angle_var] * 3 + [rate_var] * 3)
    tracker_mount = _scalar_first(Rotation.from_rotvec([0.2, -0.1, 0.45]))
    noise = np.eye(3)
    if singular:
        # A zero attitude prior leaves only a nearly singular tracker noise
        # block. Its leading two rows must be dropped with the third.
        noise[0, 1] = noise[1, 0] = 1.0 - 1e-14
    noise *= 1e-6
    gyro_var = 1e-20
    if sensor_cls is None:
        tracker = AutonomousStarTracker(np.zeros(3), tracker_mount, q, 1.0, noise, np.zeros(3))
        gyro = Gyroscope(np.zeros(3), q, q, 1.0, gyro_var * np.eye(3), np.zeros(3))
        config = prepare_sensors([tracker, gyro], Environment(ephemeris=DE421()))
        tracker_start, gyro_start = config[9]
    else:
        tracker = sensor_cls()
        tracker.code = 2
        tracker.orientation = tracker_mount
        tracker.offset = tracker_start = 0
        tracker.noise_cholesky = np.linalg.cholesky(noise)
        gyro = sensor_cls()
        gyro.code = 0
        gyro.orientation = q
        gyro.offset = gyro_start = 4
        gyro.noise_cholesky = np.sqrt(gyro_var) * np.eye(3)
        config = [tracker, gyro]
    readings = np.empty(7)
    readings[tracker_start : tracker_start + 4] = tracker_mount
    readings[gyro_start : gyro_start + 3] = rate
    _, _, post = update(q, rate, prior, np.zeros((3, 3)), 0.0, readings, config)
    exact = rate_var * gyro_var / (rate_var + gyro_var)
    np.testing.assert_allclose(post[3:, 3:] / exact, np.eye(3), atol=1e-10, rtol=0.0)
    expected_angle = angle_var * 1e-6 / (angle_var + 1e-6)
    np.testing.assert_allclose(post[:3, :3], expected_angle * np.eye(3), atol=1e-14, rtol=0.0)


@pytest.mark.parametrize("method", ["sequential_ukf", "batched_ukf", "sequential_srukf"])
def test_gyro_affine_mean_with_small_spread(adcs_api: Any, method: str) -> None:
    """A rotated gyro with fixed bias has an exact linear update at t=0."""
    update, sensor_cls = _kernel(adcs_api, method)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    orientation = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2.0)
    bias = np.array([1e-3, -2e-3, 1e-4])
    noise = 1e-8
    if sensor_cls is None:
        gyro = Gyroscope(np.zeros(3), orientation, identity, 1.0, noise * np.eye(3), bias)
        sensors = prepare_sensors([gyro], Environment())
    else:
        sensor = sensor_cls()
        sensor.code = 0
        sensor.offset = 0
        sensor.orientation = orientation
        sensor.bias = bias
        sensor.noise_cholesky = np.sqrt(noise) * np.eye(3)
        sensors = [sensor]

    rate = np.array([0.1, -0.2, 0.03])
    variance = 1e-4
    prior = np.diag([0.01] * 3 + [variance] * 3)
    # A +90 degree mount maps (x, y, z) to (-y, x, z). With isotropic
    # noise and rate prior the gain is a scalar times the inverse rotation.
    residual = np.array([4.7e-5, -7e-5, 2e-5])
    reading = np.array([-rate[1], rate[0], rate[2]]) + bias + residual
    gain = variance / (variance + noise)
    expected = rate + gain * np.array([residual[1], -residual[0], residual[2]])
    _, posterior, covariance = update(
        identity, rate, prior, np.zeros((3, 3)), 0.0, reading, sensors, alpha=1e-5
    )
    np.testing.assert_allclose(posterior, expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(covariance[3:, 3:], gain * noise * np.eye(3), rtol=0.0, atol=2e-13)
