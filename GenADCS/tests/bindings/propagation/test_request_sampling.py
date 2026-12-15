"""REQUEST on an existing trajectory through Rust's post-hoc sampler."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS import DynamicsConfig, Environment, Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSSubsystem,
    AttitudeREQUEST,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    FineEarthSensor,
    Gyroscope,
)


def _sample(weights: list[float]) -> dict[str, np.ndarray]:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    zero = np.zeros(3)
    sensors: list[Any] = [
        Gyroscope(zero, identity, identity, 10.0, 1e-24 * np.eye(3), zero),
        FineEarthSensor(zero, identity, identity, 1e-24 * np.eye(2), np.zeros(2), np.ones(2)),
    ]
    satellite = Satellite(
        SatelliteGeometry(10.0, np.eye(3)), adcs=ADCSSubsystem(sensors=sensors, N=1)
    )
    environment = Environment()
    base = "GenADCS.backends.rust.propagation.coupled_propagators"
    sample_sensors = import_module(f"{base}._coupled").sample_sensors
    prepare = import_module(f"{base}._coupled_dynamics")._prepare
    runtime = prepare(satellite, environment, DynamicsConfig(forces=[], torques=[]))
    # Two different nadir directions, one per tick. The middle row is off-grid.
    times = np.array([0.0, 0.5, 1.0])
    angle = 0.5 - 0.2 * times
    states = np.zeros((times.size, 13))
    states[:, 0], states[:, 3] = np.cos(angle / 2), np.sin(angle / 2)
    states[:, 6] = 0.2
    states[:, 7:10] = -7e6 * np.array([[0.8, 0, 0.6], [0, 0.8, 0.6], [0, 0, 1]])
    return sample_sensors(
        times,
        states,
        2461000.5,
        1.0,
        runtime,
        sensors,
        environment,
        estimator=AttitudeREQUEST(rho=0.5, weights=np.array(weights)),
    )


def test_request_accumulates_directions_across_sample_ticks() -> None:
    rows = _sample([1.0, 2.0])
    q = rows["estimated_attitude"]
    assert np.isnan(q[1]).all()
    np.testing.assert_allclose(rows["estimated_rate"][[0, 2]], [[0, 0, 0.2]] * 2, atol=1e-10)
    # One direction is unresolved. The gyro turns the earlier direction by
    # -0.2 rad, giving a resolved final attitude of +0.3 rad about z.
    expected = np.array([np.cos(0.15), 0.0, 0.0, np.sin(0.15)])
    np.testing.assert_allclose(np.sign(q[2, 0]) * q[2], expected, atol=1e-10)
    covariance = rows["estimated_covariance"].reshape(-1, 6, 6)[:, :3, :3]
    assert np.isnan(covariance[0]).all()

    # REQUEST covariance F^-1 U F^-1 with sensor weight 2, the 1e-6 rad
    # noise floor and fading by rho in F and rho^2 in U.
    previous = np.array([0.8 * np.cos(0.3), 0.8 * np.sin(0.3), 0.6])
    first = np.eye(3) - np.outer(previous, previous)
    last = np.diag([1.0, 1.0, 0.0])
    inverse = np.linalg.inv(0.5 * first + last)
    expected_cov = (1e-12 / 2) * inverse @ (0.25 * first + last) @ inverse
    np.testing.assert_allclose(covariance[2], expected_cov, rtol=1e-8, atol=1e-21)
    np.testing.assert_array_equal(rows["estimated_attitude_covariance"][2], covariance[2].ravel())


def test_request_rejects_wrong_number_of_sensor_weights() -> None:
    with pytest.raises(ValueError, match="AttitudeREQUEST.*one weight per ADCS sensor"):
        _sample([1.0, 2.0, 3.0])
