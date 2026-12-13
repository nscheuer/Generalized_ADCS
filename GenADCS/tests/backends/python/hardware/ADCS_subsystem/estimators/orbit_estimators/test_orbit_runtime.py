"""The compiled orbit tick: GNSS gathering, recording and the GNC orbit."""

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem, OrbitEKF, OrbitGNSS
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    gnss_measurements,
    goal_state,
    orbit_tick,
    prepare_orbit_runtime,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import GNSS, Gyroscope
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
NOISE = np.diag([4.0, 9.0, 16.0, 0.01, 0.04, 0.09])


def _setup(enabled=(True, True)):
    sensors = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, np.zeros(3)),
        GNSS(NOISE, np.zeros(6)),
        GNSS(NOISE * 2.0, np.zeros(6)),
    ]
    sensors[1].enabled, sensors[2].enabled = enabled
    config = prepare_sensors(sensors, Environment())
    row = np.full(int(np.sum(config[-2])), np.nan)
    row[:3] = 0.0
    row[3:9] = np.arange(1.0, 7.0)
    row[9:15] = np.arange(11.0, 17.0)
    if not enabled[0]:
        row[3:9] = np.nan
    if not enabled[1]:
        row[9:15] = np.nan
    return sensors, config, row


def test_gnss_readings_are_gathered_in_sensor_order_with_their_noise() -> None:
    _, config, row = _setup()
    z, noise = gnss_measurements(row, config)
    np.testing.assert_array_equal(z, [np.arange(1.0, 7.0), np.arange(11.0, 17.0)])
    np.testing.assert_allclose(noise[0], NOISE, rtol=1e-14)
    np.testing.assert_allclose(noise[1], 2.0 * NOISE, rtol=1e-14)
    _, config, row = _setup((False, True))
    z, _ = gnss_measurements(row, config)
    assert np.all(np.isnan(z[0]))


def test_orbit_tick_records_and_returns_the_selected_orbit() -> None:
    sensors, config, row = _setup((False, True))
    y = np.concatenate((IDENTITY, np.zeros(3), [7.0e6, 0.0, 0.0, 0.0, 7.5e3, 0.0]))
    estimates = np.full(100, np.nan)
    rt = prepare_orbit_runtime(OrbitGNSS(), True, sensors)
    orbit = orbit_tick(rt, y, 2461000.5, 0.0, row, config, estimates)
    np.testing.assert_array_equal(orbit, np.arange(11.0, 17.0))
    np.testing.assert_array_equal(estimates[-42:-36], np.arange(11.0, 17.0))
    np.testing.assert_allclose(estimates[-36:].reshape(6, 6), 2.0 * NOISE, rtol=1e-14)
    assert np.all(np.isnan(estimates[:-42]))
    goal = goal_state(y, orbit)
    np.testing.assert_array_equal(goal[7:13], orbit)
    np.testing.assert_array_equal(goal[:7], y[:7])
    rt = prepare_orbit_runtime(OrbitGNSS(), False, sensors)
    np.testing.assert_array_equal(orbit_tick(rt, y, 2461000.5, 0.0, row, config, estimates), y[7:13])
    rt = prepare_orbit_runtime(None)
    out = np.full(10, np.nan)
    np.testing.assert_array_equal(orbit_tick(rt, y, 2461000.5, 0.0, row, config, out), y[7:13])
    assert np.all(np.isnan(out))


def test_validation_requires_a_gnss_sensor_and_an_orbit_estimator() -> None:
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, np.zeros(3))
    with pytest.raises(ValueError, match="GNSS"):
        prepare_orbit_runtime(OrbitGNSS(), True, [gyro])
    with pytest.raises(TypeError, match="OrbitEstimator"):
        prepare_orbit_runtime(object(), True, [GNSS(NOISE, np.zeros(6))])
    with pytest.raises(ValueError, match="GNSS"):
        ADCSSubsystem(sensors=[gyro], orbit_estimator=OrbitGNSS())
    with pytest.raises(TypeError, match="bool"):
        ADCSSubsystem(sensors=[GNSS(NOISE, np.zeros(6))], orbit_estimator=OrbitGNSS(), use_estimated_orbit=1)
    adcs = ADCSSubsystem(sensors=[GNSS(NOISE, np.zeros(6))], orbit_estimator=OrbitEKF(
        np.array([7e6, 0.0, 0.0]), np.array([0.0, 7.5e3, 0.0]), np.eye(6), np.zeros((6, 6))))
    assert adcs.use_estimated_orbit is True
