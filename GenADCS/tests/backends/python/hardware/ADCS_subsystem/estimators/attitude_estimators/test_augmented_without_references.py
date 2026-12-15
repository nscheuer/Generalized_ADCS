"""Augmented filters can fuse a gyro when no direction references are available."""

from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.environment import IGRF14, Environment
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
    step_augmented_srukf,
    step_augmented_ukf,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)


@pytest.mark.parametrize(
    ("estimator", "step"),
    ((AugmentedAttitudeUKF, step_augmented_ukf), (AugmentedAttitudeSRUKF, step_augmented_srukf)),
)
def test_gyro_bias_update_without_direction_references(estimator: Any, step: Any) -> None:
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    zero = np.zeros(3)
    variance = 0.01
    gyro = Gyroscope(zero, identity, identity, 10.0, variance * np.eye(3), zero, estimate_bias=True)
    mag = Magnetometer(zero, identity, identity, 1.0, 1e-14 * np.eye(3), zero)
    sensors: list[object] = [gyro, mag]
    config = prepare_sensors(sensors, Environment(magnetic_field=IGRF14()))
    est = estimator(identity, zero, variance * np.eye(9), 1e-5)
    aug, psd, meta, bias_map, inertia = est.build_augmented_config(sensors=sensors)
    q, w, p, accel = est.prepare()
    reading = np.array([0.03, -0.06, 0.09, 2e-5, -1e-5, 3e-5])
    q, w, bias, p = step(
        q, w, aug, p, accel, psd, meta, bias_map, inertia, zero, zero, 0.0, reading, config
    )

    # z = rate + bias + noise with equal independent variances gives gain 1/3
    # for both states. The magnetometer lacks a reference and cannot update attitude.
    expected = np.eye(9)
    expected[3:, 3:] -= np.tile(np.eye(3), (2, 2)) / 3
    np.testing.assert_allclose(q, identity, atol=1e-13)
    np.testing.assert_allclose(w, reading[:3] / 3, atol=1e-13)
    np.testing.assert_allclose(bias, reading[:3] / 3, atol=1e-13)
    np.testing.assert_allclose(p, variance * expected, atol=1e-13)
