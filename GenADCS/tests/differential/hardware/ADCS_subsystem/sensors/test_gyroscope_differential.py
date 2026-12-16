"""A single linear rate correction using the public gyroscope Jacobian."""

from typing import Any

import numpy as np


def test_mounted_gyro_recovers_body_rate_in_one_update(
    adcs_backends: dict[str, Any],
) -> None:
    # Quarter turns about Z then X take (x, y, z) to (-y, -z, x).
    qz = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2.0)
    qx = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2.0)
    truth = np.array([0.1, -0.2, 0.3])
    bias = np.array([0.01, 0.02, -0.03])
    reading = np.array([0.2, -0.3, 0.1]) + bias
    prior = np.array([-0.2, 0.3, 0.1])
    for name, api in adcs_backends.items():
        gyro = api.sensors.Gyroscope(np.zeros(3), qz, qx, 10.0, np.eye(3), bias)
        innovation = reading - gyro.noiseless_biased_measurement(prior)
        estimate = prior + np.linalg.solve(gyro.jacobian_angular_velocity(), innovation)
        np.testing.assert_allclose(estimate, truth, atol=1e-14, rtol=0.0, err_msg=name)
