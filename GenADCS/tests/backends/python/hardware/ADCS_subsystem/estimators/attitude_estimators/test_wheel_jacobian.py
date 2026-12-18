"""Analytic error dynamics for an asymmetric bus and one body-fixed wheel."""

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.process_model import (
    ENVIRONMENT_SIZE,
    error_jacobians,
    process_model,
)


def test_wheel_only_attitude_derivative_is_zero_but_gyro_and_command_terms_remain() -> None:
    empty, empty3 = np.empty(0), np.empty((0, 3))
    inertia = np.diag([2.0, 3.0, 4.0])
    axis = np.array([[1.0, 0.0, 0.0]])
    model = process_model(
        1, 0, inertia, axis, np.array([0.5]), empty3, np.array([0.01]), empty3, empty3,
        empty, empty, empty3, np.zeros(3), 3.986004415e14,
    )
    env = np.zeros(ENVIRONMENT_SIZE)
    inputs = (np.array([0.04]), np.array([0.2]), env, env.copy())
    w = np.array([0.1, -0.2, 0.4])
    f, b = error_jacobians(np.array([1.0, 0.0, 0.0, 0.0]), w, model, inputs)

    # For each basis rate e, d(-w x H) = H x e - w x (J e).
    momentum = inertia @ w + 0.2 * axis[0]
    bus = np.diag([1.5, 3.0, 4.0])
    expected = np.column_stack([
        np.linalg.solve(bus, np.cross(momentum, e) - np.cross(w, inertia @ e)) for e in np.eye(3)
    ])
    np.testing.assert_array_equal(f[3:, :3], np.zeros((3, 3)))
    np.testing.assert_allclose(f[3:, 3:], expected, atol=1e-15)
    np.testing.assert_allclose(b[:, 0], [0, 0, 0, 2 / 3, 0, 0])
