"""Rigid body and wheel dynamics contract across backends."""

from typing import Any

import numpy as np


def test_rigid_body_acceleration_satisfies_eulers_equation(math_api: Any) -> None:
    omega = np.array([0.2, -0.4, 0.7])
    torque = np.array([0.03, -0.01, 0.02])
    inertia = np.array([[4.0, 0.2, -0.1], [0.2, 5.0, 0.3], [-0.1, 0.3, 6.0]])
    angular_momentum = inertia @ omega
    expected = np.linalg.solve(inertia, torque - np.cross(omega, angular_momentum))
    actual = math_api.rigid_body_angular_acceleration(omega, torque, inertia)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)


def test_spherical_inertia_has_no_gyroscopic_coupling(math_api: Any) -> None:
    omega = np.array([0.2, -0.4, 0.7])
    torque = np.array([0.3, -0.6, 0.9])
    np.testing.assert_allclose(
        math_api.rigid_body_angular_acceleration(omega, torque, 3.0 * np.eye(3)),
        torque / 3.0,
        atol=2e-14,
    )


def test_wheel_coupled_acceleration_uses_total_momentum(math_api: Any) -> None:
    omega = np.array([0.3, -0.2, 0.5])
    momentum = np.array([0.04, -0.03])
    axes = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]])
    torque = np.array([0.01, 0.02, -0.04])
    inertia = np.array([[3.0, 0.1, 0.0], [0.1, 4.0, 0.2], [0.0, 0.2, 5.0]])
    total_momentum = inertia @ omega + axes.T @ momentum
    expected = np.linalg.solve(inertia, torque - np.cross(omega, total_momentum))
    np.testing.assert_allclose(
        math_api.wheel_coupled_angular_acceleration(
            omega, momentum, axes, torque, inertia
        ),
        expected,
        rtol=2e-13,
        atol=2e-14,
    )


def test_wheel_momentum_derivative_and_empty_wheel_contract(math_api: Any) -> None:
    wheel_torque = np.array([0.2, -0.1, 0.05])
    acceleration = np.array([0.3, -0.4, 0.2])
    axes = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1 / np.sqrt(2), 0.0, 1 / np.sqrt(2)]]
    )
    np.testing.assert_allclose(
        math_api.wheel_momentum_derivative(wheel_torque, acceleration, axes),
        wheel_torque - axes @ acceleration,
        atol=2e-14,
    )
    empty = math_api.wheel_momentum_derivative(
        np.empty(0), acceleration, np.empty((0, 3))
    )
    assert np.asarray(empty).shape == (0,)


def test_wheel_acceleration_conserves_total_angular_momentum(math_api: Any) -> None:
    # The helper uses one inertia for both the solve and H. Supply bus
    # inertia and absolute rotor momenta, including the body's spin.
    axes = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]])
    rotor = np.array([0.003, 0.007])
    inertia = np.array([[0.1, 0.01, 0.0], [0.01, 0.09, 0.002], [0.0, 0.002, 0.12]])
    bus = inertia - axes.T @ np.diag(rotor) @ axes
    omega = np.array([0.3, -0.2, 0.5])
    relative = np.array([0.004, -0.003])
    absolute = relative + rotor * (axes @ omega)
    command = np.array([0.001, -0.0005])
    alpha = np.asarray(
        math_api.wheel_coupled_angular_acceleration(
            omega, absolute, axes, axes.T @ command, bus
        )
    )
    # In the simulated state the wheel momentum is relative to the body.
    # With no external torques dH/dt + omega x H must vanish in body axes.
    relative_dot = -command - rotor * (axes @ alpha)
    momentum = inertia @ omega + axes.T @ relative
    residual = inertia @ alpha + axes.T @ relative_dot + np.cross(omega, momentum)
    np.testing.assert_allclose(residual, 0.0, atol=1e-16, rtol=0.0)
