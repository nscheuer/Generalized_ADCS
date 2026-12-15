"""A motor exchanges angular momentum between the wheel and the bus."""

from types import ModuleType

import numpy as np
import pytest


@pytest.mark.parametrize("passive", [False, True])
def test_motor_exchange_and_momentum_balance(
    math_api: ModuleType, passive: bool
) -> None:
    axes = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]])
    rotor = np.array([0.002, 0.005])
    total = np.array([[0.11, 0.01, 0.0], [0.01, 0.09, 0.0], [0.0, 0.0, 0.06]])
    bus = total - axes.T @ np.diag(rotor) @ axes
    omega = np.array([0.4, -0.7, 0.2])
    relative = np.array([0.003, -0.002])
    absolute = relative + rotor * (axes @ omega)
    motor = np.zeros(2) if passive else np.array([0.001, -0.0005])
    alpha = math_api.wheel_coupled_angular_acceleration(
        omega, absolute, axes, -axes.T @ motor, bus
    )
    rate = math_api.relative_wheel_momentum_derivative(motor, alpha, axes, rotor)
    # In the body frame the time derivative of the total angular momentum
    # of an isolated spacecraft is minus omega cross H, even with motors on.
    momentum = total @ omega + axes.T @ relative
    residual = total @ alpha + axes.T @ rate + np.cross(omega, momentum)
    np.testing.assert_allclose(residual, 0.0, rtol=0.0, atol=1e-16)


def test_rotor_sign_and_empty_array(math_api: ModuleType) -> None:
    derivative = math_api.relative_wheel_momentum_derivative
    alpha = np.array([0.0, 0.0, -0.5])
    # A +2 mN*m motor speeds up the rotor, and the bus turns the other way.
    rate = derivative(
        np.array([0.002]), alpha, np.array([[0.0, 0.0, 1.0]]), np.array([0.003])
    )
    np.testing.assert_allclose(rate, [0.0035], rtol=0.0, atol=1e-18)
    assert derivative(np.empty(0), alpha, np.empty((0, 3)), np.empty(0)).shape == (0,)


@pytest.mark.parametrize("rotor", [[0.0], [-0.1], [np.inf], [np.nan], [], [1.0, 2.0]])
def test_invalid_spin_inertias(math_api: ModuleType, rotor: list[float]) -> None:
    with pytest.raises(ValueError):
        math_api.relative_wheel_momentum_derivative(
            np.zeros(1), np.zeros(3), np.array([[1.0, 0.0, 0.0]]), np.array(rotor)
        )


def test_legacy_unit_inertia_warning(math_api: ModuleType) -> None:
    with pytest.warns(DeprecationWarning, match="relative_wheel_momentum_derivative"):
        legacy = math_api.wheel_momentum_derivative(
            np.array([0.01]), np.array([0.0, 0.0, 0.2]), np.array([[0.0, 0.0, 1.0]])
        )
    np.testing.assert_allclose(legacy, [-0.19])


@pytest.mark.parametrize("axis_dtype", [np.int64, np.float32])
def test_body_aligned_wheel_with_mixed_dtypes(math_api: ModuleType, axis_dtype: type) -> None:
    # A unit acceleration along the spin axis takes 0.1 N*m of the motor torque.
    rate = math_api.relative_wheel_momentum_derivative(
        np.array([0.5]), np.array([0.0, 0.0, 1.0]),
        np.array([[0, 0, 1]], dtype=axis_dtype), np.array([0.1]),
    )
    np.testing.assert_allclose(rate, [0.4], rtol=0, atol=1e-15)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_wheel_input_ranks(math_api: ModuleType, index: int) -> None:
    args = [np.zeros(1), np.zeros(3), np.array([[0.0, 0.0, 1.0]]), np.ones(1)]
    args[index] = args[index].ravel() if index == 2 else args[index][:, None]
    with pytest.raises(ValueError):
        math_api.relative_wheel_momentum_derivative(*args)


def test_empty_wheel_axes_keep_three_columns(math_api: ModuleType) -> None:
    with pytest.raises(ValueError):
        math_api.relative_wheel_momentum_derivative(
            np.empty(0), np.zeros(3), np.empty((0, 2)), np.empty(0)
        )
