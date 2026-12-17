"""Rotational dynamics in body axes: rad/s, N·m, kg·m² and N·m·s.
See docs/source/CONVENTIONS.md.
"""

import warnings

import numpy as np
from numba import njit
from numba.extending import overload


@njit(cache=True, nogil=True)
def bus_inertia_excluding_rotors(
    inertia: np.ndarray, wheel_axes: np.ndarray, wheel_inertias: np.ndarray
) -> np.ndarray:
    """Bus inertia without the wheel rotors' spin-axis inertia.

    Subtract ``I_rotor * axis axis^T`` of every reaction wheel from the
    total ``inertia``; the result is the rigid body the wheels push on.
    """
    bus_inertia = inertia.copy()
    for w in range(wheel_axes.shape[0]):
        bus_inertia -= wheel_inertias[w] * np.outer(wheel_axes[w], wheel_axes[w])
    return bus_inertia


@njit(cache=True, nogil=True)
def rigid_body_angular_acceleration(
    angular_velocity_b: np.ndarray, torque_b: np.ndarray, inertia_b: np.ndarray
) -> np.ndarray:
    r"""Compute rigid-body angular acceleration from Euler's rotational equations.

    :param angular_velocity_b: Body angular velocity ``[wx, wy, wz]`` in rad/s.
    :type angular_velocity_b: np.ndarray
    :param torque_b: Net external torque in the body frame in N*m.
    :type torque_b: np.ndarray
    :param inertia_b: 3x3 inertia tensor in the body frame in kg*m^2.
    :type inertia_b: np.ndarray

    :return: Body angular acceleration ``[dwx, dwy, dwz]`` in rad/s^2.
    :rtype: np.ndarray
    """
    angular_momentum = inertia_b @ angular_velocity_b
    return np.linalg.solve(
        inertia_b, torque_b - np.cross(angular_velocity_b, angular_momentum)
    )


@njit(cache=True, nogil=True)
def wheel_coupled_angular_acceleration(
    angular_velocity_b: np.ndarray,
    wheel_momentum: np.ndarray,
    wheel_axes_b: np.ndarray,
    torque_b: np.ndarray,
    bus_inertia_b: np.ndarray,
) -> np.ndarray:
    r"""Compute spacecraft bus angular acceleration coupled with reaction wheels.

    :param angular_velocity_b: Body angular velocity ``[wx, wy, wz]`` in rad/s.
    :type angular_velocity_b: np.ndarray
    :param wheel_momentum: Absolute axial momenta (relative momentum plus rotor inertia times projected body rate) in N*m*s.
    :type wheel_momentum: np.ndarray
    :param wheel_axes_b: ``(N, 3)`` matrix of wheel spin axes in the body frame.
    :type wheel_axes_b: np.ndarray
    :param torque_b: External torque plus wheel reaction torque on the body in N*m.
    :type torque_b: np.ndarray
    :param bus_inertia_b: Effective bus inertia after subtracting the axial rotor inertias in kg*m^2.
    :type bus_inertia_b: np.ndarray

    :return: Body angular acceleration ``[dwx, dwy, dwz]`` in rad/s^2.
    :rtype: np.ndarray
    """
    total_momentum = (
        bus_inertia_b @ angular_velocity_b + wheel_axes_b.T @ wheel_momentum
    )
    return np.linalg.solve(
        bus_inertia_b, torque_b - np.cross(angular_velocity_b, total_momentum)
    )


@njit(cache=True, nogil=True)
def relative_wheel_momentum_derivative(
    motor_torque: np.ndarray,
    angular_acceleration_b: np.ndarray,
    wheel_axes_b: np.ndarray,
    wheel_inertias: np.ndarray,
) -> np.ndarray:
    r"""Compute wheel momentum rates relative to the body in N*m.

    :param motor_torque: Torque on each rotor in N*m, opposite to the
        commanded torque on the body.
    :param angular_acceleration_b: Body angular acceleration in rad/s^2.
    :param wheel_axes_b: Unit spin axes as rows of an (N, 3) matrix.
    :param wheel_inertias: Positive spin inertias in kg*m^2, one per rotor.
    :return: Relative spin momentum rates, one per wheel.
    """
    if (
        motor_torque.ndim != 1
        or wheel_inertias.ndim != 1
        or angular_acceleration_b.ndim != 1
        or wheel_axes_b.ndim != 2
        or wheel_inertias.size != motor_torque.size
        or angular_acceleration_b.size != 3
        or wheel_axes_b.shape != (motor_torque.size, 3)
    ):
        raise ValueError("expected one torque, axis and inertia per wheel")
    if (
        not np.all(np.isfinite(motor_torque))
        or not np.all(np.isfinite(angular_acceleration_b))
        or not np.all(np.isfinite(wheel_axes_b))
        or not np.all(np.isfinite(wheel_inertias))
        or np.any(wheel_inertias <= 0)
    ):
        raise ValueError("wheel inputs must be finite and wheel inertias positive")
    # Numba requires matching floating dtypes for the matrix product.
    axes = np.asarray(wheel_axes_b, dtype=np.float64)
    alpha = np.asarray(angular_acceleration_b, dtype=np.float64)
    return motor_torque - wheel_inertias * (axes @ alpha)


@njit(cache=True, nogil=True)
def _unit_inertia_rate(wheel_torque, angular_acceleration_b, wheel_axes_b):
    return wheel_torque - wheel_axes_b @ angular_acceleration_b


def wheel_momentum_derivative(
    wheel_torque: np.ndarray,
    angular_acceleration_b: np.ndarray,
    wheel_axes_b: np.ndarray,
) -> np.ndarray:
    """Deprecated unit-inertia form. Use relative_wheel_momentum_derivative."""
    warnings.warn(
        "wheel_momentum_derivative assumes unit rotor inertia. "
        "Use relative_wheel_momentum_derivative with wheel_inertias.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _unit_inertia_rate(wheel_torque, angular_acceleration_b, wheel_axes_b)


@overload(wheel_momentum_derivative)
def _overload_unit_inertia_rate(wheel_torque, angular_acceleration_b, wheel_axes_b):
    # Existing compiled callers must stay in nopython mode.
    def implementation(wheel_torque, angular_acceleration_b, wheel_axes_b):
        return _unit_inertia_rate(wheel_torque, angular_acceleration_b, wheel_axes_b)

    return implementation
