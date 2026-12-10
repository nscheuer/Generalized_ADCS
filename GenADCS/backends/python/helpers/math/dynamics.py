import numpy as np
from numba import njit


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
    :param wheel_momentum: Reaction wheel angular momenta in N*m*s.
    :type wheel_momentum: np.ndarray
    :param wheel_axes_b: ``(N, 3)`` matrix of wheel spin axes in the body frame.
    :type wheel_axes_b: np.ndarray
    :param torque_b: Net external torque in the body frame in N*m.
    :type torque_b: np.ndarray
    :param bus_inertia_b: 3x3 spacecraft bus inertia tensor in kg*m^2.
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
def wheel_momentum_derivative(
    wheel_torque: np.ndarray,
    angular_acceleration_b: np.ndarray,
    wheel_axes_b: np.ndarray,
) -> np.ndarray:
    r"""Compute the time derivative of reaction wheel angular momenta.

    :param wheel_torque: Applied motor torques on each wheel in N*m.
    :type wheel_torque: np.ndarray
    :param angular_acceleration_b: Body angular acceleration in rad/s^2.
    :type angular_acceleration_b: np.ndarray
    :param wheel_axes_b: ``(N, 3)`` matrix of wheel spin axes in the body frame.
    :type wheel_axes_b: np.ndarray

    :return: Time derivative of wheel angular momenta in N*m.
    :rtype: np.ndarray
    """
    return wheel_torque - wheel_axes_b @ angular_acceleration_b
