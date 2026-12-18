"""Central-field gravity-gradient torque for a fixed inertia tensor."""

import numpy as np
from numba import njit

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware.satellite_geometry import SatelliteGeometry
from GenADCS.backends.python.helpers.math.frames.frames import inertial_to_body
from GenADCS.backends.shared.validation import symmetric_geometry_inertia


@njit(cache=True, nogil=True)
def static_gravity_gradient_torque_with_rot(
    position_i: np.ndarray,
    rot: np.ndarray,
    inertia_b: np.ndarray,
    mu: float,
) -> np.ndarray:
    """Return gravity-gradient torque in body coordinates using a precomputed DCM."""
    radius = np.sqrt(np.dot(position_i, position_i))
    if radius == 0.0:
        raise ValueError("gravity gradient is undefined at the body's centre")
    radial_b = rot @ (position_i / radius)
    return (3.0 * mu / radius**3) * np.cross(radial_b, inertia_b @ radial_b)


@njit(cache=True, nogil=True)
def static_gravity_gradient_torque(
    position_i: np.ndarray,
    q_b_from_i: np.ndarray,
    inertia_b: np.ndarray,
    mu: float,
) -> np.ndarray:
    r"""Return :math:`3\mu/r^3 (\hat{r}_b \times I \hat{r}_b)` [N m].

    :param position_i: Spacecraft inertial position [m].
    :type position_i: np.ndarray
    :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
    :type q_b_from_i: np.ndarray
    :param inertia_b: Spacecraft inertia tensor in body coordinates [kg m^2], shape (3, 3).
    :type inertia_b: np.ndarray
    :param mu: Central body gravitational parameter [m^3/s^2].
    :type mu: float

    :return: Gravity-gradient torque in body coordinates [N m].
    :rtype: np.ndarray
    """
    radius = np.sqrt(np.dot(position_i, position_i))
    if radius == 0.0:
        raise ValueError("gravity gradient is undefined at the body's centre")
    radial_b = inertial_to_body(position_i / radius, q_b_from_i)
    return (3.0 * mu / radius**3) * np.cross(radial_b, inertia_b @ radial_b)


class StaticGravityGradientModel:
    r"""Central-field gravity-gradient torque model for a fixed inertia tensor."""

    def __init__(self, geometry: SatelliteGeometry) -> None:
        self.inertia_b = symmetric_geometry_inertia(geometry.inertia)

    def evaluate(
        self,
        position_i: np.ndarray,
        q_b_from_i: np.ndarray,
        environment: Environment,
    ) -> np.ndarray:
        r"""Evaluate gravity-gradient torque in body coordinates [N m].

        :param position_i: Spacecraft inertial position [m].
        :type position_i: np.ndarray
        :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
        :type q_b_from_i: np.ndarray
        :param environment: Environment providing the planetary body gravitational parameter.
        :type environment: Environment

        :return: Gravity-gradient torque in body coordinates [N m].
        :rtype: np.ndarray
        """
        return static_gravity_gradient_torque(
            np.asarray(position_i, dtype=np.float64),
            np.asarray(q_b_from_i, dtype=np.float64),
            self.inertia_b,
            float(environment.planetary_body.gravitational_parameter),
        )
