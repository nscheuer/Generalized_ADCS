"""Separate projected-area drag force and torque models."""

import numpy as np
from numba import njit

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware.satellite_geometry import SatelliteGeometry
from GenADCS.backends.python.helpers.math.frames.frames import (
    body_to_inertial,
    inertial_to_body,
)

from .._geometry import prepare_panels


@njit(cache=True, nogil=True)
def projected_area_drag_with_rot(
    velocity_relative_i: np.ndarray,
    rot: np.ndarray,
    density: float,
    normals_b: np.ndarray,
    arms_b: np.ndarray,
    areas: np.ndarray,
    drag_coefficients: np.ndarray,
    compute_force: bool,
    compute_torque: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return aerodynamic drag inertial force and body torque using a precomputed DCM."""
    if len(normals_b) != len(areas) or len(drag_coefficients) != len(areas):
        raise ValueError("panel arrays must have matching row counts")
    if compute_torque and len(arms_b) != len(areas):
        raise ValueError("panel arrays must have matching row counts")
    velocity_b = rot @ velocity_relative_i
    speed = np.sqrt(np.dot(velocity_b, velocity_b))
    force_b = np.zeros(3)
    torque_b = np.zeros(3)
    if speed > 0.0 and density > 0.0:
        for i in range(len(areas)):
            incidence = np.dot(normals_b[i], velocity_b) / speed
            if incidence > 0.0:
                face_force_b = (
                    -0.5
                    * density
                    * speed
                    * areas[i]
                    * drag_coefficients[i]
                    * incidence
                    * velocity_b
                )
                if compute_force:
                    force_b += face_force_b
                if compute_torque:
                    torque_b += np.cross(arms_b[i], face_force_b)
    force_i = rot.T @ force_b if compute_force else np.zeros(3)
    return force_i, torque_b


@njit(cache=True, nogil=True)
def projected_area_drag_force(
    velocity_relative_i: np.ndarray,
    q_b_from_i: np.ndarray,
    density: float,
    normals_b: np.ndarray,
    areas: np.ndarray,
    drag_coefficients: np.ndarray,
) -> np.ndarray:
    r"""Return aerodynamic drag force in inertial coordinates [N].

    :param velocity_relative_i: Spacecraft velocity relative to the atmosphere in inertial coordinates [m/s].
    :type velocity_relative_i: np.ndarray
    :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
    :type q_b_from_i: np.ndarray
    :param density: Atmospheric mass density [kg/m^3].
    :type density: float
    :param normals_b: Unit outward panel normals in body coordinates, shape (N, 3).
    :type normals_b: np.ndarray
    :param areas: Panel surface areas [m^2], shape (N,).
    :type areas: np.ndarray
    :param drag_coefficients: Panel drag coefficients, shape (N,).
    :type drag_coefficients: np.ndarray

    :return: Aerodynamic drag force in inertial coordinates [N].
    :rtype: np.ndarray
    """
    if len(normals_b) != len(areas) or len(drag_coefficients) != len(areas):
        raise ValueError("panel arrays must have matching row counts")
    velocity_b = inertial_to_body(velocity_relative_i, q_b_from_i)
    speed = np.sqrt(np.dot(velocity_b, velocity_b))
    force_b = np.zeros(3)
    if speed > 0.0 and density > 0.0:
        for i in range(len(areas)):
            incidence = np.dot(normals_b[i], velocity_b) / speed
            if incidence > 0.0:
                force_b -= (
                    0.5 * density * speed * areas[i] * drag_coefficients[i] * incidence * velocity_b
                )
    return body_to_inertial(force_b, q_b_from_i)


@njit(cache=True, nogil=True)
def projected_area_drag_torque(
    velocity_relative_i: np.ndarray,
    q_b_from_i: np.ndarray,
    density: float,
    normals_b: np.ndarray,
    arms_b: np.ndarray,
    areas: np.ndarray,
    drag_coefficients: np.ndarray,
) -> np.ndarray:
    r"""Return aerodynamic drag torque about the center of mass in body coordinates [N m].

    :param velocity_relative_i: Spacecraft velocity relative to the atmosphere in inertial coordinates [m/s].
    :type velocity_relative_i: np.ndarray
    :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
    :type q_b_from_i: np.ndarray
    :param density: Atmospheric mass density [kg/m^3].
    :type density: float
    :param normals_b: Unit outward panel normals in body coordinates, shape (N, 3).
    :type normals_b: np.ndarray
    :param arms_b: Panel center-of-pressure moment arms in body coordinates [m], shape (N, 3).
    :type arms_b: np.ndarray
    :param areas: Panel surface areas [m^2], shape (N,).
    :type areas: np.ndarray
    :param drag_coefficients: Panel drag coefficients, shape (N,).
    :type drag_coefficients: np.ndarray

    :return: Aerodynamic drag torque in body coordinates [N m].
    :rtype: np.ndarray
    """
    if (
        len(normals_b) != len(areas)
        or len(arms_b) != len(areas)
        or len(drag_coefficients) != len(areas)
    ):
        raise ValueError("panel arrays must have matching row counts")
    velocity_b = inertial_to_body(velocity_relative_i, q_b_from_i)
    speed = np.sqrt(np.dot(velocity_b, velocity_b))
    torque_b = np.zeros(3)
    if speed > 0.0 and density > 0.0:
        for i in range(len(areas)):
            incidence = np.dot(normals_b[i], velocity_b) / speed
            if incidence > 0.0:
                face_force_b = (
                    -0.5
                    * density
                    * speed
                    * areas[i]
                    * drag_coefficients[i]
                    * incidence
                    * velocity_b
                )
                torque_b += np.cross(arms_b[i], face_force_b)
    return torque_b


class _ProjectedAreaDragBase:
    def __init__(self, geometry: SatelliteGeometry) -> None:
        self.normals_b, self.arms_b, self.areas, coefficients = prepare_panels(geometry)
        self.drag_coefficients = np.ascontiguousarray(coefficients[:, 0])

    @staticmethod
    def _flow(
        position_i: np.ndarray,
        velocity_i: np.ndarray,
        epoch_jd: float,
        environment: Environment,
    ) -> tuple[np.ndarray, float]:
        if environment.atmosphere is None:
            raise ValueError("drag requires environment.atmosphere")
        position_i = np.asarray(position_i, dtype=np.float64)
        density = environment.atmosphere.density(position_i, epoch_jd)
        atmosphere_velocity = environment.atmosphere.velocity(position_i, epoch_jd)
        return np.asarray(velocity_i, dtype=np.float64) - atmosphere_velocity, density


class ProjectedAreaDragForceModel(_ProjectedAreaDragBase):
    r"""Projected-area aerodynamic drag force model."""

    def evaluate(
        self,
        position_i: np.ndarray,
        velocity_i: np.ndarray,
        q_b_from_i: np.ndarray,
        epoch_jd: float,
        environment: Environment,
    ) -> np.ndarray:
        r"""Evaluate aerodynamic drag force in inertial coordinates [N].

        :param position_i: Spacecraft inertial position [m].
        :type position_i: np.ndarray
        :param velocity_i: Spacecraft inertial velocity [m/s].
        :type velocity_i: np.ndarray
        :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
        :type q_b_from_i: np.ndarray
        :param epoch_jd: Epoch in Julian days.
        :type epoch_jd: float
        :param environment: Environment providing the atmosphere model.
        :type environment: Environment

        :return: Aerodynamic drag force in inertial coordinates [N].
        :rtype: np.ndarray
        """
        relative_velocity, density = self._flow(position_i, velocity_i, epoch_jd, environment)
        return projected_area_drag_force(
            relative_velocity,
            np.asarray(q_b_from_i, dtype=np.float64),
            density,
            self.normals_b,
            self.areas,
            self.drag_coefficients,
        )


class ProjectedAreaDragTorqueModel(_ProjectedAreaDragBase):
    r"""Projected-area aerodynamic drag torque model."""

    def evaluate(
        self,
        position_i: np.ndarray,
        velocity_i: np.ndarray,
        q_b_from_i: np.ndarray,
        epoch_jd: float,
        environment: Environment,
    ) -> np.ndarray:
        r"""Evaluate aerodynamic drag torque in body coordinates [N m].

        :param position_i: Spacecraft inertial position [m].
        :type position_i: np.ndarray
        :param velocity_i: Spacecraft inertial velocity [m/s].
        :type velocity_i: np.ndarray
        :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
        :type q_b_from_i: np.ndarray
        :param epoch_jd: Epoch in Julian days.
        :type epoch_jd: float
        :param environment: Environment providing the atmosphere model.
        :type environment: Environment

        :return: Aerodynamic drag torque in body coordinates [N m].
        :rtype: np.ndarray
        """
        relative_velocity, density = self._flow(position_i, velocity_i, epoch_jd, environment)
        return projected_area_drag_torque(
            relative_velocity,
            np.asarray(q_b_from_i, dtype=np.float64),
            density,
            self.normals_b,
            self.arms_b,
            self.areas,
            self.drag_coefficients,
        )
