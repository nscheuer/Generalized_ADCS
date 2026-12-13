"""Selectable central plus J2--J6 gravity force model."""

import numpy as np
from numba import njit

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.gravity.j_gravity_model import (
    EARTH_REFERENCE_RADIUS_M,
    EARTH_ZONAL_COEFFICIENTS,
    gravity_acceleration_inertial_m_s2,
)
from GenADCS.backends.python.hardware.satellite_geometry import SatelliteGeometry


@njit(cache=True)
def zonal_gravity_force(
    position_i: np.ndarray,
    mass: float,
    epoch_jd: float,
    gravitational_parameter: float,
    reference_radius: float,
    zonal_coefficients: np.ndarray,
) -> np.ndarray:
    r"""Return central plus selected J2--J6 gravity force in inertial newtons.

    :param position_i: Spacecraft inertial position [m].
    :type position_i: np.ndarray
    :param mass: Spacecraft mass [kg].
    :type mass: float
    :param epoch_jd: Epoch in Julian days.
    :type epoch_jd: float
    :param gravitational_parameter: Central body gravitational parameter [m^3/s^2].
    :type gravitational_parameter: float
    :param reference_radius: Central body equatorial reference radius [m].
    :type reference_radius: float
    :param zonal_coefficients: Zonal harmonic coefficients ``[J2, J3, J4, J5, J6]``.
    :type zonal_coefficients: np.ndarray

    :return: Gravitational force in inertial coordinates [N].
    :rtype: np.ndarray
    """
    return mass * gravity_acceleration_inertial_m_s2(
        position_i,
        epoch_jd,
        gravitational_parameter,
        reference_radius,
        zonal_coefficients,
    )


class ZonalForceModel:
    """Central gravity force with any selected subset of J2 through J6.

    ``environment.j_gravity`` supplies configured coefficients when present;
    otherwise the standard Earth coefficients (EGM2008) are used, with that
    model's own reference radius. ``mu`` comes from the environment's body,
    and so does the reference radius of coefficients supplied by the caller.
    """

    def __init__(
        self,
        geometry: SatelliteGeometry,
        environment: Environment,
        degrees: tuple[int, ...] = (2, 3, 4, 5, 6),
    ) -> None:
        degrees = tuple(sorted(set(degrees)))
        if any(degree not in (2, 3, 4, 5, 6) for degree in degrees):
            raise ValueError("degrees must be selected from 2 through 6")
        self.mass = float(geometry.mass)
        if not np.isfinite(self.mass) or self.mass <= 0.0:
            raise ValueError("geometry.mass must be finite and positive")
        body = environment.planetary_body
        self.gravitational_parameter = float(body.gravitational_parameter)
        self.reference_radius = float(body.reference_radius)
        if self.gravitational_parameter <= 0.0 or self.reference_radius <= 0.0:
            raise ValueError(
                "environment body mu and reference radius must be positive"
            )
        configured = environment.j_gravity
        source = (
            configured.zonal_coefficients
            if configured is not None
            else EARTH_ZONAL_COEFFICIENTS
        )
        if len(source) < 5:
            raise ValueError("gravity coefficients must provide J2 through J6")
        coefficients = np.zeros(5, dtype=np.float64)
        for degree in degrees:
            coefficients[degree - 2] = source[degree - 2]
        self.degrees = degrees
        self.zonal_coefficients = np.ascontiguousarray(coefficients)
        # The default coefficients are defined with the gravity model's own
        # reference radius, not with the body's geometric radius. Coefficients
        # supplied by the caller keep the body's reference radius.
        if all(
            value == 0.0 or value == EARTH_ZONAL_COEFFICIENTS[index]
            for index, value in enumerate(coefficients)
        ):
            self.reference_radius = float(EARTH_REFERENCE_RADIUS_M)

    def coefficients_for_radius(self, radius):
        """Return the same field written with another reference radius.

        Only ``J_n R^n`` enters the potential, so ``J_n (R / radius)^n`` with
        ``radius`` gives the same acceleration. The simulation runtime carries
        one radius, the body's, which it also uses for eclipse and limb
        geometry.
        """
        orders = np.arange(2.0, 7.0)
        return np.ascontiguousarray(
            self.zonal_coefficients * (self.reference_radius / float(radius)) ** orders
        )

    def evaluate(self, position_i: np.ndarray, epoch_jd: float = 0.0) -> np.ndarray:
        r"""Evaluate central plus zonal gravity force in inertial coordinates [N].

        :param position_i: Spacecraft inertial position [m].
        :type position_i: np.ndarray
        :param epoch_jd: Epoch in Julian days.
        :type epoch_jd: float

        :return: Gravitational force in inertial coordinates [N].
        :rtype: np.ndarray
        """
        position_i = np.ascontiguousarray(position_i, dtype=np.float64)
        if position_i.shape != (3,) or not np.all(np.isfinite(position_i)):
            raise ValueError("position_i must be a finite inertial 3-vector")
        return zonal_gravity_force(
            position_i,
            self.mass,
            float(epoch_jd),
            self.gravitational_parameter,
            self.reference_radius,
            self.zonal_coefficients,
        )
