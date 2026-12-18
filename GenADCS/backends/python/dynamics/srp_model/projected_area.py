"""Separate projected-area solar radiation pressure force and torque models."""

import numpy as np
from numba import njit

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import BODY_SUN, SUN_RADIUS_M
from GenADCS.backends.python.hardware.satellite_geometry import SatelliteGeometry
from GenADCS.backends.python.helpers.math.frames.frames import (
    body_to_inertial,
    inertial_to_body,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd

from .._geometry import prepare_panels

# 1361 W/m^2 is the nominal total solar irradiance of IAU 2015 Resolution B3
# (Prsa et al., Astron. J. 152, 41, 2016, doi:10.3847/0004-6256/152/2/41). See
# docs/source/contributing/citations.rst.
AU_M = 149_597_870_700.0
SOLAR_PRESSURE_AT_1_AU_PA = 1361.0 / 299_792_458.0


@njit(cache=True, nogil=True)
def _panel_srp_force_b(
    position_i: np.ndarray,
    sun_position_i: np.ndarray,
    q_b_from_i: np.ndarray,
    normals_b: np.ndarray,
    areas: np.ndarray,
    optical_coefficients: np.ndarray,
    illumination: float,
) -> np.ndarray:
    sun_direction_i = sun_position_i - position_i
    distance = np.sqrt(np.dot(sun_direction_i, sun_direction_i))
    if distance == 0.0:
        raise ValueError("spacecraft and Sun positions coincide")
    sun_direction_b = inertial_to_body(sun_direction_i / distance, q_b_from_i)
    pressure = SOLAR_PRESSURE_AT_1_AU_PA * (AU_M / distance) ** 2 * illumination
    force_b = np.zeros(3)
    for i in range(len(areas)):
        cosine = np.dot(normals_b[i], sun_direction_b)
        if cosine > 0.0:
            specular, diffuse, absorptive = optical_coefficients[i]
            force_b -= (
                pressure
                * areas[i]
                * cosine
                * (
                    (absorptive + diffuse) * sun_direction_b
                    + (2.0 * specular * cosine + (2.0 / 3.0) * diffuse) * normals_b[i]
                )
            )
    return force_b


@njit(cache=True, nogil=True)
def projected_area_srp_with_rot(
    position_i: np.ndarray,
    sun_position_i: np.ndarray,
    rot: np.ndarray,
    normals_b: np.ndarray,
    arms_b: np.ndarray,
    areas: np.ndarray,
    optical_coefficients: np.ndarray,
    illumination: float,
    compute_force: bool,
    compute_torque: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return SRP inertial force and body torque using a precomputed DCM."""
    sun_direction_i = sun_position_i - position_i
    distance = np.sqrt(np.dot(sun_direction_i, sun_direction_i))
    if distance == 0.0:
        raise ValueError("spacecraft and Sun positions coincide")
    sun_direction_b = rot @ (sun_direction_i / distance)
    pressure = SOLAR_PRESSURE_AT_1_AU_PA * (AU_M / distance) ** 2 * illumination
    force_b = np.zeros(3)
    torque_b = np.zeros(3)
    for i in range(len(areas)):
        cosine = np.dot(normals_b[i], sun_direction_b)
        if cosine > 0.0:
            specular, diffuse, absorptive = optical_coefficients[i]
            face_force_b = (
                -pressure
                * areas[i]
                * cosine
                * (
                    (absorptive + diffuse) * sun_direction_b
                    + (2.0 * specular * cosine + (2.0 / 3.0) * diffuse) * normals_b[i]
                )
            )
            if compute_force:
                force_b += face_force_b
            if compute_torque:
                torque_b += np.cross(arms_b[i], face_force_b)
    force_i = rot.T @ force_b if compute_force else np.zeros(3)
    return force_i, torque_b


@njit(cache=True, nogil=True)
def projected_area_srp_force(
    position_i: np.ndarray,
    sun_position_i: np.ndarray,
    q_b_from_i: np.ndarray,
    normals_b: np.ndarray,
    areas: np.ndarray,
    optical_coefficients: np.ndarray,
    illumination: float = 1.0,
) -> np.ndarray:
    r"""Return solar radiation pressure force in inertial coordinates [N].

    :param position_i: Spacecraft inertial position [m].
    :type position_i: np.ndarray
    :param sun_position_i: Sun inertial position [m].
    :type sun_position_i: np.ndarray
    :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
    :type q_b_from_i: np.ndarray
    :param normals_b: Unit outward panel normals in body coordinates, shape (N, 3).
    :type normals_b: np.ndarray
    :param areas: Panel surface areas [m^2], shape (N,).
    :type areas: np.ndarray
    :param optical_coefficients: Panel optical coefficients ``(specular, diffuse, absorptive)``, shape (N, 3).
    :type optical_coefficients: np.ndarray
    :param illumination: Eclipse illumination factor in ``[0, 1]``.
    :type illumination: float

    :return: Solar radiation pressure force in inertial coordinates [N].
    :rtype: np.ndarray
    """
    force_b = _panel_srp_force_b(
        position_i,
        sun_position_i,
        q_b_from_i,
        normals_b,
        areas,
        optical_coefficients,
        illumination,
    )
    return body_to_inertial(force_b, q_b_from_i)


@njit(cache=True, nogil=True)
def projected_area_srp_torque(
    position_i: np.ndarray,
    sun_position_i: np.ndarray,
    q_b_from_i: np.ndarray,
    normals_b: np.ndarray,
    arms_b: np.ndarray,
    areas: np.ndarray,
    optical_coefficients: np.ndarray,
    illumination: float = 1.0,
) -> np.ndarray:
    r"""Return solar radiation pressure torque about the center of mass in body coordinates [N m].

    :param position_i: Spacecraft inertial position [m].
    :type position_i: np.ndarray
    :param sun_position_i: Sun inertial position [m].
    :type sun_position_i: np.ndarray
    :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
    :type q_b_from_i: np.ndarray
    :param normals_b: Unit outward panel normals in body coordinates, shape (N, 3).
    :type normals_b: np.ndarray
    :param arms_b: Panel center-of-pressure moment arms in body coordinates [m], shape (N, 3).
    :type arms_b: np.ndarray
    :param areas: Panel surface areas [m^2], shape (N,).
    :type areas: np.ndarray
    :param optical_coefficients: Panel optical coefficients ``(specular, diffuse, absorptive)``, shape (N, 3).
    :type optical_coefficients: np.ndarray
    :param illumination: Eclipse illumination factor in ``[0, 1]``.
    :type illumination: float

    :return: Solar radiation pressure torque in body coordinates [N m].
    :rtype: np.ndarray
    """
    sun_direction_i = sun_position_i - position_i
    distance = np.sqrt(np.dot(sun_direction_i, sun_direction_i))
    if distance == 0.0:
        raise ValueError("spacecraft and Sun positions coincide")
    sun_direction_b = inertial_to_body(sun_direction_i / distance, q_b_from_i)
    pressure = SOLAR_PRESSURE_AT_1_AU_PA * (AU_M / distance) ** 2 * illumination
    torque_b = np.zeros(3)
    for i in range(len(areas)):
        cosine = np.dot(normals_b[i], sun_direction_b)
        if cosine > 0.0:
            specular, diffuse, absorptive = optical_coefficients[i]
            force_b = (
                -pressure
                * areas[i]
                * cosine
                * (
                    (absorptive + diffuse) * sun_direction_b
                    + (2.0 * specular * cosine + (2.0 / 3.0) * diffuse) * normals_b[i]
                )
            )
            torque_b += np.cross(arms_b[i], force_b)
    return torque_b


class _ProjectedAreaSRPBase:
    def __init__(self, geometry: SatelliteGeometry) -> None:
        self.normals_b, self.arms_b, self.areas, coefficients = prepare_panels(geometry)
        self.optical_coefficients = np.ascontiguousarray(coefficients[:, 1:4])

    @staticmethod
    def _illumination(
        position_i: np.ndarray, epoch_jd: float, environment: Environment
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if environment.ephemeris is None:
            raise ValueError("SRP requires environment.ephemeris")
        position_i = np.asarray(position_i, dtype=np.float64)
        # Ephemeris.position returns body-centered km; calculations use metres.
        sun_position_i = 1000.0 * environment.ephemeris.position(
            BODY_SUN,
            utc_jd_to_tdb_jd(epoch_jd),
        )
        illumination, _, _ = environment.ephemeris.eclipse_state(
            position_i,
            sun_position_i,
            environment.planetary_body.reference_radius,
            SUN_RADIUS_M,
        )
        return position_i, sun_position_i, illumination


class ProjectedAreaSRPForceModel(_ProjectedAreaSRPBase):
    r"""Projected-area solar radiation pressure force model."""

    def evaluate(
        self,
        position_i: np.ndarray,
        q_b_from_i: np.ndarray,
        epoch_jd: float,
        environment: Environment,
    ) -> np.ndarray:
        r"""Evaluate solar radiation pressure force in inertial coordinates [N].

        :param position_i: Spacecraft inertial position [m].
        :type position_i: np.ndarray
        :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
        :type q_b_from_i: np.ndarray
        :param epoch_jd: Epoch in Julian days.
        :type epoch_jd: float
        :param environment: Environment providing ephemeris and planetary body data.
        :type environment: Environment

        :return: Solar radiation pressure force in inertial coordinates [N].
        :rtype: np.ndarray
        """
        position_i, sun_position_i, illumination = self._illumination(
            position_i, epoch_jd, environment
        )
        return projected_area_srp_force(
            position_i,
            sun_position_i,
            np.asarray(q_b_from_i, dtype=np.float64),
            self.normals_b,
            self.areas,
            self.optical_coefficients,
            illumination,
        )


class ProjectedAreaSRPTorqueModel(_ProjectedAreaSRPBase):
    r"""Projected-area solar radiation pressure torque model."""

    def evaluate(
        self,
        position_i: np.ndarray,
        q_b_from_i: np.ndarray,
        epoch_jd: float,
        environment: Environment,
    ) -> np.ndarray:
        r"""Evaluate solar radiation pressure torque in body coordinates [N m].

        :param position_i: Spacecraft inertial position [m].
        :type position_i: np.ndarray
        :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
        :type q_b_from_i: np.ndarray
        :param epoch_jd: Epoch in Julian days.
        :type epoch_jd: float
        :param environment: Environment providing ephemeris and planetary body data.
        :type environment: Environment

        :return: Solar radiation pressure torque in body coordinates [N m].
        :rtype: np.ndarray
        """
        position_i, sun_position_i, illumination = self._illumination(
            position_i, epoch_jd, environment
        )
        return projected_area_srp_torque(
            position_i,
            sun_position_i,
            np.asarray(q_b_from_i, dtype=np.float64),
            self.normals_b,
            self.arms_b,
            self.areas,
            self.optical_coefficients,
            illumination,
        )
