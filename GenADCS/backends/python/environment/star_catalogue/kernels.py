"""Numba kernels for star visibility from a spacecraft.

A catalogue star with inertial unit direction ``s`` is visible when

1. it is inside the field of view: ``s . b >= cos(fov_half_angle)``,
2. it is not behind the Earth disc: ``s . n <= sqrt(1 - (R / |r|)^2)``, with
   ``n = -r / |r|`` the nadir direction (Vallado 2013), and
3. it is not behind the Moon disc: ``s . m <= sqrt(1 - (R_moon / |d|)^2)``,
   with ``d`` the Moon position relative to the spacecraft and ``m = d / |d|``.

``sqrt(1 - x^2)`` is ``cos(asin(x))``, the cosine of the disc's angular radius,
as in GenADCS 0.2.2. A zero ``position`` or ``moon`` vector turns its
occlusion test off.
"""

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    rotate_inertial_to_sensor,
)

# Mean lunar radius [m], as GenADCS 0.2.2 (EarthConstants.R_moon = 1737.4 km).
MOON_RADIUS_M = 1737400.0


@njit(cache=True, nogil=True)
def disc_cosine(body_radius: float, distance: float) -> float:
    """Cosine of the angular radius of a sphere of ``body_radius`` at ``distance``."""
    ratio = min(body_radius / distance, 1.0)
    return np.sqrt(1.0 - ratio * ratio)


@njit(cache=True, nogil=True)
def _occluders(position, earth_radius, moon):
    nadir = np.zeros(3)
    cos_earth = 2.0
    r = np.sqrt(np.dot(position, position))
    if r > 0.0:
        nadir = -position / r
        cos_earth = disc_cosine(earth_radius, r)
    moon_dir = np.zeros(3)
    cos_moon = 2.0
    d = np.sqrt(np.dot(moon, moon))
    if d > 0.0:
        moon_dir = moon / d
        cos_moon = disc_cosine(MOON_RADIUS_M, d)
    return nadir, cos_earth, moon_dir, cos_moon


@njit(cache=True, nogil=True)
def visible_star_mask(
    directions: np.ndarray,
    boresight: np.ndarray,
    fov_half_angle: float,
    position: np.ndarray,
    earth_radius: float,
    moon: np.ndarray,
) -> np.ndarray:
    """Which catalogue stars pass the field-of-view, Earth-disc and Moon-disc tests."""
    nadir, cos_earth, moon_dir, cos_moon = _occluders(position, earth_radius, moon)
    cos_fov = np.cos(fov_half_angle)
    mask = np.zeros(directions.shape[0], np.bool_)
    for k in range(directions.shape[0]):
        s = directions[k]
        mask[k] = (
            np.dot(s, boresight) >= cos_fov
            and np.dot(s, nadir) <= cos_earth
            and np.dot(s, moon_dir) <= cos_moon
        )
    return mask


@njit(cache=True, nogil=True)
def count_visible_stars(
    directions: np.ndarray,
    boresight: np.ndarray,
    fov_half_angle: float,
    position: np.ndarray,
    earth_radius: float,
    moon: np.ndarray,
    stop_at: int = 0,
) -> int:
    """Number of visible stars; with ``stop_at > 0`` counting stops there."""
    nadir, cos_earth, moon_dir, cos_moon = _occluders(position, earth_radius, moon)
    cos_fov = np.cos(fov_half_angle)
    count = 0
    for k in range(directions.shape[0]):
        s = directions[k]
        if (
            np.dot(s, boresight) >= cos_fov
            and np.dot(s, nadir) <= cos_earth
            and np.dot(s, moon_dir) <= cos_moon
        ):
            count += 1
            if stop_at > 0 and count >= stop_at:
                break
    return count


@njit(cache=True, nogil=True)
def sensor_boresight_inertial(
    attitude: np.ndarray, orientation: np.ndarray, misalignment: np.ndarray
) -> np.ndarray:
    """Inertial direction of the sensor's +Z axis (third row of the inertial-to-sensor rotation)."""
    boresight = np.zeros(3)
    for j in range(3):
        unit = np.zeros(3)
        unit[j] = 1.0
        boresight[j] = rotate_inertial_to_sensor(unit, attitude, orientation, misalignment)[2]
    return boresight


@njit(cache=True, nogil=True)
def in_forward_cone(vector_sensor: np.ndarray, half_angle: float) -> bool:
    """Whether a sensor-frame vector lies strictly inside the +Z cone of ``half_angle``."""
    return (
        np.dot(vector_sensor, vector_sensor) > 0.0
        and np.arctan2(
            np.sqrt(vector_sensor[0] ** 2 + vector_sensor[1] ** 2), vector_sensor[2]
        )
        < half_angle
    )
