"""Numba-compiled inertial and orbit-relative attitude goals."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from GenADCS.backends.python.environment.ephemeris.ephemeris_model import planetary_state
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    dcm_to_quaternion,
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd
from GenADCS.backends.shared import _runtime_spec as layout
from .goal import shortest_arc_goal_quaternion


@njit(cache=True, nogil=True, inline="always")
def unit_rate(vector: np.ndarray, derivative: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    length = np.linalg.norm(vector)
    if length <= 0.0:
        raise ValueError("reference direction is undefined")
    unit = vector / length
    return unit, (derivative - np.dot(unit, derivative) * unit) / length


@njit(cache=True, nogil=True, inline="always")
def _boresight_rotation(boresight: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the rotation matrix mapping +Z [0, 0, 1] to unit vector boresight."""
    bx, by, bz = boresight[0], boresight[1], boresight[2]
    scale = max(abs(bx), abs(by))
    # Roundoff such as sin(pi) must not select the roll at the -Z antipode.
    pole_tolerance = 4.0 * np.finfo(np.float64).eps
    if scale == 0.0 or (bz < 0.0 and np.hypot(bx, by) <= pole_tolerance):
        rot = np.eye(3)
        if bz < 0.0:
            rot[1, 1] = -1.0
            rot[2, 2] = -1.0
        return rot

    # Rodrigues about (-by, bx, 0). Scale before squaring and use 1 - cos
    # directly, since 1 + bz can round to zero for a tilted boresight.
    x, y = bx / scale, by / scale
    k = (1.0 - bz) / (x * x + y * y)
    rot = np.empty((3, 3))
    rot[0, 0] = 1.0 - k * x * x
    rot[0, 1] = -k * x * y
    rot[0, 2] = bx
    rot[1, 0] = rot[0, 1]
    rot[1, 1] = 1.0 - k * y * y
    rot[1, 2] = by
    rot[2, 0] = -bx
    rot[2, 1] = -by
    rot[2, 2] = bz
    return rot


@njit(cache=True, nogil=True)
def orbit_axes(
    position: np.ndarray, velocity: np.ndarray, mu: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the radial and along-track unit vectors and their time derivatives.

    The derivatives follow two-body motion, ``a = -mu r / |r|^3``.
    """
    radius = np.linalg.norm(position)
    if radius <= 0.0:
        raise ValueError("orbital frame is undefined at zero position")
    acceleration = -mu * position / radius**3
    radial, radial_dot = unit_rate(position, velocity)

    tangent_raw = velocity - np.dot(velocity, radial) * radial
    tangent_dot_raw = (
        acceleration
        - (np.dot(acceleration, radial) + np.dot(velocity, radial_dot)) * radial
        - np.dot(velocity, radial) * radial_dot
    )
    tangent, tangent_dot = unit_rate(tangent_raw, tangent_dot_raw)
    return radial, radial_dot, tangent, tangent_dot, acceleration


@njit(cache=True, nogil=True)
def frame_reference(
    z: np.ndarray,
    z_dot: np.ndarray,
    x_raw: np.ndarray,
    x_dot_raw: np.ndarray,
    boresight: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the reference quaternion and body rate from a pointing axis.

    ``z`` is the inertial direction of body +Z and ``x_raw`` the inertial
    direction that fixes roll. The roll axis is projected into the plane
    normal to ``z`` with the derivative of the projection, so the returned
    body rate is the exact rate of the reference frame. A custom boresight
    rotates body +Z onto it.
    """
    scalar = np.dot(x_raw, z)
    scalar_dot = np.dot(x_dot_raw, z) + np.dot(x_raw, z_dot)
    x_projected = x_raw - scalar * z
    x_projected_dot = x_dot_raw - scalar_dot * z - scalar * z_dot
    x, x_dot = unit_rate(x_projected, x_projected_dot)
    y_raw = np.cross(z, x)
    y_dot_raw = np.cross(z_dot, x) + np.cross(z, x_dot)
    body_y, body_y_dot = unit_rate(y_raw, y_dot_raw)
    body_x = np.cross(body_y, z)
    body_x_dot = np.cross(body_y_dot, z) + np.cross(body_y, z_dot)

    dcm = np.empty((3, 3))
    dcm[0, :] = body_x
    dcm[1, :] = body_y
    dcm[2, :] = z
    rate = np.empty(3)
    rate[0] = np.dot(body_y_dot, z)
    rate[1] = np.dot(z_dot, body_x)
    rate[2] = np.dot(body_x_dot, body_y)
    if boresight[0] != 0.0 or boresight[1] != 0.0 or boresight[2] < 0.0:
        rot = _boresight_rotation(boresight)
        dcm = rot @ dcm
        rate = rot @ rate
    quaternion = dcm_to_quaternion(dcm)
    return quaternion, rate


@njit(cache=True, nogil=True)
def pointing_reference(
    state: np.ndarray,
    z: np.ndarray,
    z_dot: np.ndarray,
    x_raw: np.ndarray,
    x_dot_raw: np.ndarray,
    boresight: np.ndarray,
    constrain_roll: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference for pointing ``boresight`` along the inertial direction ``z``.

    When ``constrain_roll`` is True, ``x_raw`` fixes roll through
    :func:`frame_reference`. When False, the shortest-arc rotation from the
    current attitude aligns the boresight with zero roll torque, and the
    reference rate is the turn rate of ``z``, ``z x z_dot``, in body axes.
    """
    if not constrain_roll:
        quaternion = shortest_arc_goal_quaternion(state[layout.QUATERNION], z, boresight)
        w_inertial = np.cross(z, z_dot)
        rate = quaternion_to_dcm(quaternion) @ w_inertial
        return quaternion, rate
    return frame_reference(z, z_dot, x_raw, x_dot_raw, boresight)


@njit(cache=True, nogil=True)
def _reference(
    state: np.ndarray,
    epoch_jd: float,
    runtime: Any,
    mode: int,
    boresight: np.ndarray,
    constrain_roll: bool = False,
    sun_orbit_normal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct attitude/rate using the propagator's moving-frame convention.

    Body +Z (or ``boresight``) is the primary pointing axis. When
    ``constrain_roll`` is True, the selected secondary direction fixes roll;
    when False, the shortest-arc rotation from the current attitude aligns
    the boresight with zero roll torque. Mode IDs: nadir, zenith, along-track,
    cross-track, velocity, Sun. The returned body rate is resolved in body
    coordinates.
    """
    position = state[layout.POSITION]
    velocity = state[layout.VELOCITY]
    radial, radial_dot, tangent, tangent_dot, acceleration = orbit_axes(
        position, velocity, runtime.mu
    )
    orbit_normal_raw = np.cross(position, velocity)
    orbit_normal_dot_raw = np.cross(position, acceleration)
    orbit_normal, orbit_normal_dot = unit_rate(orbit_normal_raw, orbit_normal_dot_raw)

    if mode == 0:  # nadir
        z, z_dot = -radial, -radial_dot
        x_raw, x_dot_raw = tangent, tangent_dot
    elif mode == 1:  # zenith
        z, z_dot = radial, radial_dot
        x_raw, x_dot_raw = tangent, tangent_dot
    elif mode == 2:  # along-track
        z, z_dot = tangent, tangent_dot
        x_raw, x_dot_raw = radial, radial_dot
    elif mode == 3:  # cross-track
        z, z_dot = orbit_normal, orbit_normal_dot
        x_raw, x_dot_raw = radial, radial_dot
    elif mode == 4:  # instantaneous velocity
        z, z_dot = unit_rate(velocity, acceleration)
        x_raw, x_dot_raw = radial, radial_dot
    else:  # Sun-pointing
        tdb_jd = utc_jd_to_tdb_jd(epoch_jd)
        sun, sun_velocity = planetary_state(
            10,
            tdb_jd,
            runtime.ephemeris_segments,
            runtime.ephemeris_times,
            runtime.ephemeris_data,
        )
        sun *= 1000.0
        sun_velocity *= 1000.0
        z, z_dot = unit_rate(sun - position, sun_velocity - velocity)
        if sun_orbit_normal:
            x_raw, x_dot_raw = orbit_normal, orbit_normal_dot
        else:
            x_raw, x_dot_raw = tangent, tangent_dot
        projected = x_raw - np.dot(x_raw, z) * z
        if np.linalg.norm(projected) < 1e-10:
            x_raw, x_dot_raw = radial, radial_dot

    return pointing_reference(state, z, z_dot, x_raw, x_dot_raw, boresight, constrain_roll)


@njit(cache=True, nogil=True)
def _nadir(state, epoch_jd, runtime, boresight, constrain_roll=False):
    return _reference(state, epoch_jd, runtime, 0, boresight, constrain_roll)


@njit(cache=True, nogil=True)
def _zenith(state, epoch_jd, runtime, boresight, constrain_roll=False):
    return _reference(state, epoch_jd, runtime, 1, boresight, constrain_roll)


@njit(cache=True, nogil=True)
def _alongtrack(state, epoch_jd, runtime, boresight, constrain_roll=False):
    return _reference(state, epoch_jd, runtime, 2, boresight, constrain_roll)


@njit(cache=True, nogil=True)
def _crosstrack(state, epoch_jd, runtime, boresight, constrain_roll=False):
    return _reference(state, epoch_jd, runtime, 3, boresight, constrain_roll)


@njit(cache=True, nogil=True)
def _velocity(state, epoch_jd, runtime, boresight, constrain_roll=False):
    return _reference(state, epoch_jd, runtime, 4, boresight, constrain_roll)


@njit(cache=True, nogil=True)
def _sun(state, epoch_jd, runtime, boresight, constrain_roll=False, orbit_normal=False):
    return _reference(state, epoch_jd, runtime, 5, boresight, constrain_roll, orbit_normal)
