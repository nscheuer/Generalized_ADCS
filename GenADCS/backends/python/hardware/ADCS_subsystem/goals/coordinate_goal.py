"""Geodetic coordinate pointing goal."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.frames.conversions import (
    EARTH_ROTATION_RATE_RAD_S,
    ecef_to_gcrf_matrix,
)
from GenADCS.backends.python.helpers.math.kepler import keplerian_step
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    dcm_to_quaternion,
)
from GenADCS.backends.shared.earth_constants import (
    EARTH_EQUATORIAL_RADIUS_M,
    WGS84_INVERSE_FLATTENING,
)
from GenADCS.backends.shared.renamed import accept_alt

from ._orbital_kernels import _boresight_rotation, _pointing_reference
from .goal import Goal, validate_reference_state, validate_vector

# Forward-motion compensation (CoordinateFMCGoal).
# Earth rotation rate relative to inertial space [rad/s], as in the atmosphere model.
_EARTH_RATE = EARTH_ROTATION_RATE_RAD_S
_WGS84_A = EARTH_EQUATORIAL_RADIUS_M  # WGS84 semi-major axis [m]
_WGS84_B = EARTH_EQUATORIAL_RADIUS_M * (1.0 - 1.0 / WGS84_INVERSE_FLATTENING)  # semi-minor [m]
_FMC_MIN_SIN_ELEVATION = math.sin(math.radians(1.0))  # limb margin: 1 deg
_FMC_NEWTON_ITERATIONS = 20
_FMC_NEWTON_TOLERANCE_S = 1e-9
_FMC_RATE_STEP_S = 0.25


@njit(cache=True, nogil=True)
def _coordinate_line_of_sight(position, epoch_jd, target_ecef):
    """Inertial unit vector from the spacecraft to the target."""
    target = ecef_to_gcrf_matrix(epoch_jd, epoch_jd) @ target_ecef
    relative = target - position
    distance = np.linalg.norm(relative)
    if distance == 0.0:
        raise ValueError("spacecraft position coincides with coordinate target")
    return relative / distance


@njit(cache=True, nogil=True)
def _coordinate_dcm(position, velocity, epoch_jd, target_ecef):
    z_axis = _coordinate_line_of_sight(position, epoch_jd, target_ecef)

    x_raw = velocity - np.dot(velocity, z_axis) * z_axis
    x_norm = np.linalg.norm(x_raw)
    if x_norm < 1e-12:
        position_norm = np.linalg.norm(position)
        if position_norm == 0.0:
            raise ValueError("coordinate goal roll reference is degenerate")
        radial = position / position_norm
        x_raw = radial - np.dot(radial, z_axis) * z_axis
        x_norm = np.linalg.norm(x_raw)
    if x_norm < 1e-12:
        raise ValueError("coordinate goal roll reference is degenerate")
    x_axis = x_raw / x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)

    inertial_to_body = np.empty((3, 3))
    inertial_to_body[0, :] = x_axis
    inertial_to_body[1, :] = y_axis
    inertial_to_body[2, :] = z_axis
    return inertial_to_body


@njit(cache=True, nogil=True)
def _rotate_about_z(vector, angle):
    """Rotate ``vector`` by ``angle`` radians about +Z."""
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    return np.array(
        [
            cos_angle * vector[0] - sin_angle * vector[1],
            sin_angle * vector[0] + cos_angle * vector[1],
            vector[2],
        ]
    )


@njit(cache=True, nogil=True)
def _coordinate_fmc_dcm(position, velocity, epoch_jd, target_ecef, fmc_level):
    """Point at the FMC tilt angle, using the coordinate for tilt azimuth."""
    target = ecef_to_gcrf_matrix(epoch_jd, epoch_jd) @ target_ecef
    radius = np.linalg.norm(position)
    if radius == 0.0:
        raise ValueError("coordinate FMC goal is undefined at zero position")
    radial = position / radius
    nadir = -radial

    # The target fixes the horizontal tilt azimuth at the spacecraft. If it
    # lies directly below, use projected ground velocity to resolve azimuth.
    target_direction = target - position
    azimuth = target_direction - np.dot(target_direction, radial) * radial
    azimuth_norm = np.linalg.norm(azimuth)
    earth_rate = np.array([0.0, 0.0, EARTH_ROTATION_RATE_RAD_S])
    ground_velocity = velocity - np.cross(earth_rate, position)
    if azimuth_norm < 1e-12:
        azimuth = ground_velocity - np.dot(ground_velocity, radial) * radial
        azimuth_norm = np.linalg.norm(azimuth)
    if azimuth_norm < 1e-12:
        raise ValueError("coordinate FMC tilt azimuth is degenerate")
    azimuth /= azimuth_norm

    # FMC n sets the nadir tilt to acos(1/n), giving v*cos(theta)=v/n
    # when the tilt azimuth follows the ground-track direction.
    tilt = np.arccos(1.0 / fmc_level)
    z_axis = np.cos(tilt) * nadir + np.sin(tilt) * azimuth

    x_raw = ground_velocity - np.dot(ground_velocity, z_axis) * z_axis
    x_norm = np.linalg.norm(x_raw)
    if x_norm < 1e-12:
        x_raw = radial - np.dot(radial, z_axis) * z_axis
        x_norm = np.linalg.norm(x_raw)
    if x_norm < 1e-12:
        raise ValueError("coordinate FMC roll reference is degenerate")
    x_axis = x_raw / x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)

    inertial_to_body = np.empty((3, 3))
    inertial_to_body[0, :] = x_axis
    inertial_to_body[1, :] = y_axis
    inertial_to_body[2, :] = z_axis
    return inertial_to_body


@njit(cache=True)
def _wgs84_metric(vector):
    """Multiply by D = diag(1, 1, a²/b²) for the WGS84 quadric."""
    return np.array([vector[0], vector[1], vector[2] * (_WGS84_A / _WGS84_B)**2])


@njit(cache=True)
def _ground_kinematics(r, v):
    """Radial WGS84 intercept and its two time derivatives in inertial axes."""
    # Project p = a r / sqrt(r.Dr). On a Kepler arc the acceleration is
    # radial and cancels when differentiating this normalized direction.
    dr = _wgs84_metric(r)
    rr = np.dot(r, dr)
    scale = _WGS84_A / math.sqrt(rr)
    alpha = np.dot(v, dr) / rr
    beta = np.dot(v, _wgs84_metric(v)) / rr
    return (
        scale * r,
        scale * (v - alpha * r),
        scale * ((3.0 * alpha * alpha - beta) * r - 2.0 * alpha * v),
    )


@njit(cache=True)
def _line_of_sight_dcm(position, velocity, z_axis):
    """Frame with body +Z on ``z_axis`` and +X along the projected velocity."""
    x_raw = velocity - np.dot(velocity, z_axis) * z_axis
    x_norm = np.linalg.norm(x_raw)
    if x_norm < 1e-12:
        radial = position / np.linalg.norm(position)
        x_raw = radial - np.dot(radial, z_axis) * z_axis
        x_norm = np.linalg.norm(x_raw)
    if x_norm < 1e-12:
        raise ValueError("coordinate FMC roll reference is degenerate")
    x_axis = x_raw / x_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)

    dcm = np.empty((3, 3))
    dcm[0, :] = x_axis
    dcm[1, :] = y_axis
    dcm[2, :] = z_axis
    return dcm


@njit(cache=True)
def _fmc_line_of_sight(
    position, velocity, earth_angle, target_ground, height_m, mu, fmc_level, offset_guess
):
    """Forward-motion-compensation line of sight for one orbit state.

    ``position`` and ``velocity`` are in an inertial frame whose axes coincide
    with the Earth-fixed axes when ``earth_angle`` is zero; an Earth-fixed
    vector ``p`` sits at ``Rz(earth_angle + rate * s) p`` after ``s`` seconds.
    The orbit is moved to other times with a two-body Kepler step.

    Returns ``(valid, line_of_sight, cos_off_nadir, sin_elevation,
    closest_offset)``. ``closest_offset`` is the time from now to the closest
    approach to the target [s]; ``sin_elevation`` is the sine of the
    spacecraft's elevation above the local horizontal at the aim point.
    """
    line_of_sight = np.zeros(3)
    # 1. Newton on the squared chord between two WGS84 surface points.
    offset = offset_guess
    converged = False
    closest_position = position
    for _ in range(_FMC_NEWTON_ITERATIONS):
        closest_position, closest_velocity = keplerian_step(
            position, velocity, mu, offset
        )
        target = _rotate_about_z(target_ground, earth_angle + _EARTH_RATE * offset)
        target_velocity = np.array(
            [-_EARTH_RATE * target[1], _EARTH_RATE * target[0], 0.0]
        )
        target_acceleration = np.array(
            [-_EARTH_RATE * target_velocity[1], _EARTH_RATE * target_velocity[0], 0.0]
        )
        ground, rate, acceleration = _ground_kinematics(closest_position, closest_velocity)
        separation = ground - target
        separation_rate = rate - target_velocity
        slope = np.dot(separation_rate, separation_rate) + np.dot(
            separation, acceleration - target_acceleration
        )
        if not slope > 0.0:
            return False, line_of_sight, 0.0, 0.0, offset
        change = np.dot(separation, separation_rate) / slope
        offset -= change
        if abs(change) <= _FMC_NEWTON_TOLERANCE_S:
            converged = True
            break
    if not converged:
        return False, line_of_sight, 0.0, 0.0, offset

    # 2. Earth-fixed sub-satellite directions at closest approach and at the
    #    slowed time tau = t_c + (t - t_c) / n, i.e. (1 - 1/n) of the way from
    #    now to closest approach.
    closest_position, closest_velocity = keplerian_step(position, velocity, mu, offset)
    sub_closest = _rotate_about_z(
        closest_position, -(earth_angle + _EARTH_RATE * offset)
    )
    sub_closest /= np.linalg.norm(sub_closest)
    slowed_offset = offset * (1.0 - 1.0 / fmc_level)
    slowed_position, slowed_velocity = keplerian_step(
        position, velocity, mu, slowed_offset
    )
    sub_slowed = _rotate_about_z(
        slowed_position, -(earth_angle + _EARTH_RATE * slowed_offset)
    )
    sub_slowed /= np.linalg.norm(sub_slowed)

    # 3. Carry the target along the ground track by the rotation that takes the
    #    closest-approach sub-point to the slowed sub-point.
    target_unit = target_ground / np.linalg.norm(target_ground)
    axis = np.cross(sub_closest, sub_slowed)
    cos_arc = np.dot(sub_closest, sub_slowed)
    aim_unit = (
        cos_arc * target_unit
        + np.cross(axis, target_unit)
        + axis * (np.dot(axis, target_unit) / (1.0 + cos_arc))
    )
    aim_unit /= np.linalg.norm(aim_unit)
    # Add geodetic height along the local vertical at the new surface point.
    normal = _wgs84_metric(aim_unit)
    radius = _WGS84_A / math.sqrt(np.dot(aim_unit, normal))
    normal /= np.linalg.norm(normal)
    aim = radius * aim_unit + height_m * normal

    # 4. Line of sight, off-nadir angle and elevation at the aim point.
    position_fixed = _rotate_about_z(position, -earth_angle)
    relative = aim - position_fixed
    distance = np.linalg.norm(relative)
    position_radius = np.linalg.norm(position)
    if distance == 0.0:
        return False, line_of_sight, 0.0, 0.0, offset
    cos_off_nadir = -np.dot(relative, position_fixed) / (distance * position_radius)
    sin_elevation = -np.dot(relative, normal) / distance
    line_of_sight = _rotate_about_z(relative / distance, earth_angle)
    return True, line_of_sight, cos_off_nadir, sin_elevation, offset


@njit(cache=True, nogil=True)
def _coordinate_reference(state, epoch_jd, target_ecef, mu, boresight, constrain_roll):
    """Return the reference attitude and feed-forward body rate.

    The body +Z axis points from the spacecraft to the target. When
    ``constrain_roll`` is True, body +X follows projected velocity to resolve
    roll, and a central difference of the complete frame includes both
    line-of-sight motion and roll-frame motion. A boresight other than +Z
    rotates that frame by the minimal rotation taking +Z to the boresight, as
    the orbit-relative goals do. When False, roll is free as in
    :func:`_pointing_reference`, with the line-of-sight rate from the same
    central difference.
    """
    position = state[7:10]
    velocity = state[10:13]

    # Differentiate over a one-second centered interval.
    # The central-body two-body acceleration provides the state derivative;
    # Earth rotation enters through the epoch-dependent ECEF/GCRF transform.
    radius = np.linalg.norm(position)
    if radius == 0.0:
        raise ValueError("coordinate goal is undefined at zero position")
    acceleration = -mu * position / radius**3
    step = 1.0
    plus_position = position + step * velocity + 0.5 * step * step * acceleration
    minus_position = position - step * velocity + 0.5 * step * step * acceleration
    plus_velocity = velocity + step * acceleration
    minus_velocity = velocity - step * acceleration
    day_step = step / 86400.0
    if not constrain_roll:
        z_axis = _coordinate_line_of_sight(position, epoch_jd, target_ecef)
        z_plus = _coordinate_line_of_sight(
            plus_position, epoch_jd + day_step, target_ecef
        )
        z_minus = _coordinate_line_of_sight(
            minus_position, epoch_jd - day_step, target_ecef
        )
        z_dot = (z_plus - z_minus) / (2.0 * step)
        # Free roll uses no roll axis.
        unused = np.zeros(3)
        return _pointing_reference(
            state, z_axis, z_dot, unused, unused, boresight, False
        )

    dcm = _coordinate_dcm(position, velocity, epoch_jd, target_ecef)
    quaternion = dcm_to_quaternion(dcm)
    dcm_plus = _coordinate_dcm(
        plus_position, plus_velocity, epoch_jd + day_step, target_ecef
    )
    dcm_minus = _coordinate_dcm(
        minus_position, minus_velocity, epoch_jd - day_step, target_ecef
    )
    dcm_dot = (dcm_plus - dcm_minus) / (2.0 * step)
    omega_skew_body = -dcm_dot @ dcm.T
    body_rate = np.array(
        [
            0.5 * (omega_skew_body[2, 1] - omega_skew_body[1, 2]),
            0.5 * (omega_skew_body[0, 2] - omega_skew_body[2, 0]),
            0.5 * (omega_skew_body[1, 0] - omega_skew_body[0, 1]),
        ]
    )
    if boresight[0] != 0.0 or boresight[1] != 0.0 or boresight[2] < 0.0:
        rot = _boresight_rotation(boresight)
        quaternion = dcm_to_quaternion(rot @ dcm)
        body_rate = rot @ body_rate
    return quaternion, body_rate


@njit(cache=True, nogil=True)
def _coordinate_fmc_rate(
    state,
    epoch_jd,
    target_ground,
    mu,
    fmc_level,
    max_off_nadir_rad,
    height_m,
    constrain_roll,
):
    """Return attitude/rate for forward-motion compensation over a target.

    With ``t_c`` the time of closest approach to the target, the boresight
    points at the ground point that the target's along-track position had at
    the slowed time ``t_c + (t - t_c) / fmc_level``, so the footprint follows
    the ground track at ``1 / fmc_level`` of the ground speed and crosses the
    target at ``t_c``. Outside the pass window the reference is nadir
    pointing. The rate is a central difference of the same frame over
    +/-0.25 s along the two-body orbit. When ``constrain_roll`` is False, roll
    is free as in :func:`_pointing_reference` and the same central difference
    gives the line-of-sight rate alone.
    """
    position_gcrf = state[7:10]
    velocity_gcrf = state[10:13]
    if np.linalg.norm(position_gcrf) == 0.0:
        raise ValueError("coordinate FMC goal is undefined at zero position")
    # Work in the inertial frame that coincides with the Earth-fixed frame now.
    gcrf_to_frame = np.ascontiguousarray(ecef_to_gcrf_matrix(epoch_jd, epoch_jd).T)
    position = gcrf_to_frame @ np.ascontiguousarray(position_gcrf)
    velocity = gcrf_to_frame @ np.ascontiguousarray(velocity_gcrf)

    step = _FMC_RATE_STEP_S
    plus_position, plus_velocity = keplerian_step(position, velocity, mu, step)
    minus_position, minus_velocity = keplerian_step(position, velocity, mu, -step)

    in_pass = False
    z_axis = np.zeros(3)
    z_plus = np.zeros(3)
    z_minus = np.zeros(3)
    # Use the WGS84 tangent plane at the specified target.
    up = _wgs84_metric(target_ground)
    if np.dot(position - target_ground, up) >= height_m * np.linalg.norm(up):
        valid, z_axis, cos_off_nadir, sin_elevation, closest = _fmc_line_of_sight(
            position, velocity, 0.0, target_ground, height_m, mu, fmc_level, 0.0
        )
        if (
            valid
            and cos_off_nadir >= math.cos(max_off_nadir_rad)
            and sin_elevation >= _FMC_MIN_SIN_ELEVATION
        ):
            valid_plus, z_plus, _, _, _ = _fmc_line_of_sight(
                plus_position,
                plus_velocity,
                _EARTH_RATE * step,
                target_ground,
                height_m,
                mu,
                fmc_level,
                closest - step,
            )
            valid_minus, z_minus, _, _, _ = _fmc_line_of_sight(
                minus_position,
                minus_velocity,
                -_EARTH_RATE * step,
                target_ground,
                height_m,
                mu,
                fmc_level,
                closest + step,
            )
            in_pass = valid_plus and valid_minus
    if not in_pass:
        z_axis = -position / np.linalg.norm(position)
        z_plus = -plus_position / np.linalg.norm(plus_position)
        z_minus = -minus_position / np.linalg.norm(minus_position)

    if not constrain_roll:
        frame_to_gcrf = np.ascontiguousarray(gcrf_to_frame.T)
        z_dot = (z_plus - z_minus) / (2.0 * step)
        # Free roll uses no roll axis.
        unused = np.zeros(3)
        return _pointing_reference(
            state,
            frame_to_gcrf @ np.ascontiguousarray(z_axis),
            frame_to_gcrf @ np.ascontiguousarray(z_dot),
            unused,
            unused,
            np.array([0.0, 0.0, 1.0]),
            False,
        )

    dcm = _line_of_sight_dcm(position, velocity, z_axis)
    dcm_plus = _line_of_sight_dcm(plus_position, plus_velocity, z_plus)
    dcm_minus = _line_of_sight_dcm(minus_position, minus_velocity, z_minus)
    dcm_dot = (dcm_plus - dcm_minus) / (2.0 * step)
    omega_skew_body = -dcm_dot @ dcm.T
    body_rate = np.array(
        [
            0.5 * (omega_skew_body[2, 1] - omega_skew_body[1, 2]),
            0.5 * (omega_skew_body[0, 2] - omega_skew_body[2, 0]),
            0.5 * (omega_skew_body[1, 0] - omega_skew_body[0, 1]),
        ]
    )
    quaternion = dcm_to_quaternion(dcm @ gcrf_to_frame)
    return quaternion, body_rate


@accept_alt
class CoordinateGoal(Goal):
    """Track a fixed WGS84 latitude/longitude/altitude coordinate.

    Parameters
    ----------
    lat : float
        WGS84 geodetic latitude in degrees.
    lon : float
        WGS84 longitude in degrees.
    alt_km : float
        Altitude above the WGS84 ellipsoid in kilometers, matching the
        upstream ``Coordinate_Goal`` constructor.
    boresight : array_like, optional
        Body-frame axis to point at the coordinate (normalized; default
        ``[0, 0, 1]``). The pointing frame is rotated by the minimal rotation
        taking +Z to this axis, as in the orbit-relative goals.
    constrain_roll : bool, optional
        With ``False`` (default) the shortest-arc rotation from the current
        attitude points the boresight at the coordinate and leaves roll free,
        as in the orbit-relative goals. The reference rate is then the turn
        rate of the line of sight, with no component along the boresight. With
        ``True`` body +X (before the boresight rotation) follows the velocity
        projected normal to the line of sight, and the rate is that of the
        whole frame.
    """

    kernel = staticmethod(_coordinate_reference)

    def __init__(
        self,
        lat: float,
        lon: float,
        alt_km: float = 0.0,
        boresight=None,
        constrain_roll: bool = False,
    ) -> None:
        if not isinstance(constrain_roll, bool):
            raise TypeError("constrain_roll must be a bool")
        self.constrain_roll = constrain_roll
        lat, lon, alt_km = float(lat), float(lon), float(alt_km)
        if not all(map(math.isfinite, (lat, lon, alt_km))):
            raise ValueError("latitude, longitude, and altitude must be finite")
        if not -90.0 <= lat <= 90.0:
            raise ValueError("latitude must be between -90 and 90 degrees")
        if not -180.0 <= lon <= 180.0:
            raise ValueError("longitude must be between -180 and 180 degrees")
        if alt_km < -EARTH_EQUATORIAL_RADIUS_M / 1000.0:
            raise ValueError("altitude is below the WGS84 ellipsoid center")
        self.lat_deg = lat
        self.lon_deg = lon
        self.alt_km = alt_km
        self.target_ecef_m = self._geodetic_to_ecef(lat, lon, alt_km)
        if boresight is None:
            self._boresight = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            self._boresight = validate_vector(boresight, "boresight")

    @staticmethod
    def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_km: float) -> np.ndarray:
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        semi_major = EARTH_EQUATORIAL_RADIUS_M
        flattening = 1.0 / WGS84_INVERSE_FLATTENING
        eccentricity_sq = flattening * (2.0 - flattening)
        altitude_m = alt_km * 1000.0
        prime_vertical = semi_major / math.sqrt(
            1.0 - eccentricity_sq * math.sin(lat) ** 2
        )
        return np.array(
            [
                (prime_vertical + altitude_m) * math.cos(lat) * math.cos(lon),
                (prime_vertical + altitude_m) * math.cos(lat) * math.sin(lon),
                (prime_vertical * (1.0 - eccentricity_sq) + altitude_m)
                * math.sin(lat),
            ],
            dtype=np.float64,
        )

    _geodetic_to_ecef = geodetic_to_ecef

    def reference(
        self, state: np.ndarray, epoch_jd: float, runtime: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        state = validate_reference_state(state)
        if not math.isfinite(float(epoch_jd)):
            raise ValueError("epoch_jd must be finite")
        return self.kernel(
            state,
            float(epoch_jd),
            self.target_ecef_m,
            runtime.mu,
            self._boresight,
            self.constrain_roll,
        )


coordinategoal = CoordinateGoal
