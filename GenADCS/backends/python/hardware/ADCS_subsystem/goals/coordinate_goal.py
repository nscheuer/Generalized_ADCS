"""Geodetic coordinate pointing goal."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.frames.conversions import (
    EARTH_ROTATION_RATE_RAD_S,
    gcrf_to_ecef_matrix_and_rate,
    ecef_to_gcrf_matrix,
)
from GenADCS.backends.python.helpers.math.kepler import keplerian_step
from GenADCS.backends.shared import _runtime_spec as layout
from GenADCS.backends.shared.earth_constants import (
    EARTH_EQUATORIAL_RADIUS_M,
    WGS84_INVERSE_FLATTENING,
)
from GenADCS.backends.shared.renamed import accept_alt

from ._orbital_kernels import frame_reference, pointing_reference, unit_rate
from .goal import Goal, validate_reference_state, validate_vector

# Forward-motion compensation (CoordinateFMCGoal).
# Earth rotation rate relative to inertial space [rad/s], as in the atmosphere model.
_EARTH_RATE = EARTH_ROTATION_RATE_RAD_S
_WGS84_A = EARTH_EQUATORIAL_RADIUS_M  # WGS84 semi-major axis [m]
_WGS84_B = EARTH_EQUATORIAL_RADIUS_M * (1.0 - 1.0 / WGS84_INVERSE_FLATTENING)  # semi-minor [m]
_FMC_MIN_SIN_ELEVATION = math.sin(math.radians(1.0))  # limb margin: 1 deg
_FMC_NEWTON_ITERATIONS = 20
_FMC_NEWTON_TOLERANCE_S = 1e-9


@njit(cache=True, nogil=True)
def _rotate_about_z(vector: np.ndarray, angle: float) -> np.ndarray:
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
def _wgs84_metric(vector: np.ndarray) -> np.ndarray:
    """Multiply by D = diag(1, 1, a²/b²) for the WGS84 quadric."""
    return np.array([vector[0], vector[1], vector[2] * (_WGS84_A / _WGS84_B)**2])


@njit(cache=True)
def _ground_kinematics(r: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
def _fmc_aim(
    position: np.ndarray,
    velocity: np.ndarray,
    aim_unit: np.ndarray,
    aim_unit_dot: np.ndarray,
    height_m: float,
) -> tuple[bool, np.ndarray, np.ndarray, float, float]:
    """Convert a moving Earth-fixed aim direction into a sightline and its inertial rate."""
    earth_rate = np.array([0.0, 0.0, _EARTH_RATE])
    # Add geodetic height along the local vertical at the new surface point.
    gradient = _wgs84_metric(aim_unit)
    gradient_dot = _wgs84_metric(aim_unit_dot)
    quadric = np.dot(aim_unit, gradient)
    radius = _WGS84_A / math.sqrt(quadric)
    radius_dot = -radius * np.dot(aim_unit_dot, gradient) / quadric
    normal, normal_dot = unit_rate(gradient, gradient_dot)
    aim = radius * aim_unit + height_m * normal
    aim_dot = radius_dot * aim_unit + radius * aim_unit_dot + height_m * normal_dot

    # Line of sight, off-nadir angle and elevation at the aim point. The
    #    spacecraft moves at v - w x r in Earth-fixed axes, and the Earth-fixed
    #    line of sight turns with the Earth in the inertial frame.
    relative = aim - position
    distance = np.linalg.norm(relative)
    if distance == 0.0:
        return False, np.zeros(3), np.zeros(3), 0.0, 0.0
    position_radius = np.linalg.norm(position)
    cos_off_nadir = -np.dot(relative, position) / (distance * position_radius)
    sin_elevation = -np.dot(relative, normal) / distance
    line_of_sight, fixed_rate = unit_rate(
        relative, aim_dot - velocity + np.cross(earth_rate, position)
    )
    rate = fixed_rate + np.cross(earth_rate, line_of_sight)
    return True, line_of_sight, rate, cos_off_nadir, sin_elevation


@njit(cache=True)
def _fmc_line_of_sight(
    position: np.ndarray,
    velocity: np.ndarray,
    target_ground: np.ndarray,
    height_m: float,
    mu: float,
    fmc_level: float,
    offset_guess: float,
) -> tuple[bool, np.ndarray, np.ndarray, float, float]:
    """Forward-motion-compensation line of sight and its rate for one state.

    ``position`` and ``velocity`` are in an inertial frame whose axes coincide
    with the Earth-fixed axes now; an Earth-fixed vector ``p`` sits at
    ``Rz(rate * s) p`` after ``s`` seconds. The orbit is moved to other times
    with a two-body Kepler step.

    Returns ``(valid, line_of_sight, line_of_sight_rate, cos_off_nadir,
    sin_elevation)``. ``sin_elevation`` is the sine of the spacecraft's
    elevation above the local horizontal at the aim point.

    The rate is the exact time derivative along the two-body orbit. The
    closest-approach time ``t_c`` solves ``F(x(t), t_c) = 0`` on the Kepler
    flow, which is invariant under the flow, so by the implicit-function
    theorem ``d(t_c - t)/dt = -1``: ``t_c`` and the closest-approach
    sub-point stay fixed and only the slowed time ``t_c + (t - t_c) / n``
    moves, at ``1 / n``.
    """
    line_of_sight = np.zeros(3)
    rate = np.zeros(3)
    # A circular equatorial track has constant longitude drift. Work in
    # relative longitude so two very long arcs never have to cancel.
    radius = np.linalg.norm(position)
    tol = 32.0 * np.finfo(np.float64).eps
    if abs(position[2]) <= tol * radius:
        motion = math.copysign(math.sqrt(mu / radius**3), np.cross(position, velocity)[2])
        circular = motion * np.array([-position[1], position[0], 0.0])
        if np.linalg.norm(velocity - circular) <= tol * abs(motion) * radius:
            drift = motion - _EARTH_RATE
            if abs(drift) <= tol * _EARTH_RATE:
                # A stationary ground track has no unique closest pass.
                return False, line_of_sight, rate, 0.0, 0.0
            phase = math.atan2(
                target_ground[0] * position[1] - target_ground[1] * position[0],
                target_ground[0] * position[0] + target_ground[1] * position[1],
            )
            aim = _rotate_about_z(target_ground / np.linalg.norm(target_ground), phase / fmc_level)
            aim_dot = (drift / fmc_level) * np.array([-aim[1], aim[0], 0.0])
            return _fmc_aim(position, velocity, aim, aim_dot, height_m)

    # 1. Newton on the squared chord between two WGS84 surface points.
    offset = offset_guess
    converged = False
    for i in range(_FMC_NEWTON_ITERATIONS):
        closest_position, closest_velocity = keplerian_step(
            position, velocity, mu, offset
        )
        target = _rotate_about_z(target_ground, _EARTH_RATE * offset)
        target_velocity = np.array(
            [-_EARTH_RATE * target[1], _EARTH_RATE * target[0], 0.0]
        )
        target_acceleration = np.array(
            [-_EARTH_RATE * target_velocity[1], _EARTH_RATE * target_velocity[0], 0.0]
        )
        ground, ground_rate, acceleration = _ground_kinematics(closest_position, closest_velocity)
        separation = ground - target
        separation_rate = ground_rate - target_velocity
        slope = np.dot(separation_rate, separation_rate) + np.dot(
            separation, acceleration - target_acceleration
        )
        if not slope > 0.0:
            return False, line_of_sight, rate, 0.0, 0.0
        change = np.dot(separation, separation_rate) / slope
        # Near the horizon Newton can overshoot the pass into negative
        # curvature. Limit the local Earth-fixed ground arc to a quarter turn.
        fixed_velocity = ground_rate - _EARTH_RATE * np.array([-ground[1], ground[0], 0.0])
        speed = np.linalg.norm(fixed_velocity)
        arc = 0.5 * math.pi * np.linalg.norm(ground)
        if abs(change) * speed > arc:
            change = math.copysign(arc / speed, change)
        offset -= change
        if abs(change) <= _FMC_NEWTON_TOLERANCE_S:
            converged = True
            break
        if i == _FMC_NEWTON_ITERATIONS - 1 and speed > 0.0:
            # Near synchronous motion two large phase advances nearly cancel.
            # Accept only a ground correction within a few rounding units of
            # the inertial arc, capped at 1 ns of inertial ground motion.
            rounding = 8.0 * np.finfo(np.float64).eps * abs(offset)
            tolerance = min(rounding, _FMC_NEWTON_TOLERANCE_S)
            converged = abs(change) * speed <= tolerance * np.linalg.norm(ground_rate)
    if not converged:
        return False, line_of_sight, rate, 0.0, 0.0

    # 2. Earth-fixed sub-satellite directions at closest approach and at the
    #    slowed time tau = t_c + (t - t_c) / n, i.e. (1 - 1/n) of the way from
    #    now to closest approach. The slowed sub-point moves at 1/n of the
    #    Earth-fixed ground rate there.
    closest_position, _ = keplerian_step(position, velocity, mu, offset)
    sub_closest = _rotate_about_z(closest_position, -_EARTH_RATE * offset)
    sub_closest /= np.linalg.norm(sub_closest)
    slowed_offset = offset * (1.0 - 1.0 / fmc_level)
    slowed_position, slowed_velocity = keplerian_step(
        position, velocity, mu, slowed_offset
    )
    earth_rate = np.array([0.0, 0.0, _EARTH_RATE])
    sub_slowed, sub_slowed_dot = unit_rate(
        _rotate_about_z(slowed_position, -_EARTH_RATE * slowed_offset),
        _rotate_about_z(
            slowed_velocity - np.cross(earth_rate, slowed_position),
            -_EARTH_RATE * slowed_offset,
        )
        / fmc_level,
    )

    # 3. Carry the target along the ground track by the rotation that takes the
    #    closest-approach sub-point to the slowed sub-point.
    target_unit = target_ground / np.linalg.norm(target_ground)
    axis = np.cross(sub_closest, sub_slowed)
    axis_dot = np.cross(sub_closest, sub_slowed_dot)
    cos_arc = np.dot(sub_closest, sub_slowed)
    cos_arc_dot = np.dot(sub_closest, sub_slowed_dot)
    along = np.dot(axis, target_unit) / (1.0 + cos_arc)
    along_dot = (np.dot(axis_dot, target_unit) - along * cos_arc_dot) / (1.0 + cos_arc)
    aim_unit, aim_unit_dot = unit_rate(
        cos_arc * target_unit + np.cross(axis, target_unit) + axis * along,
        cos_arc_dot * target_unit
        + np.cross(axis_dot, target_unit)
        + axis_dot * along
        + axis * along_dot,
    )
    return _fmc_aim(position, velocity, aim_unit, aim_unit_dot, height_m)


@njit(cache=True, nogil=True)
def _coordinate_reference(
    state: np.ndarray,
    epoch_jd: float,
    target_ecef: np.ndarray,
    mu: float,
    boresight: np.ndarray,
    constrain_roll: bool,
):
    """Return the reference attitude and feed-forward body rate.

    The body +Z axis points from the spacecraft to the target. When
    ``constrain_roll`` is True, body +X follows projected velocity to resolve
    roll and the rate is the exact rate of that frame. A boresight other than
    +Z rotates that frame by the minimal rotation taking +Z to the boresight,
    as the orbit-relative goals do. When False, roll is free as in
    :func:`pointing_reference`, with the exact line-of-sight rate.

    The line-of-sight rate differentiates the target position through the
    complete Earth-orientation matrix (GMST, precession, nutation) and the
    spacecraft along its two-body orbit.
    """
    position = state[layout.POSITION]
    velocity = state[layout.VELOCITY]
    radius = np.linalg.norm(position)
    if radius == 0.0:
        raise ValueError("coordinate goal is undefined at zero position")
    rotation, rotation_rate = gcrf_to_ecef_matrix_and_rate(epoch_jd, epoch_jd, 0.0, 0.0)
    relative = rotation.T @ target_ecef - position
    if np.linalg.norm(relative) == 0.0:
        raise ValueError("spacecraft position coincides with coordinate target")
    z_axis, z_dot = unit_rate(relative, rotation_rate.T @ target_ecef - velocity)
    if not constrain_roll:
        # Free roll uses no roll axis.
        unused = np.zeros(3)
        return pointing_reference(state, z_axis, z_dot, unused, unused, boresight, False)

    x_raw = velocity.copy()
    x_dot_raw = -mu * position / radius**3
    if np.linalg.norm(x_raw - np.dot(x_raw, z_axis) * z_axis) < 1e-12:
        x_raw, x_dot_raw = unit_rate(position, velocity)
        if np.linalg.norm(x_raw - np.dot(x_raw, z_axis) * z_axis) < 1e-12:
            raise ValueError("coordinate goal roll reference is degenerate")
    return frame_reference(z_axis, z_dot, x_raw, x_dot_raw, boresight)


@njit(cache=True, nogil=True)
def _coordinate_fmc_rate(
    state: np.ndarray,
    epoch_jd: float,
    target_ground: np.ndarray,
    mu: float,
    fmc_level: float,
    max_off_nadir_rad: float,
    height_m: float,
    constrain_roll: bool,
):
    """Return attitude/rate for forward-motion compensation over a target.

    With ``t_c`` the time of closest approach to the target, the boresight
    points at the ground point that the target's along-track position had at
    the slowed time ``t_c + (t - t_c) / fmc_level``, so the footprint follows
    the ground track at ``1 / fmc_level`` of the ground speed and crosses the
    target at ``t_c``. Outside the pass window the reference is nadir
    pointing. The rate is the exact rate of the same frame along the two-body
    orbit (see :func:`_fmc_line_of_sight`). When ``constrain_roll`` is False,
    roll is free as in :func:`pointing_reference` and the rate is that of the
    line of sight alone.
    """
    position_gcrf = state[layout.POSITION]
    velocity_gcrf = state[layout.VELOCITY]
    if np.linalg.norm(position_gcrf) == 0.0:
        raise ValueError("coordinate FMC goal is undefined at zero position")
    # Work in the inertial frame that coincides with the Earth-fixed frame now.
    frame_to_gcrf = np.ascontiguousarray(ecef_to_gcrf_matrix(epoch_jd, epoch_jd))
    gcrf_to_frame = np.ascontiguousarray(frame_to_gcrf.T)
    position = gcrf_to_frame @ np.ascontiguousarray(position_gcrf)
    velocity = gcrf_to_frame @ np.ascontiguousarray(velocity_gcrf)

    in_pass = False
    z_axis = np.zeros(3)
    z_dot = np.zeros(3)
    # Use the WGS84 tangent plane at the specified target.
    up = _wgs84_metric(target_ground)
    if np.dot(position - target_ground, up) >= height_m * np.linalg.norm(up):
        valid, z_axis, z_dot, cos_off_nadir, sin_elevation = _fmc_line_of_sight(
            position, velocity, target_ground, height_m, mu, fmc_level, 0.0
        )
        in_pass = (
            valid
            and cos_off_nadir >= math.cos(max_off_nadir_rad)
            and sin_elevation >= _FMC_MIN_SIN_ELEVATION
        )
    if not in_pass:
        z_axis, z_dot = unit_rate(-position, -velocity)

    z_gcrf = frame_to_gcrf @ np.ascontiguousarray(z_axis)
    z_dot_gcrf = frame_to_gcrf @ np.ascontiguousarray(z_dot)
    if not constrain_roll:
        # Free roll uses no roll axis.
        unused = np.zeros(3)
        return pointing_reference(
            state, z_gcrf, z_dot_gcrf, unused, unused, np.array([0.0, 0.0, 1.0]), False
        )

    x_raw = np.ascontiguousarray(velocity_gcrf).copy()
    radius = np.linalg.norm(position_gcrf)
    x_dot_raw = -mu * np.ascontiguousarray(position_gcrf) / radius**3
    if np.linalg.norm(x_raw - np.dot(x_raw, z_gcrf) * z_gcrf) < 1e-12:
        x_raw, x_dot_raw = unit_rate(
            np.ascontiguousarray(position_gcrf), np.ascontiguousarray(velocity_gcrf)
        )
        if np.linalg.norm(x_raw - np.dot(x_raw, z_gcrf) * z_gcrf) < 1e-12:
            raise ValueError("coordinate FMC roll reference is degenerate")
    return frame_reference(z_gcrf, z_dot_gcrf, x_raw, x_dot_raw, np.array([0.0, 0.0, 1.0]))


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
        Altitude above the WGS84 ellipsoid in kilometers, the unit the
        geodetic helpers return. Positions elsewhere are in metres.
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
