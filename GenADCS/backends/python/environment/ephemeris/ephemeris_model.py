"""Shared Numba SPK evaluation kernels and ephemeris model interface."""

import numpy as np
from numba import njit

BODY_SUN = 0
BODY_EARTH = 1
BODY_MOON = 2
# Nominal solar radius of IAU 2015 Resolution B3 (text: arXiv:1510.07674):
# 6.957e8 m. Every eclipse and Sun-visibility test of this
# backend uses this one value.
SUN_RADIUS_M = 695_700_000.0
_SECONDS_PER_DAY = 86400.0
_J2000 = 2451545.0
_EARTH_TARGET = 399
_TABLE_TARGETS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 301, 10, 399], dtype=np.int64)


@njit(cache=True, nogil=True)
def _segment_state(
    target: int,
    et: float,
    segments: np.ndarray,
    times: np.ndarray,
    data: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Evaluate an SPK type 2/3 segment; output is km and km/s."""
    selected = -1
    for i in range(segments.shape[0]):
        if segments[i, 0] == target and times[i, 0] <= et <= times[i, 1]:
            selected = i
    if selected < 0:
        raise ValueError("no SPK segment covers the requested target and epoch")

    offset = segments[selected, 3]
    trailer = offset + segments[selected, 4] - 4
    segment_type = segments[selected, 2]
    initial = data[trailer]
    interval_length = data[trailer + 1]
    record_size = int(data[trailer + 2])
    record_count = int(data[trailer + 3])
    record = int((et - initial) / interval_length)
    if record >= record_count:
        record = record_count - 1
    record = max(record, 0)
    base = offset + record * record_size
    midpoint = data[base]
    radius = data[base + 1]
    x = (et - midpoint) / radius

    if segment_type == 2:
        ncf = (record_size - 2) // 3
    else:
        ncf = (record_size - 2) // 6
    position = np.zeros(3, dtype=np.float64)
    velocity = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        p_offset = base + 2 + axis * ncf
        v_offset = base + 2 + (axis + 3) * ncf if segment_type == 3 else -1
        t0 = 1.0
        t1 = x
        d0 = 0.0
        d1 = 1.0
        position[axis] = data[p_offset]
        if ncf > 1:
            position[axis] += data[p_offset + 1] * x
            if segment_type == 3:
                velocity[axis] = data[v_offset] + data[v_offset + 1] * x
        for k in range(2, ncf):
            t2 = 2.0 * x * t1 - t0
            d2 = 2.0 * t1 + 2.0 * x * d1 - d0
            position[axis] += data[p_offset + k] * t2
            if segment_type == 3:
                velocity[axis] += data[v_offset + k] * t2
            t0, t1 = t1, t2
            d0, d1 = d1, d2
        if segment_type == 2:
            velocity[axis] = data[p_offset + 1] if ncf == 1 else 0.0
            if ncf > 1:
                # derivative of the position polynomial, evaluated by recurrence
                t0 = 1.0
                t1 = x
                d0 = 0.0
                d1 = 1.0
                velocity[axis] = data[p_offset + 1]
                for k in range(2, ncf):
                    t2 = 2.0 * x * t1 - t0
                    d2 = 2.0 * t1 + 2.0 * x * d1 - d0
                    velocity[axis] += data[p_offset + k] * d2
                    t0, t1 = t1, t2
                    d0, d1 = d1, d2
            velocity[axis] *= 1.0 / radius
    return position, velocity, segments[selected, 1]


@njit(cache=True, nogil=True)
def _barycentric_state(
    target: int, et: float, segments: np.ndarray, times: np.ndarray, data: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    pos = np.zeros(3, dtype=np.float64)
    vel = np.zeros(3, dtype=np.float64)
    node = target
    for _ in range(8):
        if node == 0:
            return pos, vel
        rel_pos, rel_vel, center = _segment_state(node, et, segments, times, data)
        pos += rel_pos
        vel += rel_vel
        node = center
    raise ValueError("SPK center chain is too deep")


@njit(cache=True, nogil=True)
def planetary_position(
    body_index: int,
    epoch_jd: float,
    segments: np.ndarray,
    times: np.ndarray,
    data: np.ndarray,
) -> np.ndarray:
    """Earth-centered position [km] for a DE421 table body index (0-11)."""
    if body_index < 0 or body_index >= _TABLE_TARGETS.size:
        raise ValueError("body_index must be in the DE421 body range 0..11")
    et = (epoch_jd - _J2000) * _SECONDS_PER_DAY
    target = _TABLE_TARGETS[body_index]
    if target == _EARTH_TARGET:
        return np.zeros(3, dtype=np.float64)
    target_pos, _ = _barycentric_state(target, et, segments, times, data)
    earth_pos, _ = _barycentric_state(_EARTH_TARGET, et, segments, times, data)
    return target_pos - earth_pos


@njit(cache=True, nogil=True)
def planetary_velocity(
    body_index: int,
    epoch_jd: float,
    segments: np.ndarray,
    times: np.ndarray,
    data: np.ndarray,
) -> np.ndarray:
    """Earth-centered velocity [km/s] for a DE421 table body index (0-11)."""
    if body_index < 0 or body_index >= _TABLE_TARGETS.size:
        raise ValueError("body_index must be in the DE421 body range 0..11")
    et = (epoch_jd - _J2000) * _SECONDS_PER_DAY
    target = _TABLE_TARGETS[body_index]
    if target == _EARTH_TARGET:
        return np.zeros(3, dtype=np.float64)
    _, target_vel = _barycentric_state(target, et, segments, times, data)
    _, earth_vel = _barycentric_state(_EARTH_TARGET, et, segments, times, data)
    return target_vel - earth_vel


@njit(cache=True, nogil=True)
def planetary_state(
    body_index: int,
    epoch_jd: float,
    segments: np.ndarray,
    times: np.ndarray,
    data: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Earth-centered position and velocity from one SPK traversal [km, km/s]."""
    if body_index < 0 or body_index >= _TABLE_TARGETS.size:
        raise ValueError("body_index must be in the DE421 body range 0..11")
    target = _TABLE_TARGETS[body_index]
    if target == _EARTH_TARGET:
        return np.zeros(3), np.zeros(3)
    et = (epoch_jd - _J2000) * _SECONDS_PER_DAY
    target_pos, target_vel = _barycentric_state(target, et, segments, times, data)
    earth_pos, earth_vel = _barycentric_state(_EARTH_TARGET, et, segments, times, data)
    return target_pos - earth_pos, target_vel - earth_vel


@njit(cache=True, nogil=True)
def ephemeris_position(
    body_id: int,
    epoch_jd: float,
    segments: np.ndarray,
    times: np.ndarray,
    data: np.ndarray,
) -> np.ndarray:
    """Earth-centered DE421 position [km]; epoch is TDB Julian date."""
    if body_id == BODY_EARTH:
        return np.zeros(3, dtype=np.float64)
    if body_id == BODY_SUN:
        index = 10
    elif body_id == BODY_MOON:
        index = 9
    else:
        raise ValueError("body_id must be BODY_SUN, BODY_EARTH, or BODY_MOON")
    return planetary_position(index, epoch_jd, segments, times, data)


@njit(cache=True, nogil=True)
def ephemeris_velocity(
    body_id: int,
    epoch_jd: float,
    segments: np.ndarray,
    times: np.ndarray,
    data: np.ndarray,
) -> np.ndarray:
    """Earth-centered DE421 velocity [km/s]; epoch is TDB Julian date."""
    if body_id == BODY_EARTH:
        return np.zeros(3, dtype=np.float64)
    if body_id == BODY_SUN:
        index = 10
    elif body_id == BODY_MOON:
        index = 9
    else:
        raise ValueError("body_id must be BODY_SUN, BODY_EARTH, or BODY_MOON")
    return planetary_velocity(index, epoch_jd, segments, times, data)


@njit(cache=True, nogil=True)
def _segment_area(theta: float) -> float:
    """Area cut from a unit disc by a chord subtending 2 * theta."""
    # The direct expression loses its cubic leading term near tangency.
    if theta < 0.01:
        t2 = theta * theta
        return theta * t2 * (2.0 / 3.0 + t2 * (-2.0 / 15.0 + t2 * (4.0 / 315.0)))
    return theta - 0.5 * np.sin(2.0 * theta)


@njit(cache=True, nogil=True)
def eclipse_state(
    spacecraft_position_m: np.ndarray,
    sun_position_m: np.ndarray,
    occulting_body_radius_m: float,
    sun_radius_m: float,
) -> tuple[float, bool, bool]:
    # Conical umbra/penumbra model with the Sun and the occulting body as spheres:
    # Montenbruck and Gill, "Satellite Orbits", Springer, 2000, ch. 3,
    # doi:10.1007/978-3-642-58351-3. See docs/source/contributing/citations.rst.
    spacecraft_to_sun = sun_position_m - spacecraft_position_m
    spacecraft_to_body = -spacecraft_position_m
    sun_distance = np.sqrt(np.dot(spacecraft_to_sun, spacecraft_to_sun))
    body_distance = np.sqrt(np.dot(spacecraft_to_body, spacecraft_to_body))
    if sun_distance <= sun_radius_m or body_distance <= occulting_body_radius_m:
        return 0.0, True, False
    sun_angle = np.arcsin(min(1.0, sun_radius_m / sun_distance))
    body_angle = np.arcsin(min(1.0, occulting_body_radius_m / body_distance))
    # atan2 also resolves nearly coincident disc centres. Use scalars to
    # keep the cross product allocation-free inside the propagation loop.
    sx, sy, sz = spacecraft_to_sun
    bx, by, bz = spacecraft_to_body
    x, y, z = sy * bz - sz * by, sz * bx - sx * bz, sx * by - sy * bx
    separation = np.arctan2(
        np.sqrt(x * x + y * y + z * z), np.dot(spacecraft_to_sun, spacecraft_to_body)
    )
    outer = body_angle + sun_angle
    difference = body_angle - sun_angle
    # Allow a few rounding errors in the three angles at exact contact.
    roundoff = 8.0 * np.finfo(np.float64).eps
    if separation >= outer - roundoff:
        return 1.0, False, False
    if separation <= abs(difference) + roundoff:
        # Equal apparent radii at conjunction give totality.
        if difference >= -roundoff * outer:
            return 0.0, True, False
        return min(1.0, -difference * outer / (sun_angle * sun_angle)), False, True

    # The two disc centres and a chord endpoint form a triangle. Its
    # half-angle formulas retain the small gaps to both contacts.
    gap = outer - separation
    span = outer + separation
    left = separation - difference
    right = separation + difference
    sun_numerator = np.sqrt(right * gap)
    sun_denominator = np.sqrt(left * span)
    body_arc = 2.0 * np.arctan2(np.sqrt(left * gap), np.sqrt(right * span))
    ratio = body_angle / sun_angle
    body_area = ratio * ratio * _segment_area(body_arc)
    # Near totality use the visible solar segment directly, so a small
    # crescent is never obtained by subtracting two nearly equal discs.
    if sun_numerator > sun_denominator:
        visible_arc = 2.0 * np.arctan2(sun_denominator, sun_numerator)
        illumination = (_segment_area(visible_arc) - body_area) / np.pi
    else:
        covered_arc = 2.0 * np.arctan2(sun_numerator, sun_denominator)
        illumination = 1.0 - (_segment_area(covered_arc) + body_area) / np.pi
    return min(1.0, max(0.0, illumination)), False, True


class EphemerisModel:
    """Base class for models backed by parsed SPK segments."""

    def __init__(
        self, segments: np.ndarray, times: np.ndarray, data: np.ndarray
    ) -> None:
        self._segments = np.ascontiguousarray(segments, dtype=np.int64)
        self._times = np.ascontiguousarray(times, dtype=np.float64)
        self._data = np.ascontiguousarray(data, dtype=np.float64)

    @property
    def segments(self) -> np.ndarray:
        """Parsed SPK segment metadata for numerical consumers."""
        return self._segments

    @property
    def times(self) -> np.ndarray:
        """Parsed SPK time bounds for numerical consumers."""
        return self._times

    @property
    def data(self) -> np.ndarray:
        """Parsed SPK coefficients for numerical consumers."""
        return self._data

    def position(self, body_id: int, epoch_jd: float) -> np.ndarray:
        return ephemeris_position(
            int(body_id), float(epoch_jd), self._segments, self._times, self._data
        )

    def velocity(self, body_id: int, epoch_jd: float) -> np.ndarray:
        return ephemeris_velocity(
            int(body_id), float(epoch_jd), self._segments, self._times, self._data
        )

    @staticmethod
    def eclipse_state(
        spacecraft_position_m: np.ndarray,
        sun_position_m: np.ndarray,
        occulting_body_radius_m: float,
        sun_radius_m: float,
    ) -> tuple[float, bool, bool]:
        return eclipse_state(
            spacecraft_position_m, sun_position_m, occulting_body_radius_m, sun_radius_m
        )
