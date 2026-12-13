"""Geometry for the forward-motion-compensation tests, in plain NumPy.

Nothing here calls a goal, a propagator or a backend. The orbit is a closed
form circle, the Earth turns about its pole at a constant rate, and the ground
is the WGS84 ellipsoid. The only library input is the Earth orientation at the
reference epoch, which the tests read once and pass in as ``e0``.

Expected forward-motion compensation, from the agreed definition: with ``t_c``
the time of closest approach to the target, the boresight at ``t`` points at
the ground point that the target's along-track position had at the slowed time
``tau = t_c + (t - t_c) / n``. The sub-satellite point moves from its place at
``t_c`` to its place at ``tau`` by a rotation of the Earth-fixed frame; the
same rotation carries the target to the aim point.
"""

import numpy as np

MU = 3.986004418e14
EARTH_RATE = 7.292115e-5
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
EPOCH_JD = 2_461_000.5
ORBIT_RADIUS = 6_878_137.0
INCLINATION = np.deg2rad(51.6)
MEAN_MOTION = np.sqrt(MU / ORBIT_RADIUS**3)


def unit(vector):
    return vector / np.linalg.norm(vector)


def circular_orbit(t):
    """Position and velocity [m, m/s] on a circular orbit, node on inertial +x."""
    angle = MEAN_MOTION * t
    in_plane = np.array([0.0, np.cos(INCLINATION), np.sin(INCLINATION)])
    x_axis = np.array([1.0, 0.0, 0.0])
    position = ORBIT_RADIUS * (np.cos(angle) * x_axis + np.sin(angle) * in_plane)
    velocity = (
        ORBIT_RADIUS
        * MEAN_MOTION
        * (-np.sin(angle) * x_axis + np.cos(angle) * in_plane)
    )
    return position, velocity


def hermite_orbit(times, positions, velocities):
    """Cubic Hermite interpolant of a recorded trajectory, as ``orbit(t)``."""
    times = np.asarray(times, dtype=float)

    def orbit(t):
        i = int(np.clip(np.searchsorted(times, t) - 1, 0, times.size - 2))
        h = times[i + 1] - times[i]
        s = (t - times[i]) / h
        p0, p1 = positions[i], positions[i + 1]
        v0, v1 = velocities[i], velocities[i + 1]
        position = (
            (2 * s**3 - 3 * s**2 + 1) * p0
            + (s**3 - 2 * s**2 + s) * h * v0
            + (-2 * s**3 + 3 * s**2) * p1
            + (s**3 - s**2) * h * v1
        )
        velocity = (
            (6 * s**2 - 6 * s) / h * p0
            + (3 * s**2 - 4 * s + 1) * v0
            + (-6 * s**2 + 6 * s) / h * p1
            + (3 * s**2 - 2 * s) * v1
        )
        return position, velocity

    return orbit


def earth_fixed_to_inertial(t, e0):
    """Earth-fixed to inertial rotation ``t`` seconds after the epoch."""
    c, s = np.cos(EARTH_RATE * t), np.sin(EARTH_RATE * t)
    return e0 @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def surface_radius(direction):
    """Distance from Earth's centre to the ellipsoid along a unit vector."""
    return 1.0 / np.sqrt(
        (direction[0] ** 2 + direction[1] ** 2) / WGS84_A**2
        + direction[2] ** 2 / WGS84_B**2
    )


def sub_point(t, e0, orbit=circular_orbit):
    """Earth-fixed ellipsoid point on the line from Earth's centre to the satellite."""
    position, _ = orbit(t)
    direction = unit(earth_fixed_to_inertial(t, e0).T @ position)
    return surface_radius(direction) * direction


def geodetic_of_surface_point(point):
    """Geodetic latitude and longitude [deg] of a point on the ellipsoid."""
    e2 = WGS84_F * (2.0 - WGS84_F)
    lat = np.arctan2(point[2], (1.0 - e2) * np.hypot(point[0], point[1]))
    return np.rad2deg(lat), np.rad2deg(np.arctan2(point[1], point[0]))


def geodetic_to_earth_fixed(lat_deg, lon_deg):
    """Earth-fixed position [m] of a geodetic coordinate on the ellipsoid."""
    lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    e2 = WGS84_F * (2.0 - WGS84_F)
    prime_vertical = WGS84_A / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    return np.array(
        [
            prime_vertical * np.cos(lat) * np.cos(lon),
            prime_vertical * np.cos(lat) * np.sin(lon),
            prime_vertical * (1.0 - e2) * np.sin(lat),
        ]
    )


def ground_intersection(origin, direction):
    """First point where a ray meets the ellipsoid (Earth-fixed), or ``None``."""
    scale = np.array([1.0 / WGS84_A, 1.0 / WGS84_A, 1.0 / WGS84_B])
    o, d = origin * scale, direction * scale
    a, b, c = d @ d, 2.0 * (o @ d), o @ o - 1.0
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return None
    distance = (-b - np.sqrt(discriminant)) / (2.0 * a)
    if distance < 0.0:
        return None
    return origin + distance * direction


def closest_approach_time(target, e0, orbit=circular_orbit, lo=-300.0, hi=300.0):
    """Time [s] in ``[lo, hi]`` at which the range to the Earth-fixed target is least."""

    def range_rate(t):
        position, velocity = orbit(t)
        rotation = earth_fixed_to_inertial(t, e0)
        target_inertial = rotation @ target
        pole = e0[:, 2]
        target_velocity = EARTH_RATE * np.cross(pole, target_inertial)
        return (position - target_inertial) @ (velocity - target_velocity)

    assert range_rate(lo) < 0.0 < range_rate(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if range_rate(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def rotate(vector, start, end):
    """Apply to ``vector`` the shortest rotation taking unit ``start`` to ``end``."""
    axis = np.cross(start, end)
    sine = np.linalg.norm(axis)
    if sine < 1e-15:
        return vector.copy()
    axis = axis / sine
    angle = np.arctan2(sine, start @ end)
    return (
        vector * np.cos(angle)
        + np.cross(axis, vector) * np.sin(angle)
        + axis * (axis @ vector) * (1.0 - np.cos(angle))
    )


def aim_point(t, level, target, t_closest, e0, orbit=circular_orbit):
    """Earth-fixed ground point the boresight should look at, from the definition."""
    slowed = t_closest + (t - t_closest) / level
    start = unit(sub_point(t_closest, e0, orbit))
    end = unit(sub_point(slowed, e0, orbit))
    direction = unit(rotate(unit(target), start, end))
    height = np.linalg.norm(target) - surface_radius(unit(target))
    return (surface_radius(direction) + height) * direction


def line_of_sight(t, level, target, t_closest, e0, orbit=circular_orbit):
    """Inertial unit vector from the satellite to the aim point."""
    position, _ = orbit(t)
    aim = aim_point(t, level, target, t_closest, e0, orbit)
    return unit(earth_fixed_to_inertial(t, e0) @ aim - position)


def off_nadir_deg(position, direction):
    """Angle [deg] between a direction and the line to Earth's centre."""
    nadir = -unit(position)
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(nadir, direction)), nadir @ direction))


def elevation_deg(position_fixed, point):
    """Elevation [deg] of the satellite above the ellipsoid horizon at a ground point."""
    normal = unit(point / np.array([WGS84_A**2, WGS84_A**2, WGS84_B**2]))
    to_satellite = unit(position_fixed - point)
    return np.rad2deg(np.arcsin(np.clip(normal @ to_satellite, -1.0, 1.0)))


def pointing_dcm(position, velocity, z_axis):
    """Inertial-to-body matrix: +Z on ``z_axis``, +X along the projected velocity."""
    x_axis = unit(velocity - (velocity @ z_axis) * z_axis)
    return np.vstack((x_axis, np.cross(z_axis, x_axis), z_axis))


def dcm_of_quaternion(q):
    """Inertial-to-body matrix of a scalar-first quaternion, ``v_body = q v q*``."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotation_angle(dcm_a, dcm_b):
    """Angle [rad] of the rotation between two attitude matrices."""
    delta = dcm_a @ dcm_b.T
    sine = 0.5 * np.linalg.norm(
        [delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0], delta[1, 0] - delta[0, 1]]
    )
    return float(np.arctan2(sine, 0.5 * (np.trace(delta) - 1.0)))


def body_rate_from_dcms(dcm_minus, dcm, dcm_plus, step):
    """Body rate [rad/s] from attitudes ``step`` seconds either side."""
    skew = -((dcm_plus - dcm_minus) / (2.0 * step)) @ dcm.T
    return 0.5 * np.array(
        [skew[2, 1] - skew[1, 2], skew[0, 2] - skew[2, 0], skew[1, 0] - skew[0, 1]]
    )


def spacecraft_state(position, velocity):
    """Goal input state: identity attitude, zero rate, then position and velocity."""
    return np.concatenate(([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], position, velocity))
