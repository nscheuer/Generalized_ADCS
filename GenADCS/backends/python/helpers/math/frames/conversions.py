"""Self-contained rotations between GCRF, ECEF, Body, LVLH, and TEME.

Matrices map column vectors from source to target. Earth orientation uses a
low-order IAU 1976 precession / four-term nutation model and GMST82, with
optional polar motion (xp, yp in radians). Supply Julian dates on UT1 and TT
scales for Earth-fixed or TEME transforms. This compact model omits higher-order
celestial terms and sub-daily Earth-orientation corrections.

References (full entries in docs/source/contributing/citations.rst):
Precession: Lieske, Lederle, Fricke and Morando, Astron. Astrophys. 58, 1-16,
1977 (IAU 1976). Nutation: leading terms of the 1980 IAU theory, Seidelmann,
Celest. Mech. 27, 79-106, 1982, doi:10.1007/BF01228952. GMST82: Aoki et al.,
Astron. Astrophys. 105, 359-361, 1982. WGS 84 ellipsoid: NIMA TR8350.2, 3rd ed.

LVLH axes are +x radial, +y along-track, +z orbit-normal. Body attitude uses
the scalar-first Hamilton quaternion q_body_from_gcrf.

See docs/source/CONVENTIONS.md.
"""

from typing import TypedDict, cast

import numpy as np
from numba import njit

from GenADCS.backends.shared.earth_constants import (
    EARTH_EQUATORIAL_RADIUS_M,
    EARTH_ROTATION_RATE_RAD_S as EARTH_ROTATION_RATE,
)

from ..rotations.quaternion.conversions import quaternion_to_dcm

_FRAME_NAMES = {"GCRF", "ECEF", "BODY", "LVLH", "TEME"}
_ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)
# Nominal mean angular velocity of the Earth, rad/s: the WGS 84 and GRS80
# defining value (NIMA TR8350.2, eq. 3-6 and Table 3.1; IERS Conventions
# (2010), Table 1.2). It is the rate that gives the velocity of an Earth-fixed
# point in an inertial frame (omega x r). The other WGS 84 rate,
# 7.2921158553e-5 rad/s (TR8350.2 eq. 3-10), is measured in a frame that
# precesses with the equinox and is not used for that.
EARTH_ROTATION_RATE_RAD_S = EARTH_ROTATION_RATE


class FrameContext(TypedDict, total=False):
    jd_ut1: float | None
    jd_tt: float | None
    xp: float
    yp: float
    position_gcrf: np.ndarray | None
    velocity_gcrf: np.ndarray | None
    q_body_from_gcrf: np.ndarray | None


@njit(cache=True, nogil=True)
def _r1(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))


@njit(cache=True, nogil=True)
def _r2(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))


@njit(cache=True, nogil=True)
def _r3(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


@njit(cache=True, nogil=True)
def _precession_gcrf_to_mod(jd_tt: float) -> np.ndarray:
    t = (jd_tt - 2451545.0) / 36525.0
    arcsec = np.pi / (180.0 * 3600.0)
    zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t**3) * arcsec
    z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t**3) * arcsec
    theta = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t**3) * arcsec
    return _r3(z) @ _r2(-theta) @ _r3(zeta)


@njit(cache=True, nogil=True)
def _nutation_4term(jd_tt: float) -> tuple[float, float, float]:
    t = (jd_tt - 2451545.0) / 36525.0
    deg = np.pi / 180.0
    arcsec = np.pi / (180.0 * 3600.0)
    omega = (125.04452 - 1934.136261 * t) * deg
    mean_sun = (280.4665 + 36000.7698 * t) * deg
    mean_moon = (218.3165 + 481267.8813 * t) * deg
    dpsi = (
        -17.20 * np.sin(omega)
        - 1.32 * np.sin(2.0 * mean_sun)
        - 0.23 * np.sin(2.0 * mean_moon)
        + 0.21 * np.sin(2.0 * omega)
    ) * arcsec
    deps = (
        9.20 * np.cos(omega)
        + 0.57 * np.cos(2.0 * mean_sun)
        + 0.10 * np.cos(2.0 * mean_moon)
        - 0.09 * np.cos(2.0 * omega)
    ) * arcsec
    eps = (23.43929111 - 0.013004167 * t - 1.64e-7 * t * t + 5.04e-7 * t**3) * deg
    return dpsi, deps, eps


@njit(cache=True, nogil=True)
def _gcrf_to_teme(jd_tt: float) -> np.ndarray:
    if not np.isfinite(jd_tt):
        raise ValueError("jd_tt must be finite")
    precession = _precession_gcrf_to_mod(jd_tt)
    dpsi, deps, eps = _nutation_4term(jd_tt)
    nutation = _r1(eps + deps) @ _r3(dpsi) @ _r1(-eps)
    # TEME uses the mean equinox with the true equator; remove the equation of
    # equinoxes from the true equator/equinox orientation.
    equation_equinoxes = dpsi * np.cos(eps)
    return _r3(-equation_equinoxes) @ nutation @ precession


@njit(cache=True, nogil=True)
def _gmst82(jd_ut1: float) -> float:
    t = (jd_ut1 - 2451545.0) / 36525.0
    seconds = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t
        + 0.093104 * t * t
        - 6.2e-6 * t**3
    )
    turns = seconds / 86400.0
    turns -= np.floor(turns)
    return turns * (2.0 * np.pi)


@njit(cache=True, nogil=True)
def _teme_to_ecef(jd_ut1: float, xp: float, yp: float) -> np.ndarray:
    if not np.isfinite(jd_ut1):
        raise ValueError("jd_ut1 must be finite")
    if not np.isfinite(xp):
        raise ValueError("xp must be finite")
    if not np.isfinite(yp):
        raise ValueError("yp must be finite")
    # GMST82 is the conventional TEME-to-PEF rotation; polar motion then maps
    # PEF to the terrestrial frame (passive ROT2(-xp) ROT1(-yp), active form).
    return _r2(xp) @ _r1(yp) @ _r3(-_gmst82(jd_ut1))


@njit(cache=True, nogil=True)
def _gcrf_to_ecef(jd_ut1: float, jd_tt: float, xp: float, yp: float) -> np.ndarray:
    return _teme_to_ecef(jd_ut1, xp, yp) @ _gcrf_to_teme(jd_tt)


@njit(cache=True, nogil=True)
def _r1_rate(angle: float, rate: float) -> np.ndarray:
    """Time derivative of ``_r1(angle)`` for ``d(angle)/dt = rate``."""
    c, s = np.cos(angle) * rate, np.sin(angle) * rate
    return np.array(((0.0, 0.0, 0.0), (0.0, -s, -c), (0.0, c, -s)))


@njit(cache=True, nogil=True)
def _r2_rate(angle: float, rate: float) -> np.ndarray:
    """Time derivative of ``_r2(angle)`` for ``d(angle)/dt = rate``."""
    c, s = np.cos(angle) * rate, np.sin(angle) * rate
    return np.array(((-s, 0.0, c), (0.0, 0.0, 0.0), (-c, 0.0, -s)))


@njit(cache=True, nogil=True)
def _r3_rate(angle: float, rate: float) -> np.ndarray:
    """Time derivative of ``_r3(angle)`` for ``d(angle)/dt = rate``."""
    c, s = np.cos(angle) * rate, np.sin(angle) * rate
    return np.array(((-s, -c, 0.0), (c, -s, 0.0), (0.0, 0.0, 0.0)))


@njit(cache=True, nogil=True)
def gcrf_to_ecef_matrix_and_rate(
    jd_ut1: float, jd_tt: float, xp: float, yp: float
) -> tuple[np.ndarray, np.ndarray]:
    """GCRF-to-ECEF matrix and its exact time derivative [1/s].

    Differentiates every time-dependent factor of :func:`_gcrf_to_ecef`:
    the IAU 1976 precession angles, the four-term nutation and the obliquity,
    the equation of the equinoxes and GMST82. Both Julian dates advance at
    one day per day; polar motion is constant.
    """
    century = 36525.0
    t = (jd_tt - 2451545.0) / century
    t_dot = 1.0 / (century * 86400.0)
    arcsec = np.pi / (180.0 * 3600.0)
    deg = np.pi / 180.0
    zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t**3) * arcsec
    zeta_dot = (2306.2181 + 2.0 * 0.30188 * t + 3.0 * 0.017998 * t * t) * arcsec * t_dot
    z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t**3) * arcsec
    z_dot = (2306.2181 + 2.0 * 1.09468 * t + 3.0 * 0.018203 * t * t) * arcsec * t_dot
    theta = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t**3) * arcsec
    theta_dot = (2004.3109 - 2.0 * 0.42665 * t - 3.0 * 0.041833 * t * t) * arcsec * t_dot
    p3z, p2, p3zeta = _r3(z), _r2(-theta), _r3(zeta)
    precession = p3z @ p2 @ p3zeta
    precession_dot = (
        _r3_rate(z, z_dot) @ p2 @ p3zeta
        + p3z @ _r2_rate(-theta, -theta_dot) @ p3zeta
        + p3z @ p2 @ _r3_rate(zeta, zeta_dot)
    )

    omega = (125.04452 - 1934.136261 * t) * deg
    omega_dot = -1934.136261 * deg * t_dot
    mean_sun = (280.4665 + 36000.7698 * t) * deg
    mean_sun_dot = 36000.7698 * deg * t_dot
    mean_moon = (218.3165 + 481267.8813 * t) * deg
    mean_moon_dot = 481267.8813 * deg * t_dot
    dpsi = (
        -17.20 * np.sin(omega)
        - 1.32 * np.sin(2.0 * mean_sun)
        - 0.23 * np.sin(2.0 * mean_moon)
        + 0.21 * np.sin(2.0 * omega)
    ) * arcsec
    dpsi_dot = (
        -17.20 * np.cos(omega) * omega_dot
        - 2.64 * np.cos(2.0 * mean_sun) * mean_sun_dot
        - 0.46 * np.cos(2.0 * mean_moon) * mean_moon_dot
        + 0.42 * np.cos(2.0 * omega) * omega_dot
    ) * arcsec
    deps = (
        9.20 * np.cos(omega)
        + 0.57 * np.cos(2.0 * mean_sun)
        + 0.10 * np.cos(2.0 * mean_moon)
        - 0.09 * np.cos(2.0 * omega)
    ) * arcsec
    deps_dot = (
        -9.20 * np.sin(omega) * omega_dot
        - 1.14 * np.sin(2.0 * mean_sun) * mean_sun_dot
        - 0.20 * np.sin(2.0 * mean_moon) * mean_moon_dot
        + 0.18 * np.sin(2.0 * omega) * omega_dot
    ) * arcsec
    eps = (23.43929111 - 0.013004167 * t - 1.64e-7 * t * t + 5.04e-7 * t**3) * deg
    eps_dot = (-0.013004167 - 2.0 * 1.64e-7 * t + 3.0 * 5.04e-7 * t * t) * deg * t_dot
    n1, n3, n1m = _r1(eps + deps), _r3(dpsi), _r1(-eps)
    nutation = n1 @ n3 @ n1m
    nutation_dot = (
        _r1_rate(eps + deps, eps_dot + deps_dot) @ n3 @ n1m
        + n1 @ _r3_rate(dpsi, dpsi_dot) @ n1m
        + n1 @ n3 @ _r1_rate(-eps, -eps_dot)
    )
    equation_equinoxes = dpsi * np.cos(eps)
    equation_equinoxes_dot = dpsi_dot * np.cos(eps) - dpsi * np.sin(eps) * eps_dot
    equinox = _r3(-equation_equinoxes)
    equinox_dot = _r3_rate(-equation_equinoxes, -equation_equinoxes_dot)
    teme = equinox @ nutation @ precession
    teme_dot = (
        equinox_dot @ nutation @ precession
        + equinox @ nutation_dot @ precession
        + equinox @ nutation @ precession_dot
    )

    t_ut1 = (jd_ut1 - 2451545.0) / century
    gmst = _gmst82(jd_ut1)
    gmst_dot = (
        (
            (876600.0 * 3600.0 + 8640184.812866)
            + 2.0 * 0.093104 * t_ut1
            - 3.0 * 6.2e-6 * t_ut1 * t_ut1
        )
        * (2.0 * np.pi / 86400.0)
        * t_dot
    )
    polar = _r2(xp) @ _r1(yp)
    spin = _r3(-gmst)
    spin_dot = _r3_rate(-gmst, -gmst_dot)
    matrix = polar @ spin @ teme
    rate = polar @ (spin_dot @ teme + spin @ teme_dot)
    return matrix, rate


@njit(cache=True, nogil=True)
def gcrf_to_lvlh_matrix(
    position_gcrf: np.ndarray, velocity_gcrf: np.ndarray
) -> np.ndarray:
    """Return the GCRF-to-LVLH (RSW) rotation. See docs/source/CONVENTIONS.md."""
    r = np.asarray(position_gcrf, dtype=np.float64)
    v = np.asarray(velocity_gcrf, dtype=np.float64)
    if r.shape != (3,) or v.shape != (3,):
        raise ValueError("position_gcrf and velocity_gcrf must be 3-vectors")
    r_norm = np.sqrt(np.dot(r, r))
    h = np.cross(r, v)
    h_norm = np.sqrt(np.dot(h, h))
    if r_norm == 0.0 or h_norm == 0.0:
        raise ValueError("LVLH requires nonzero position and angular momentum")
    x_axis = r / r_norm
    z_axis = h / h_norm
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.sqrt(np.dot(y_axis, y_axis))
    return np.vstack((x_axis, y_axis, z_axis))


def _gcrf_to_frame_matrix(
    frame: str,
    jd_ut1: float | None = None,
    jd_tt: float | None = None,
    xp: float = 0.0,
    yp: float = 0.0,
    position_gcrf: np.ndarray | None = None,
    velocity_gcrf: np.ndarray | None = None,
    q_body_from_gcrf: np.ndarray | None = None,
) -> np.ndarray:
    if frame == "GCRF":
        return np.eye(3)
    if frame == "ECEF" and jd_ut1 is None:
        raise ValueError("jd_ut1 is required for ECEF conversions")
    if frame in ("ECEF", "TEME") and jd_tt is None:
        raise ValueError(f"jd_tt is required for {frame} conversions")
    if frame == "ECEF":
        assert jd_ut1 is not None and jd_tt is not None
        return _gcrf_to_ecef(float(jd_ut1), float(jd_tt), float(xp), float(yp))
    if frame == "TEME":
        assert jd_tt is not None
        return _gcrf_to_teme(float(jd_tt))
    if frame == "LVLH":
        if position_gcrf is None or velocity_gcrf is None:
            raise ValueError(
                "position_gcrf and velocity_gcrf are required for LVLH conversions"
            )
        return gcrf_to_lvlh_matrix(position_gcrf, velocity_gcrf)
    if frame == "BODY":
        if q_body_from_gcrf is None:
            raise ValueError("q_body_from_gcrf is required for body-frame conversions")
        return np.asarray(
            quaternion_to_dcm(np.asarray(q_body_from_gcrf, dtype=np.float64))
        )
    raise ValueError(
        f"unsupported frame {frame!r}; expected one of {sorted(_FRAME_NAMES)}"
    )


def frame_rotation(
    source: str,
    target: str,
    *,
    jd_ut1: float | None = None,
    jd_tt: float | None = None,
    xp: float = 0.0,
    yp: float = 0.0,
    position_gcrf: np.ndarray | None = None,
    velocity_gcrf: np.ndarray | None = None,
    q_body_from_gcrf: np.ndarray | None = None,
) -> np.ndarray:
    """Return a 3x3 source-to-target rotation between supported frames.

    ``jd_ut1`` is required when either frame is ECEF; ``jd_tt`` is required
    when either frame is ECEF or TEME. Polar motion ``xp`` and ``yp`` are in radians. ``position_gcrf`` and
    ``velocity_gcrf`` define LVLH; ``q_body_from_gcrf`` defines Body.
    """
    source = str(source).upper()
    target = str(target).upper()
    if source not in _FRAME_NAMES:
        raise ValueError(f"unsupported source frame {source!r}")
    if target not in _FRAME_NAMES:
        raise ValueError(f"unsupported target frame {target!r}")
    if source == target:
        return np.eye(3)
    if (source, target) in (("TEME", "ECEF"), ("ECEF", "TEME")):
        if jd_ut1 is None or jd_tt is None:
            raise ValueError(f"jd_ut1 and jd_tt are required for {source}/{target} conversions")
        if not np.isfinite(float(jd_tt)):
            raise ValueError("jd_tt must be finite")
        if source == "TEME":
            return teme_to_ecef_matrix(float(jd_ut1), float(xp), float(yp))
        return ecef_to_teme_matrix(float(jd_ut1), float(xp), float(yp))
    r_target_from_gcrf = _gcrf_to_frame_matrix(
        target,
        jd_ut1,
        jd_tt,
        xp,
        yp,
        position_gcrf,
        velocity_gcrf,
        q_body_from_gcrf,
    )
    r_source_from_gcrf = _gcrf_to_frame_matrix(
        source,
        jd_ut1,
        jd_tt,
        xp,
        yp,
        position_gcrf,
        velocity_gcrf,
        q_body_from_gcrf,
    )
    return r_target_from_gcrf @ r_source_from_gcrf.T


def convert_vector(
    vector: np.ndarray, source: str, target: str, **frame_context: FrameContext
) -> np.ndarray:
    """Rotate a finite 3-vector between frames."""
    value = np.asarray(vector, dtype=np.float64)
    if value.shape != (3,) or not np.all(np.isfinite(value)):
        raise ValueError("vector must be a finite 3-vector")
    return frame_rotation(
        source,
        target,
        jd_ut1=cast(float | None, frame_context.get("jd_ut1")),
        jd_tt=cast(float | None, frame_context.get("jd_tt")),
        xp=cast(float, frame_context.get("xp", 0.0)),
        yp=cast(float, frame_context.get("yp", 0.0)),
        position_gcrf=cast(np.ndarray | None, frame_context.get("position_gcrf")),
        velocity_gcrf=cast(np.ndarray | None, frame_context.get("velocity_gcrf")),
        q_body_from_gcrf=cast(np.ndarray | None, frame_context.get("q_body_from_gcrf")),
    ) @ value


@njit(cache=True, nogil=True)
def gcrf_to_ecef_matrix(
    jd_ut1: float, jd_tt: float, xp: float = 0.0, yp: float = 0.0
) -> np.ndarray:
    return _gcrf_to_ecef(float(jd_ut1), float(jd_tt), float(xp), float(yp))


@njit(cache=True, nogil=True)
def gcrf_to_ecef_matrix_rate(
    jd_ut1: float, jd_tt: float, xp: float = 0.0, yp: float = 0.0
) -> np.ndarray:
    """Time derivative [1/s] of :func:`gcrf_to_ecef_matrix`.

    Exact for this Earth-orientation model (precession, nutation, equation of
    the equinoxes and GMST82), with both Julian dates advancing at one day
    per day and constant polar motion. The derivative of
    :func:`ecef_to_gcrf_matrix` is its transpose.
    """
    return gcrf_to_ecef_matrix_and_rate(float(jd_ut1), float(jd_tt), float(xp), float(yp))[1]


@njit(cache=True, nogil=True)
def ecef_to_gcrf_matrix(
    jd_ut1: float, jd_tt: float, xp: float = 0.0, yp: float = 0.0
) -> np.ndarray:
    return gcrf_to_ecef_matrix(jd_ut1, jd_tt, xp, yp).T


def gcrf_to_teme_matrix(jd_tt: float) -> np.ndarray:
    return _gcrf_to_teme(float(jd_tt))


def teme_to_gcrf_matrix(jd_tt: float) -> np.ndarray:
    return gcrf_to_teme_matrix(jd_tt).T


def teme_to_ecef_matrix(
    jd_ut1: float, xp: float = 0.0, yp: float = 0.0
) -> np.ndarray:
    return _teme_to_ecef(float(jd_ut1), float(xp), float(yp))


def ecef_to_teme_matrix(
    jd_ut1: float, xp: float = 0.0, yp: float = 0.0
) -> np.ndarray:
    return teme_to_ecef_matrix(jd_ut1, xp, yp).T


@njit(cache=True, nogil=True)
def ecef_to_geodetic(position_ecef_m: np.ndarray) -> tuple[float, float, float]:
    """Convert ECEF metres to WGS84 geodetic latitude/longitude [deg], altitude [km]."""
    if len(position_ecef_m) != 3:
        raise ValueError("position_ecef_m must have three components")
    x, y, z = position_ecef_m[0], position_ecef_m[1], position_ecef_m[2]
    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
        raise ValueError("position_ecef_m must contain only finite values")
    a = EARTH_EQUATORIAL_RADIUS_M
    e2 = 6.6943799901413165e-3
    p = np.hypot(x, y)
    lon = np.arctan2(y, x)
    if p == 0.0:
        lat = np.pi / 2.0 if z >= 0.0 else -np.pi / 2.0
        altitude = abs(z) - a * np.sqrt(1.0 - e2)
    else:
        lat = np.arctan2(z, p * (1.0 - e2))
        for _ in range(8):
            sin_lat = np.sin(lat)
            prime_vertical_radius = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
            lat = np.arctan2(z + e2 * prime_vertical_radius * sin_lat, p)
        sin_lat = np.sin(lat)
        # Project onto the ellipsoid normal. Dividing by cos(lat) amplifies
        # tiny horizontal residuals from frame rotations near either pole.
        altitude = p * np.cos(lat) + z * sin_lat - a * np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    return np.rad2deg(lat), np.rad2deg(lon), altitude / 1000.0


@njit(cache=True, nogil=True)
def gcrf_position_to_geodetic(
    position_gcrf_m: np.ndarray,
    jd_ut1: float,
    jd_tt: float,
    xp: float = 0.0,
    yp: float = 0.0,
) -> tuple[float, float, float]:
    """Convert GCRF position [m] to WGS84 geodetic lat/lon [deg], altitude [km]."""
    position_ecef = gcrf_to_ecef_matrix(jd_ut1, jd_tt, xp, yp) @ position_gcrf_m
    return ecef_to_geodetic(position_ecef)
