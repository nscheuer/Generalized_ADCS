"""Native internal geomagnetic field kernels. Input is GCRF metres and UTC JD."""

from functools import lru_cache
from os import PathLike

import numpy as np
from numba import njit

from ...helpers.math.frames.conversions import gcrf_to_ecef_matrix_and_rate, gcrf_to_ecef_matrix
from ...helpers.math.time.conversions import utc_jd_to_tt_jd
from ._spherical_harmonics import (
    POLAR_SIN_SQUARED,
    polar_field_and_rate,
    eval_one,
    eval_one_with_rate,
    schmidt_table,
)


@lru_cache(maxsize=4)
def read_shc(
    path: str | PathLike[str], nmin: int, nmax: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read an SHC file and fold Schmidt factors into its coefficients."""
    with open(path, encoding="ascii") as source:
        lines = (
            line
            for line in source
            if line.strip() and not line.lstrip().startswith("#")
        )
        low, high, count, _, _ = map(int, next(lines).split()[:5])
        if (low, high) != (nmin, nmax):
            raise ValueError(f"Unexpected harmonic degrees in {path}")
        times = np.fromstring(next(lines), sep=" ")
        if len(times) != count or np.any(np.diff(times) <= 0):
            raise ValueError(f"Invalid SHC epochs in {path}")
        g = np.zeros((count, nmax + 1, nmax + 1))
        h = np.zeros_like(g)
        seen: set[tuple[int, int]] = set()
        for line in lines:
            values = np.fromstring(line, sep=" ")
            if len(values) != count + 2:
                raise ValueError(f"Malformed SHC row in {path}")
            n, signed_m = int(values[0]), int(values[1])
            if n < nmin or n > nmax or abs(signed_m) > n or (n, signed_m) in seen:
                raise ValueError(f"Invalid SHC coefficient in {path}")
            seen.add((n, signed_m))
            if signed_m >= 0:
                g[:, n, signed_m] = values[2:]
            else:
                h[:, n, -signed_m] = values[2:]
        if len(seen) != (nmax + 1) ** 2 - nmin**2:
            raise ValueError(f"Incomplete SHC file: {path}")
    scale = schmidt_table(nmax)
    return times, np.ascontiguousarray(g * scale), np.ascontiguousarray(h * scale)


@njit(cache=True, nogil=True)
def _check_field_inputs(position_inertial_m: np.ndarray, epoch_jd: float) -> None:
    if position_inertial_m.ndim != 1 or position_inertial_m.size != 3:
        raise ValueError("position must have shape (3,)")
    if not (
        np.isfinite(position_inertial_m[0])
        and np.isfinite(position_inertial_m[1])
        and np.isfinite(position_inertial_m[2])
    ):
        raise ValueError("position must be finite")
    if not np.isfinite(epoch_jd):
        raise ValueError("position and epoch must be finite")


@njit(cache=True, nogil=True)
def magnetic_field_inertial_tesla(
    position_inertial_m: np.ndarray,
    epoch_jd: float,
    g: np.ndarray,
    h: np.ndarray,
    nmax: int,
) -> np.ndarray:
    """Evaluate Schmidt normalized internal Gauss coefficients in GCRF [T].

    ``g`` and ``h`` are 2-D arrays indexed ``[n, m]`` with at least
    ``nmax + 1`` rows and columns. Raises ``ValueError`` for a negative
    ``nmax``, a position with shape other than ``(3,)``, non-finite position
    or epoch, or coefficient arrays that are too small for ``nmax``.
    """
    if nmax < 0:
        raise ValueError("nmax must be nonnegative")
    # Numba needs this guard here to skip typing the matrix product for invalid ranks.
    if position_inertial_m.ndim != 1 or position_inertial_m.size != 3:
        raise ValueError("position must have shape (3,)")
    _check_field_inputs(position_inertial_m, epoch_jd)
    if (
        g.shape[0] <= nmax
        or g.shape[1] <= nmax
        or h.shape[0] <= nmax
        or h.shape[1] <= nmax
    ):
        raise ValueError("coefficient arrays are too small")
    return _field_kernel(position_inertial_m, epoch_jd, g, h, nmax)


@njit(cache=True, nogil=True)
def _field_kernel(
    position_inertial_m: np.ndarray,
    epoch_jd: float,
    g: np.ndarray,
    h: np.ndarray,
    nmax: int,
) -> np.ndarray:
    """Unchecked field evaluation for the model kernels.

    The bundled models (IGRF14, WMM, CHAOS8) build coefficient arrays of the
    right size when they are constructed, so their per-step calls skip the
    input checks of ``magnetic_field_inertial_tesla``.
    """
    jd_tt = utc_jd_to_tt_jd(epoch_jd) if epoch_jd >= 2441317.5 else epoch_jd
    rotation = gcrf_to_ecef_matrix(epoch_jd, jd_tt)
    fixed = rotation @ position_inertial_m
    radius = np.sqrt(np.dot(fixed, fixed))
    if radius <= 0.0:
        raise ValueError("position must have positive radius")
    if fixed[0] ** 2 + fixed[1] ** 2 < POLAR_SIN_SQUARED * radius**2:
        field, _ = polar_field_and_rate(fixed, np.zeros(3), radius, g, h, nmax)
        return rotation.T @ field
    theta = np.arccos(max(-1.0, min(1.0, fixed[2] / radius)))
    phi = np.arctan2(fixed[1], fixed[0])
    pc = np.zeros(nmax + 2)
    p1 = np.zeros(nmax + 2)
    p2 = np.zeros(nmax + 2)
    dc = np.zeros(nmax + 2)
    d1 = np.zeros(nmax + 2)
    d2 = np.zeros(nmax + 2)
    cosmp = np.zeros(nmax + 1)
    sinmp = np.zeros(nmax + 1)
    br, bt, bp = eval_one(
        radius / 1000.0,
        theta * 180.0 / np.pi,
        phi * 180.0 / np.pi,
        g,
        h,
        nmax,
        pc,
        p1,
        p2,
        dc,
        d1,
        d2,
        cosmp,
        sinmp,
    )
    st, ct, cp, sp = np.sin(theta), np.cos(theta), np.cos(phi), np.sin(phi)
    fixed_field = (
        np.array(
            (
                br * st * cp + bt * ct * cp - bp * sp,
                br * st * sp + bt * ct * sp + bp * cp,
                br * ct - bt * st,
            )
        )
        * 1e-9
    )
    return rotation.T @ fixed_field


@njit(cache=True, nogil=True)
def field_and_rate_kernel(
    position_inertial_m: np.ndarray,
    velocity_inertial_m_s: np.ndarray,
    epoch_jd: float,
    g: np.ndarray,
    h: np.ndarray,
    g_dot: np.ndarray,
    h_dot: np.ndarray,
    nmax: int,
) -> tuple[np.ndarray, np.ndarray]:
    """GCRF field [T] and its time derivative [T/s] along the motion.

    ``g_dot`` and ``h_dot`` are the coefficient rates [nT/s]. With ``R`` the
    GCRF-to-ECEF matrix, ``x = R r`` and ``f`` the Earth-fixed field,
    ``B = R^T f(x)`` and

    ``dB/dt = dR^T/dt f + R^T (grad f (dR/dt r + R v) + f(g_dot, h_dot))``,

    where ``grad f`` is the Earth-fixed spatial gradient of the
    spherical-harmonic field.
    """
    jd_tt = utc_jd_to_tt_jd(epoch_jd) if epoch_jd >= 2441317.5 else epoch_jd
    rotation, rotation_rate = gcrf_to_ecef_matrix_and_rate(epoch_jd, jd_tt, 0.0, 0.0)
    fixed = rotation @ position_inertial_m
    fixed_velocity = rotation_rate @ position_inertial_m + rotation @ velocity_inertial_m_s
    radius = np.sqrt(np.dot(fixed, fixed))
    if radius <= 0.0:
        raise ValueError("position must have positive radius")
    if fixed[0] ** 2 + fixed[1] ** 2 < POLAR_SIN_SQUARED * radius**2:
        field, rate = polar_field_and_rate(
            fixed, fixed_velocity, radius, g, h, nmax, (g_dot, h_dot)
        )
        return rotation.T @ field, rotation_rate.T @ field + rotation.T @ rate
    theta = np.arccos(max(-1.0, min(1.0, fixed[2] / radius)))
    phi = np.arctan2(fixed[1], fixed[0])
    spherical, partials, coefficient_rate = eval_one_with_rate(
        radius / 1000.0, theta, phi, g, h, g_dot, h_dot, nmax
    )
    st, ct, cp, sp = np.sin(theta), np.cos(theta), np.cos(phi), np.sin(phi)
    e_r = np.array((st * cp, st * sp, ct))
    e_t = np.array((ct * cp, ct * sp, -st))
    e_p = np.array((-sp, cp, 0.0))
    br, bt, bp = spherical[0], spherical[1], spherical[2]
    fixed_field = (br * e_r + bt * e_t + bp * e_p) * 1e-9
    # Partials of the Earth-fixed field by radius [m], colatitude, longitude.
    by_radius = (partials[0, 0] * e_r + partials[1, 0] * e_t + partials[2, 0] * e_p) * 1e-12
    by_colatitude = (
        (partials[0, 1] - bt) * e_r + (partials[1, 1] + br) * e_t + partials[2, 1] * e_p
    ) * 1e-9
    by_longitude = (
        (partials[0, 2] - bp * st) * e_r
        + (partials[1, 2] - bp * ct) * e_t
        + (partials[2, 2] + br * st + bt * ct) * e_p
    ) * 1e-9
    radius_rate = np.dot(e_r, fixed_velocity)
    colatitude_rate = np.dot(e_t, fixed_velocity) / radius
    longitude_rate = np.dot(e_p, fixed_velocity) / (radius * st)
    fixed_rate = (
        by_radius * radius_rate
        + by_colatitude * colatitude_rate
        + by_longitude * longitude_rate
        + (coefficient_rate[0] * e_r + coefficient_rate[1] * e_t + coefficient_rate[2] * e_p) * 1e-9
    )
    field = rotation.T @ fixed_field
    field_rate = rotation_rate.T @ fixed_field + rotation.T @ fixed_rate
    return field, field_rate


class MagneticFieldModel:
    """Interface for GCRF magnetic vectors [T] at UTC Julian dates."""

    def field_inertial_tesla(
        self, position_inertial_m: np.ndarray, epoch_jd: float
    ) -> np.ndarray:
        raise NotImplementedError("Choose a magnetic field model")

    def field(self, position_inertial_m: np.ndarray, epoch_jd: float) -> np.ndarray:
        return self.field_inertial_tesla(position_inertial_m, epoch_jd)

    def field_and_rate_inertial_tesla(
        self,
        position_inertial_m: np.ndarray,
        velocity_inertial_m_s: np.ndarray,
        epoch_jd: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """GCRF field [T] and its exact time derivative [T/s] for a spacecraft
        moving at ``velocity_inertial_m_s``: field gradient times the
        Earth-fixed velocity, Earth orientation rate and secular variation."""
        raise NotImplementedError("Choose a magnetic field model")
