"""Two-line element (TLE) parsing, formatting and the SGP4 mean-element fit.

The line layout and the parse follow the reference ``twoline2rv`` of Vallado
et al. (2006, AIAA 2006-6753).  Formatting, B* from the satellite's drag
geometry and the fixed-point TLE fit follow GenADCS 0.2.2
(``Orbital_State.to_TLE`` and ``SGP4Orbit``), in SI units.
"""

import math
import warnings

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.frames.conversions import gcrf_to_teme_matrix
from GenADCS.backends.python.helpers.math.time import utc_jd_to_tt_jd
from GenADCS.backends.shared.earth_constants import EARTH_MU_M3_S2

from ._sgp4_kernel import TWOPI, sgp4_init, sgp4_teme

#: TT-compatible Earth GM for Cartesian conversion and fitting (m^3/s^2). SGP4 uses WGS-72.
EARTH_MU = EARTH_MU_M3_S2
#: SGP4 reference density 2.461e-5 kg/m^2/km, expressed per Earth radius.
SGP4_RHO0 = 0.15696615
_XPDOTP = 1440.0 / TWOPI
_ALPHA5 = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def tle_checksum(line: str) -> int:
    """Return the modulo-10 checksum of the first 68 characters of a TLE line."""
    return sum(int(c) if c.isdigit() else (1 if c == "-" else 0) for c in line[:68]) % 10


def _satnum(field: str) -> int:
    field = field.strip()
    if field and field[0].isalpha():
        if field[0] not in _ALPHA5:
            raise ValueError("invalid Alpha-5 satellite number")
        return (10 + _ALPHA5.index(field[0])) * 10000 + int(field[1:])
    return int(field)


def _implied_decimal(field: str) -> float:
    """Parse ``' 12345-3'`` style fields as ``0.12345e-3``."""
    sign = -1.0 if field[0] == "-" else 1.0
    mantissa = float("0." + field[1:6].replace(" ", "0"))
    exponent = int(field[6:8])
    return sign * mantissa * 10.0**exponent


def jd_of_year_start(year: int) -> float:
    """Julian date of 0 January ``year``, 00:00 (reference ``jday``)."""
    return (
        367.0 * year
        - math.floor(7.0 * year * 0.25)
        + math.floor(275.0 / 9.0)
        + 1721013.5
    )


def parse_tle(line1: str, line2: str, verify_checksum: bool = True) -> dict:
    """Parse two TLE lines into SGP4 elements (reference ``twoline2rv``).

    :param line1: First TLE line (at least 64 characters).
    :param line2: Second TLE line (at least 63 characters).
    :param verify_checksum: Check the column-69 checksum when it is present.
    :return: Dictionary with ``satnum``, ``classification``, ``epoch_jd``
        (UTC) and the ``sgp4_init`` arguments ``bstar``, ``ndot`` (rad/min^2),
        ``nddot`` (rad/min^3), ``ecco``, ``argpo``, ``inclo``, ``mo``,
        ``no_kozai`` (rad/min) and ``nodeo`` (radians).
    :raises ValueError: If a line is malformed, the satellite numbers differ,
        or a checksum does not match.
    """
    if not isinstance(line1, str) or not isinstance(line2, str):
        raise TypeError("TLE lines must be strings")
    l1 = line1.rstrip()
    l2 = line2.rstrip()
    if not (l1.isascii() and l2.isascii()):
        raise ValueError("TLE lines must be ASCII")
    if not (
        len(l1) >= 64 and l1.startswith("1 ") and l1[8] == " " and l1[23] == "."
        and l1[32] == " " and l1[34] == "." and l1[43] == " " and l1[52] == " "
        and l1[61] == " " and l1[63] == " "
    ):
        raise ValueError("TLE line 1 is not in the standard column layout")
    if not (
        len(l2) >= 63 and l2.startswith("2 ") and l2[7] == " " and l2[11] == "."
        and l2[16] == " " and l2[20] == "." and l2[25] == " " and l2[33] == " "
        and l2[37] == "." and l2[42] == " " and l2[46] == "." and l2[51] == " "
    ):
        raise ValueError("TLE line 2 is not in the standard column layout")
    if l1[2:7] != l2[2:7]:
        raise ValueError("TLE satellite numbers in lines 1 and 2 do not match")
    if verify_checksum:
        for number, line in ((1, l1), (2, l2)):
            if len(line) >= 69 and line[68].isdigit() and int(line[68]) != tle_checksum(line):
                raise ValueError(f"TLE line {number} checksum does not match")
    try:
        two_digit_year = int(l1[18:20])
        epoch_days = float(l1[20:32])
        ndot = float(l1[33:43])
        nddot = _implied_decimal(l1[44:52])
        bstar = _implied_decimal(l1[53:61])
        inclo = float(l2[8:16])
        nodeo = float(l2[17:25])
        ecco = float("0." + l2[26:33].replace(" ", "0"))
        argpo = float(l2[34:42])
        mo = float(l2[43:51])
        no_revday = float(l2[52:63])
        satnum = _satnum(l1[2:7])
    except ValueError as error:
        raise ValueError(f"TLE field is not a number: {error}") from None
    year = two_digit_year + (2000 if two_digit_year < 57 else 1900)
    return {
        "satnum": satnum,
        "classification": l1[7] if l1[7] != " " else "U",
        "epoch_jd": jd_of_year_start(year) + epoch_days,
        "bstar": bstar,
        "ndot": ndot / (_XPDOTP * 1440.0),
        "nddot": nddot / (_XPDOTP * 1440.0 * 1440.0),
        "ecco": ecco,
        "argpo": math.radians(argpo),
        "inclo": math.radians(inclo),
        "mo": math.radians(mo),
        "no_kozai": no_revday / _XPDOTP,
        "nodeo": math.radians(nodeo),
    }


def tle_record(line1: str, line2: str, verify_checksum: bool = True) -> tuple[np.ndarray, float]:
    """Parse a TLE and return ``(sgp4_record, epoch_jd_utc)``."""
    e = parse_tle(line1, line2, verify_checksum)
    record = sgp4_init(
        e["epoch_jd"], e["bstar"], e["ndot"], e["nddot"], e["ecco"], e["argpo"],
        e["inclo"], e["mo"], e["no_kozai"], e["nodeo"],
    )
    return record, e["epoch_jd"]


def _round_half_even(value: float) -> int:
    return int(round(value))


def bstar_field(value: float) -> str:
    """Format B* in the TLE's implied-decimal/exponent field (8 characters)."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("bstar must be finite")
    if value == 0.0:
        return " 00000-0"
    # At exponent -9 leading zeros are allowed. Scale directly in
    # units of 1e-14 to round halfway cases only once.
    exponent = max(-9, math.floor(math.log10(abs(value))) + 1)
    scaled = abs(value) * 1e14 if exponent == -9 else abs(value) / (10.0**exponent) * 1e5
    mantissa = _round_half_even(scaled)
    if mantissa >= 100000:
        mantissa //= 10
        exponent += 1
    if mantissa == 0 or exponent > 9:
        raise ValueError("bstar magnitude cannot be represented in a TLE")
    sign = "-" if value < 0 else " "
    return f"{sign}{mantissa:05d}{'+' if exponent >= 0 else '-'}{abs(exponent)}"


def _calendar_year(jd: float) -> int:
    z = math.floor(jd + 0.5)
    alpha = math.floor((z - 1867216.25) / 36524.25)
    a = z + 1 + alpha - math.floor(alpha / 4)
    b = a + 1524
    c = math.floor((b - 122.1) / 365.25)
    d = math.floor(365.25 * c)
    e = math.floor((b - d) / 30.6001)
    month = e - 1 if e < 14 else e - 13
    return int(c - 4716 if month > 2 else c - 4715)


def format_tle(
    epoch_jd: float,
    inclination: float,
    ascending_node: float,
    eccentricity: float,
    argument_of_periapsis: float,
    mean_anomaly: float,
    mean_motion_rev_per_day: float,
    *,
    bstar: float = 0.0,
    satellite_number: int = 99999,
    classification: str = "U",
) -> tuple[str, str]:
    """Format mean elements as two TLE lines (GenADCS 0.2.2 ``_tle_lines``).

    Angles are radians, the epoch is a UTC Julian date.  ``ndot`` and
    ``nddot`` are written as zero, the element number as 999 and the
    revolution number as 0, as in 0.2.2.
    """
    satnum = int(satellite_number)
    if not 0 <= satnum <= 99999:
        raise ValueError("satellite_number must be between 0 and 99999")
    if classification not in {"U", "C", "S"}:
        raise ValueError("classification must be 'U', 'C', or 'S'")
    if not 0.0 <= eccentricity < 1.0:
        raise ValueError("a TLE needs 0 <= e < 1")
    year = _calendar_year(epoch_jd)
    if not 1957 <= year <= 2056:
        raise ValueError("TLE epochs must lie between 1957 and 2056")
    epoch_day = epoch_jd - jd_of_year_start(year)
    inc = math.degrees(inclination)
    raan, argp, ma = (
        math.degrees(x) % 360.0 for x in (ascending_node, argument_of_periapsis, mean_anomaly)
    )
    e7 = _round_half_even(eccentricity * 1e7)
    if e7 >= 10_000_000:
        raise ValueError("eccentricity cannot be represented in a TLE")
    # Check the rounded field, since even a value below 100 can need 12 columns.
    motion = f"{mean_motion_rev_per_day:11.8f}"
    if not (
        math.isfinite(mean_motion_rev_per_day)
        and mean_motion_rev_per_day > 0.0
        and len(motion) == 11
        and motion != " 0.00000000"
    ):
        raise ValueError("mean motion cannot be represented in a TLE")
    line1 = (
        f"1 {satnum:05d}{classification} 00000A   {year % 100:02d}{epoch_day:012.8f}"
        f"  .00000000  00000-0 {bstar_field(bstar)} 0  999"
    )
    line2 = (
        f"2 {satnum:05d} {inc:8.4f} {raan:8.4f} {e7:07d} {argp:8.4f} {ma:8.4f}"
        f" {motion}00000"
    )
    return line1 + str(tle_checksum(line1)), line2 + str(tle_checksum(line2))


@njit(cache=True, nogil=True)
def _wrap_angle(x: float) -> float:
    y = x % TWOPI
    return 0.0 if (TWOPI - y) < 1e-9 else y


@njit(cache=True, nogil=True)
def classical_from_rv(r: np.ndarray, v: np.ndarray, mu: float) -> np.ndarray:
    """Classical elliptic elements ``[a, e, i, raan, argp, nu]`` of a state.

    Port of GenADCS 0.2.2 ``_classical_from_rv``.  For circular or equatorial
    orbits the undefined angles are zero.
    """
    rn = math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
    vn = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if not math.isfinite(mu) or mu <= 0.0 or rn == 0.0:
        raise ValueError("mu must be finite and positive and position must be nonzero")
    h = np.cross(r, v)
    hn = math.sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2])
    if hn == 0.0:
        raise ValueError("Keplerian elements are undefined for a radial state")
    evec = np.cross(v, h) / mu - r / rn
    e = math.sqrt(evec[0] * evec[0] + evec[1] * evec[1] + evec[2] * evec[2])
    potential = mu / rn
    energy = vn * vn / 2.0 - potential
    # Near escape speed the two terms can cancel to either sign.
    if not math.isfinite(energy) or energy >= -8.0 * np.finfo(np.float64).eps * potential:
        raise ValueError("classical elliptic elements require a bound orbit")
    a = -mu / (2.0 * energy)
    inc = math.acos(min(1.0, max(-1.0, h[2] / hn)))
    nvec = np.array([-h[1], h[0], 0.0])
    nn = math.sqrt(nvec[0] * nvec[0] + nvec[1] * nvec[1])
    tol = 1e-12
    raan = math.atan2(nvec[1], nvec[0]) % TWOPI if nn > tol else 0.0
    if e > tol:
        if nn > tol:
            argp = math.atan2(
                np.dot(np.cross(nvec, evec), h) / (nn * e * hn),
                np.dot(nvec, evec) / (nn * e),
            ) % TWOPI
        else:
            argp = math.atan2(np.sign(h[2]) * evec[1], evec[0]) % TWOPI
        nu = math.atan2(
            np.dot(np.cross(evec, r), h) / (e * rn * hn), np.dot(evec, r) / (e * rn)
        ) % TWOPI
    else:
        argp = 0.0
        if nn > tol:
            nu = math.atan2(
                np.dot(np.cross(nvec, r), h) / (nn * rn * hn), np.dot(nvec, r) / (nn * rn)
            ) % TWOPI
        else:
            nu = math.atan2(np.sign(h[2]) * r[1], r[0]) % TWOPI
    out = np.empty(6)
    out[0] = a
    out[1] = e
    out[2] = inc
    out[3] = _wrap_angle(raan)
    out[4] = _wrap_angle(argp)
    out[5] = _wrap_angle(nu)
    return out


@njit(cache=True, nogil=True)
def _mean_anomaly(e: float, nu: float) -> float:
    big_e = 2.0 * math.atan2(
        math.sqrt(1.0 - e) * math.sin(nu / 2.0), math.sqrt(1.0 + e) * math.cos(nu / 2.0)
    )
    return (big_e - e * math.sin(big_e)) % TWOPI


@njit(cache=True, nogil=True)
def equinoctial_from_rv(r: np.ndarray, v: np.ndarray, mu: float) -> np.ndarray:
    """Equinoctial ``(a, f, g, h, k, L)`` with mean longitude, from a state."""
    c = classical_from_rv(r, v, mu)
    a, e, inc, raan, argp = c[0], c[1], c[2], c[3], c[4]
    mean = _mean_anomaly(e, c[5])
    lon_peri = raan + argp
    t = math.tan(inc / 2.0)
    out = np.empty(6)
    out[0] = a
    out[1] = e * math.cos(lon_peri)
    out[2] = e * math.sin(lon_peri)
    out[3] = t * math.cos(raan)
    out[4] = t * math.sin(raan)
    out[5] = lon_peri + mean
    return out


@njit(cache=True, nogil=True)
def classical_from_equinoctial(q: np.ndarray) -> np.ndarray:
    """Equinoctial -> ``[a, e, i, raan, argp, mean_anomaly]`` (0.2.2 ``_classical``)."""
    a, f, g, h, k, lon = q[0], q[1], q[2], q[3], q[4], q[5]
    e = math.hypot(f, g)
    inc = 2.0 * math.atan(math.hypot(h, k))
    raan = math.atan2(k, h) if math.hypot(h, k) > 1e-12 else 0.0
    lon_peri = math.atan2(g, f) if e > 1e-12 else raan
    argp = lon_peri - raan
    out = np.empty(6)
    out[0] = a
    out[1] = e
    out[2] = inc
    out[3] = raan % TWOPI
    out[4] = argp % TWOPI
    out[5] = (lon - lon_peri) % TWOPI
    return out


@njit(cache=True, nogil=True)
def average_bstar(areas: np.ndarray, drag_coefficients: np.ndarray, mass: float) -> float:
    r"""B* from the isotropic attitude average of the panel drag areas.

    :math:`B^* = \tfrac12\rho_0\,\tfrac14\sum_i C_{D,i}A_i / m` with
    :math:`\rho_0 = 0.15696615\ \mathrm{kg\,m^{-2}\,ER^{-1}}` (GenADCS 0.2.2
    ``_average_bstar``).

    :raises ValueError: If ``mass`` is not positive or B* is not finite.
    """
    if not mass > 0.0:
        raise ValueError("satellite mass must be positive to derive B*")
    total = 0.0
    for i in range(areas.size):
        total += drag_coefficients[i] * areas[i]
    value = 0.5 * SGP4_RHO0 * (total / 4.0) / mass
    if not math.isfinite(value):
        raise ValueError("bstar must be finite")
    return value


def _lines_from_mean(q, epoch_jd, mu, bstar, satellite_number, classification):
    a, e, inc, raan, argp, ma = classical_from_equinoctial(q)
    if not (math.isfinite(a) and a > 0 and 0.0 <= e < 1.0):
        raise ValueError(
            "SGP4 mean-element fit left the elliptic range; the orbit is not "
            "representable by a TLE"
        )
    mean_motion = math.sqrt(mu / a**3) * 86400.0 / TWOPI
    return format_tle(
        epoch_jd, inc, raan, e, argp, ma, mean_motion, bstar=bstar,
        satellite_number=satellite_number, classification=classification,
    )


def fit_tle_lines(
    position: np.ndarray,
    velocity: np.ndarray,
    julian_date: float,
    bstar: float = 0.0,
    fit_iterations: int = 20,
    fit_tol_m: float = 20.0,
    mu: float = EARTH_MU,
    satellite_number: int = 99999,
    classification: str = "U",
    residual_s: float = 0.0,
) -> tuple[tuple[str, str], float, int]:
    """Fit SGP4 mean elements to a GCRF state at its epoch (0.2.2 ``_fit_tle``).

    Rotate the input to TEME once. Fit in that frame so that a change of
    frame does not enter the correction as an orbital perturbation.
    Fixed-point iteration on equinoctial elements: each pass formats the
    current mean elements as TLE lines (so they carry TLE precision), runs
    SGP4 at the epoch, and corrects the mean elements by the difference
    between the target and the SGP4 osculating elements.  The best pass is
    kept.

    :return: ``((line1, line2), residual_m, passes)``.
    """
    position = np.asarray(position, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    if not math.isfinite(bstar):
        raise ValueError("bstar must be finite")
    if isinstance(fit_iterations, bool) or int(fit_iterations) < 1:
        raise ValueError("fit_iterations must be a positive integer")
    if not math.isfinite(fit_tol_m) or fit_tol_m <= 0.0:
        raise ValueError("fit_tol_m must be finite and positive")
    to_teme = gcrf_to_teme_matrix(utc_jd_to_tt_jd(julian_date))
    target_position = to_teme @ position
    target = equinoctial_from_rv(target_position, to_teme @ velocity, mu)
    mean = target.copy()
    best_lines, best_residual, best_pass = None, math.inf, 0
    refining = False
    for k in range(1, int(fit_iterations) + 1):
        # A failed correction does not invalidate an earlier TLE.
        try:
            lines = _lines_from_mean(mean, julian_date, mu, bstar, satellite_number, classification)
            record, epoch = tle_record(*lines)
            tsince = (julian_date - epoch) * 1440.0 + residual_s / 60.0
            err, r_km, v_km_s = sgp4_teme(record, tsince)
            if err != 0:
                from ._sgp4_kernel import error_message

                raise ValueError(f"TLE fit failed: {error_message(err)}")
            r, v = 1000.0 * r_km, 1000.0 * v_km_s
            residual = float(np.linalg.norm(r - target_position))
            if not math.isfinite(residual) or not np.all(np.isfinite(v)):
                raise ValueError("TLE fit failed: non-finite SGP4 state")
            if residual < best_residual:
                best_lines, best_residual, best_pass = lines, residual, k
            if refining:
                break
            # One extra correction can recover the original mean elements
            # even when rounding already puts position within tolerance.
            refining = residual < fit_tol_m
            osc = equinoctial_from_rv(r, v, mu)
            delta = target - osc
            delta[5] = (delta[5] + math.pi) % TWOPI - math.pi
            mean = mean + delta
        except (ValueError, OverflowError):
            if best_lines is None:
                raise
            break
    if best_lines is None:
        raise ValueError("TLE fit failed: no valid candidate")
    return best_lines, best_residual, best_pass


def warn_if_fit_failed(residual_m: float, passes: int, position: np.ndarray, tol_m: float) -> None:
    """Warn when the fit misses ``max(tol, |r| * 1e-4 deg)`` (0.2.2 rule)."""
    floor_m = float(np.linalg.norm(position)) * math.radians(1.0e-4)
    limit_m = max(tol_m, floor_m)
    if residual_m > limit_m:
        warnings.warn(
            f"SGP4OrbitalPropagator: the TLE fit reproduces the initial position only "
            f"to {residual_m:.0f} m after {passes} passes (limit {limit_m:.0f} m). The "
            "SGP4 trajectory starts from the fitted TLE, not from the initial state; "
            "check fit_residual_m or raise fit_iterations.",
            stacklevel=3,
        )
