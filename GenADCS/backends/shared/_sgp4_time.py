"""Split UTC epochs on states passed between standalone SGP4 calls."""

from typing import Any


def start_epoch(orbit: Any) -> tuple[float, float]:
    """Read the public Julian date and its sub-tick remainder in seconds."""
    jd = float(orbit.julian_date)
    split = getattr(orbit, "_sgp4_epoch", None)
    # A new state or a user-supplied change of epoch starts a fresh sequence.
    if split is None or split[0] != jd:
        return jd, 0.0
    return jd, float(split[1])


def advance_epoch(jd: float, elapsed_s: float) -> tuple[float, float]:
    """Return the rounded date and the signed seconds lost to rounding."""
    next_jd = jd + elapsed_s / 86400.0
    return next_jd, elapsed_s - (next_jd - jd) * 86400.0
