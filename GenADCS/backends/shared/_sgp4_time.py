"""Split UTC epochs on states passed between standalone propagation calls.

Keep the original SGP4 field name for compatibility with the native state
bindings and saved initial states. All steppers share the same remainder.
"""

from collections.abc import Callable
from typing import Any, Protocol, TypeVar


class _DatedOrbit(Protocol):
    _sgp4_epoch: tuple[float, float] | None


_Orbit = TypeVar("_Orbit", bound=_DatedOrbit)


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


def stepped_orbit(
    from_cartesian: Callable[[Any, Any, float, Any], _Orbit],
    initial: Any,
    elapsed_s: float,
    position: Any,
    velocity: Any,
) -> _Orbit:
    """Build the next orbit and carry the seconds lost to Julian-date rounding."""
    jd, remainder_s = start_epoch(initial)
    epoch = advance_epoch(jd, remainder_s + elapsed_s)
    orbit = from_cartesian(position, velocity, epoch[0], initial.ephemeris)
    orbit._sgp4_epoch = epoch
    return orbit
