"""Solver times are elapsed seconds from the start of the run.
See docs/source/CONVENTIONS.md.
"""

import math
import sys

from numba import njit

# Allow roundoff in a step interval and the product of that interval and a
# tick index. Scale with elapsed time, so very short steps stay distinct.
GRID_RTOL = 4.0 * sys.float_info.epsilon


@njit(cache=True, nogil=True, inline="always")
def time_reached(now: float, deadline: float) -> bool:
    """Whether a finite elapsed time has reached a deadline in seconds."""
    return now >= deadline or deadline - now <= GRID_RTOL * abs(now)


@njit(cache=True, nogil=True)
def split_duration(tf: float, dt: float) -> tuple[int, float]:
    """Keep the final tick when binary rounding puts tf / dt just below it."""
    steps = tf / dt
    nearest = round(steps)
    if abs(tf - nearest * dt) <= GRID_RTOL * tf:
        return nearest, 0.0
    full = math.floor(steps)
    return full, tf - full * dt
