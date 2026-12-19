"""Solver times are elapsed seconds from the start of the run.
See docs/source/CONVENTIONS.md.
"""

import math
import sys

import numpy as np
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


def recorded_elapsed(step_count: int, every: int, dt: float, tf: float) -> np.ndarray:
    """Elapsed seconds of every ``every``-th fixed step, ending exactly at ``tf``."""
    sampled_steps = np.arange(0, step_count + 1, every, dtype=np.int64)
    terminal_extra = sampled_steps[-1] != step_count
    elapsed = np.minimum(sampled_steps.astype(np.float64) * dt, tf)
    if terminal_extra:
        elapsed = np.append(elapsed, tf)
    else:
        elapsed[-1] = tf
    return elapsed
