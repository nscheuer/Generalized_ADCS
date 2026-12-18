"""High-precision numerical time derivatives for the analytic-rate tests.

Richardson-extrapolated central differences from ``numdifftools`` (a dev
dependency). The steps halve from a base step that is a power of two of a day,
so a Julian date ``jd`` near 2.46e6 plus any step is exact: the spacing of
doubles there is 2**-31 day (40 microseconds), and a step that is not a
multiple of it would add up to 40 microseconds of timing error to every
sample. That error, not the differencing, limited the old +-1 s central
differences in the goals.

The remaining noise of a reference built this way is the rounding inside the
function itself. For the Earth-orientation matrix it is about 1e-7 s of GMST
at current epochs (the double holding GMST82 seconds since J2000 is near 8e8),
so differences across the time argument are good to a few parts in 1e10 of
the Earth-rotation term and better near J2000.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numdifftools as nd  # pyright: ignore[reportMissingTypeStubs]
import numpy as np

SECONDS_PER_DAY = 86400.0


def richardson_derivative(
    function: Callable[[float], np.ndarray],
    base_step: float,
    num_steps: int = 12,
    order: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Derivative of ``function`` at 0 and numdifftools' error estimate.

    ``function`` maps a scalar offset to an array. The steps are
    ``base_step * 2**-k`` for ``k = 0 .. num_steps - 1``.
    """
    numdiff: Any = nd  # its annotations do not cover step generators

    def flat(offset: float) -> np.ndarray:
        return np.asarray(function(float(offset)), dtype=np.float64).ravel()

    estimate: Any = numdiff.Derivative(
        flat,
        step=numdiff.MaxStepGenerator(base_step=base_step, step_ratio=2.0, num_steps=num_steps),
        method="central",
        order=order,
        full_output=True,
    )(0.0)
    shape = np.shape(function(0.0))
    value = np.asarray(estimate[0], dtype=np.float64).reshape(shape)
    error = np.asarray(estimate[1], dtype=np.float64).reshape(shape)
    return value, error


def time_derivative(
    function: Callable[[float, float], np.ndarray],
    epoch_jd: float,
    log2_base_step_days: int = -14,
    num_steps: int = 12,
    order: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """``d/dt function(t, epoch_jd + t / 86400)`` at ``t = 0`` [per second].

    ``function(t, jd)`` takes the offset in seconds and the matching Julian
    date. The base step is ``2**log2_base_step_days`` day (the default,
    2**-14 day, is 5.27 s), so every sampled ``jd`` is exact.
    """
    if log2_base_step_days > -1 or log2_base_step_days - num_steps < -31:
        raise ValueError("steps must stay between 2**-31 and 1/2 day")

    def in_days(days: float) -> np.ndarray:
        return function(days * SECONDS_PER_DAY, epoch_jd + days)

    value, error = richardson_derivative(in_days, 2.0**log2_base_step_days, num_steps, order)
    return value / SECONDS_PER_DAY, error / SECONDS_PER_DAY
