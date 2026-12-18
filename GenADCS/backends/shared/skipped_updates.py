"""Warnings for finite readings that an attitude filter could not use.

All three backends call these, so the text and the warning category are the
same everywhere. A simulation counts the skipped readings in
``skipped_measurements`` and warns once per run. A direct call of a filter
step has no result to count them in, so it warns once per skipped reading.
"""

import warnings

import numpy as np
from numpy.typing import ArrayLike

#: Why a finite reading could not be used.
REASON = "singular innovation covariance or non-finite prediction"


def warn_first_skip(sensor: int, time: float) -> None:
    """Warn about the first skipped reading of a simulation run."""
    warnings.warn(
        f"measurement update of sensor {int(sensor)} skipped at t = {float(time):g} s "
        f"({REASON}). Record skipped_measurements to count all of them.",
        RuntimeWarning,
        stacklevel=2,
    )


def warn_skipped_update(sensor: int) -> None:
    """Warn about one reading that a direct filter step could not use."""
    warnings.warn(
        f"measurement update of sensor {int(sensor)} skipped ({REASON})",
        RuntimeWarning,
        stacklevel=2,
    )


def warn_skipped_updates(counts: ArrayLike) -> None:
    """Warn once for each reading counted in ``counts`` (one entry per sensor)."""
    for sensor, count in enumerate(np.asarray(counts, dtype=np.float64).ravel()):
        for _ in range(int(count)):
            warn_skipped_update(sensor)
