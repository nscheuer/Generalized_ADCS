"""Compatibility imports for the shared body-frame disturbance setup."""

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.random.philox import standard_normals
from GenADCS.backends.shared._body_disturbances import (
    DISTURBANCE_STREAM,
    finite_vector,
    noise_factor,
    prepare_body_disturbances,
)

__all__ = ["DISTURBANCE_STREAM", "finite_vector", "noise_factor", "prepare_body_disturbances"]


@njit(cache=True, nogil=True)
def disturbance_draw(
    factor: np.ndarray, seed: int, tick: int, stream: int, profile: np.ndarray | None
) -> np.ndarray:
    """Shift and clip the body-frame perturbation before adding the nominal load."""
    draw = factor @ standard_normals(seed, tick, stream, 3)
    if profile is not None:
        mean, lower, upper = profile
        for i in range(3):
            draw[i] = min(max(draw[i] + mean[i], lower[i]), upper[i])
    return draw
