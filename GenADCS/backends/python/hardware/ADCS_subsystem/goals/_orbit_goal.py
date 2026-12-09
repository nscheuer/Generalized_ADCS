"""Shared validation and dispatch for orbit-relative goal classes."""

import math
from typing import Any

import numpy as np

from .goal import Goal, validate_reference_state


class OrbitGoal(Goal):
    """Base implementation for goals backed by orbit-geometry kernels."""

    def __init__(self, boresight=None, constrain_roll: bool = False) -> None:
        if not isinstance(constrain_roll, bool):
            raise TypeError("constrain_roll must be a bool")
        self.constrain_roll = constrain_roll
        if boresight is None:
            self._boresight = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            b = np.asarray(boresight, dtype=np.float64)
            if b.shape != (3,) or not np.all(np.isfinite(b)):
                raise ValueError("boresight must be a finite 3-element vector")
            norm = float(np.linalg.norm(b))
            if norm <= 0.0:
                raise ValueError("boresight must be non-zero")
            self._boresight = b / norm

    def reference(
        self, state: np.ndarray, epoch_jd: float, runtime: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        epoch = float(epoch_jd)
        if not math.isfinite(epoch):
            raise ValueError("epoch_jd must be finite")
        return self.kernel(
            validate_reference_state(state),
            epoch,
            runtime,
            self._boresight,
            self.constrain_roll,
        )
