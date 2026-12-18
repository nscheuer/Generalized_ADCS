"""Feedback base class and shared gain matrix validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

FB_MRP_FEEDBACK_LINEARIZED = 1
FB_QUATERNION_PD = 2


def to_gain_matrix(
    value: float | ArrayLike, name: str, *, require_spd: bool | None = None
) -> np.ndarray:
    """Expand a finite scalar or 3-vector diagonally, or copy a finite 3x3 gain.

    Controllers use the supplied entries unchanged. For an explicit symmetric
    gain check, pass True for positive definite or False for positive semidefinite.
    """
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        mat = np.diag(np.full(3, float(arr)))
    elif arr.shape == (3,):
        mat = np.diag(arr)
    elif arr.shape == (3, 3):
        mat = np.array(arr, dtype=np.float64, copy=True)
    else:
        raise ValueError(f"{name} must be a scalar, 3-vector, or 3x3 matrix")
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{name} must be finite")
    if require_spd is None:
        return np.ascontiguousarray(mat)
    # The optional definiteness check is relative even for tiny gains.
    scale = np.max(np.abs(mat))
    scaled = mat / scale if scale else mat
    if np.linalg.norm(scaled - scaled.T) > 1e-8 * np.linalg.norm(scaled):
        raise ValueError(f"{name} must be symmetric")
    min_eig = float(np.linalg.eigvalsh(0.5 * (scaled + scaled.T)).min())
    if require_spd and min_eig <= 0.0:
        raise ValueError(f"{name} must be positive definite")
    # A rotated damping null direction can round below zero. Scale the
    # tolerance with the gain itself, without an absolute floor for small gains.
    if not require_spd and min_eig < -1e-12:
        raise ValueError(f"{name} must be positive semidefinite")
    return np.ascontiguousarray(mat)


class Feedback(ABC):
    """Base class for AttitudeController feedback laws."""

    kind: ClassVar[int]

    @abstractmethod
    def to_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(kp, kd)`` 3x3 gain matrices."""
