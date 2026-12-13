"""Rate-weighted QP (QPG) combined reaction-wheel and magnetorquer torque allocator.

Weighted box-constrained least-squares allocation follows Härkegård (2002) and
Johansen and Fossen (2013); see :mod:`.qpwallocator` for the references.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numba import njit

from .allocator import ALLOC_QPG, Allocator
from .qpwallocator import allocate_weighted_qp


@njit(cache=True)
def allocate_qpg(
    tau_ref: np.ndarray,
    a_rw: np.ndarray,
    a_mtq: np.ndarray,
    b_body: np.ndarray,
    rw_max_torque: np.ndarray,
    mtq_max_dipole: np.ndarray,
    omega: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate RW and MTQ commands with a body-rate-weighted least squares (QPG).

    The square-root weight is ``W = I + gamma * omega omega^T / |omega|^2``, so the
    squared torque error along the spin axis is weighted by ``(1 + gamma)^2`` and
    the transverse error by 1. ``W = I`` when ``|omega|^2 < 1e-12`` or
    ``|gamma| < 1e-15``. The allocator then minimizes ``||W (A u - tau_ref)||^2``
    within the actuator bounds.

    Returns ``(u_rw, u_mtq)``.
    """
    if omega.ndim != 1 or omega.size != 3:
        raise ValueError("omega must be a vector with 3 entries")
    om2 = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]
    w = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        w[i, i] = 1.0
    if om2 >= 1e-12 and abs(gamma) >= 1e-15:
        for i in range(3):
            for j in range(3):
                w[i, j] += gamma * omega[i] * omega[j] / om2
    return allocate_weighted_qp(
        w, tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole,
        om2 >= 1e-12 and gamma == -1.0,
    )


@dataclass(slots=True)
class QPGAllocator(Allocator):
    """Body-rate-weighted QP combined RW + MTQ torque allocator (0.2.2's ``MTQ_w_RW_QPG``).

    ``gamma`` sets the extra weight on torque error along the body rate: the
    spin-axis error is weighted by ``(1 + gamma)^2``. ``gamma = 0`` gives
    :class:`QPAllocator`'s problem.
    """

    gamma: float
    kind: ClassVar[int] = ALLOC_QPG

    def __post_init__(self) -> None:
        self.gamma = float(self.gamma)
        if not math.isfinite(self.gamma):
            raise ValueError("QPGAllocator gamma must be finite")

    def to_params(self) -> np.ndarray:
        """Return ``[gamma]``."""
        return np.array([self.gamma], dtype=np.float64)
