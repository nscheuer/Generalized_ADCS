"""Direction-weighted QP (QPW) combined reaction-wheel and magnetorquer torque allocator.

Weighted box-constrained least-squares allocation follows the control-allocation
formulation of Härkegård (2002) and the survey of Johansen and Fossen (2013):

- O. Härkegård, "Efficient active set algorithms for solving constrained least
  squares problems in aircraft control allocation," Proc. 41st IEEE Conference on
  Decision and Control, 2002, pp. 1295-1300. doi:10.1109/CDC.2002.1184694
- T. A. Johansen and T. I. Fossen, "Control allocation—A survey," Automatica 49(5),
  2013, pp. 1087-1103. doi:10.1016/j.automatica.2013.01.035
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numba import njit

from .allocator import ALLOC_QPW, Allocator, check_combined_sizes
from .qpallocator import allocate_qp


@njit(cache=True)
def _clear_projection_roundoff(v: np.ndarray, x: float, y: float, z: float) -> None:
    """Remove only projection residue relative to this unprojected vector."""
    bound = 16.0 * np.finfo(np.float64).eps * max(abs(x), abs(y), abs(z))
    if max(abs(v[0]), abs(v[1]), abs(v[2])) <= bound:
        v[:] = 0.0


@njit(cache=True)
def allocate_weighted_qp(
    weight_sqrt: np.ndarray,
    tau_ref: np.ndarray,
    a_rw: np.ndarray,
    a_mtq: np.ndarray,
    b_body: np.ndarray,
    rw_max_torque: np.ndarray,
    mtq_max_dipole: np.ndarray,
    projection: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate RW and MTQ commands minimizing a weighted torque error.

    Minimizes ``||W ([A_rw  -[B]_x A_mtq] [u_rw; u_mtq] - tau_ref)||_2^2`` subject to
    ``|u_rw| <= rw_max_torque`` and ``|u_mtq| <= mtq_max_dipole``, where ``W`` is the
    3x3 square-root weight ``weight_sqrt``. The weighted columns ``W A`` and target
    ``W tau_ref`` are passed to :func:`allocate_qp` with no magnetorquers, so the
    same active-set solver handles the weighted problem. For the singular QPG
    projection, clear roundoff before that solver normalizes its inputs.

    Returns ``(u_rw, u_mtq)``.
    """
    check_combined_sizes(tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole)
    n_rw = a_rw.shape[1]
    n_mtq = a_mtq.shape[1]
    n_u = n_rw + n_mtq
    cols = np.zeros((3, n_u), dtype=np.float64)
    u_max = np.zeros(n_u, dtype=np.float64)
    for j in range(n_rw):
        u_max[j] = rw_max_torque[j]
        for i in range(3):
            cols[i, j] = (
                weight_sqrt[i, 0] * a_rw[0, j]
                + weight_sqrt[i, 1] * a_rw[1, j]
                + weight_sqrt[i, 2] * a_rw[2, j]
            )
        if projection:
            _clear_projection_roundoff(cols[:, j], a_rw[0, j], a_rw[1, j], a_rw[2, j])
    bx = b_body[0]
    by = b_body[1]
    bz = b_body[2]
    for j in range(n_mtq):
        ax = a_mtq[0, j]
        ay = a_mtq[1, j]
        az = a_mtq[2, j]
        # -[B]_x a = a x B
        cx = ay * bz - az * by
        cy = az * bx - ax * bz
        cz = ax * by - ay * bx
        col = n_rw + j
        u_max[col] = mtq_max_dipole[j]
        for i in range(3):
            cols[i, col] = (
                weight_sqrt[i, 0] * cx + weight_sqrt[i, 1] * cy + weight_sqrt[i, 2] * cz
            )
        if projection:
            _clear_projection_roundoff(cols[:, col], cx, cy, cz)
    tau_w = np.empty(3, dtype=np.float64)
    for i in range(3):
        tau_w[i] = (
            weight_sqrt[i, 0] * tau_ref[0]
            + weight_sqrt[i, 1] * tau_ref[1]
            + weight_sqrt[i, 2] * tau_ref[2]
        )
    if projection:
        _clear_projection_roundoff(tau_w, tau_ref[0], tau_ref[1], tau_ref[2])
    u_all, _ = allocate_qp(
        tau_w,
        cols,
        np.zeros((3, 0), dtype=np.float64),
        b_body,
        u_max,
        np.zeros(0, dtype=np.float64),
    )
    u_rw = np.empty(n_rw, dtype=np.float64)
    u_mtq = np.empty(n_mtq, dtype=np.float64)
    for j in range(n_rw):
        u_rw[j] = u_all[j]
    for j in range(n_mtq):
        u_mtq[j] = u_all[n_rw + j]
    return u_rw, u_mtq


@njit(cache=True)
def _weight_ratio(parallel_weight: float, perpendicular_weight: float) -> float:
    if not math.isfinite(parallel_weight) or parallel_weight <= 0.0:
        raise ValueError("QPWAllocator parallel_weight must be finite and positive")
    if not math.isfinite(perpendicular_weight) or perpendicular_weight <= 0.0:
        raise ValueError("QPWAllocator perpendicular_weight must be finite and positive")
    ratio = perpendicular_weight / parallel_weight
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("QPWAllocator weight ratio must be finite and positive")
    return ratio


@njit(cache=True)
def allocate_qpw(
    tau_ref: np.ndarray,
    a_rw: np.ndarray,
    a_mtq: np.ndarray,
    b_body: np.ndarray,
    rw_max_torque: np.ndarray,
    mtq_max_dipole: np.ndarray,
    parallel_weight: float,
    perpendicular_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate RW and MTQ commands with direction-weighted least squares (QPW).

    With ``t = tau_ref / |tau_ref|``, ``P_par = t t^T`` and ``P_perp = I - P_par``, the
    square-root weight is ``W = sqrt(parallel_weight) P_par +
    sqrt(perpendicular_weight) P_perp`` and the allocator minimizes
    ``parallel_weight |e_par|^2 + perpendicular_weight |e_perp|^2`` for the torque
    error ``e``, within the actuator bounds. A large perpendicular weight keeps the
    achieved torque close to the requested direction when the request saturates.
    Both weights and their ratio must be finite and positive. A zero request returns zeros.

    Returns ``(u_rw, u_mtq)``.
    """
    check_combined_sizes(tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole)
    n_rw = a_rw.shape[1]
    n_mtq = a_mtq.shape[1]
    ratio = _weight_ratio(parallel_weight, perpendicular_weight)
    tau_norm = np.sqrt(
        tau_ref[0] * tau_ref[0] + tau_ref[1] * tau_ref[1] + tau_ref[2] * tau_ref[2]
    )
    if tau_norm <= 1e-15:
        return np.zeros(n_rw, dtype=np.float64), np.zeros(n_mtq, dtype=np.float64)
    # Match the controller's unit parallel weight before the solver tests
    # the weighted request against its absolute zero-torque threshold.
    s_perp = np.sqrt(ratio)
    w = np.empty((3, 3), dtype=np.float64)
    for i in range(3):
        ti = tau_ref[i] / tau_norm
        for j in range(3):
            p_par = ti * (tau_ref[j] / tau_norm)
            eye = 1.0 if i == j else 0.0
            w[i, j] = p_par + s_perp * (eye - p_par)
    return allocate_weighted_qp(
        w, tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole
    )


@dataclass(slots=True)
class QPWAllocator(Allocator):
    """Direction-weighted QP combined RW + MTQ torque allocator (0.2.2's ``MTQ_w_RW_QPW``).

    ``parallel_weight`` and ``perpendicular_weight`` weight the squared torque error
    along and across the requested torque. The defaults ``1`` and ``100`` are 0.2.2's
    values. Only their ratio changes the solution.
    """

    parallel_weight: float = 1.0
    perpendicular_weight: float = 100.0
    kind: ClassVar[int] = ALLOC_QPW

    def __post_init__(self) -> None:
        self.parallel_weight = float(self.parallel_weight)
        self.perpendicular_weight = float(self.perpendicular_weight)
        _weight_ratio(self.parallel_weight, self.perpendicular_weight)

    def to_params(self) -> np.ndarray:
        """Return ``[perpendicular_weight / parallel_weight]``."""
        ratio = _weight_ratio(self.parallel_weight, self.perpendicular_weight)
        return np.array([ratio], dtype=np.float64)
