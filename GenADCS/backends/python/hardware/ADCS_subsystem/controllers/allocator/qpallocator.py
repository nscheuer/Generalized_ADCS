"""Quadratic-programming (QP) combined reaction-wheel and magnetorquer torque allocator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numba import njit

from .allocator import ALLOC_QP, Allocator, check_combined_sizes


@njit(cache=True)
def _solve_spd(mat: np.ndarray, rhs: np.ndarray, n: int) -> np.ndarray:
    """Solve n x n symmetric linear system via Gaussian elimination with partial pivoting."""
    aug = np.empty((n, n + 1), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            aug[i, j] = mat[i, j]
        aug[i, n] = rhs[i]

    for col in range(n):
        piv_r = col
        piv_val = abs(aug[col, col])
        for r in range(col + 1, n):
            v = abs(aug[r, col])
            if v > piv_val:
                piv_val = v
                piv_r = r
        if piv_r != col:
            for c in range(col, n + 1):
                tmp = aug[col, c]
                aug[col, c] = aug[piv_r, c]
                aug[piv_r, c] = tmp
        diag = aug[col, col]
        if abs(diag) <= 1e-15:
            aug[col, col] = 1e-15
            diag = 1e-15
        for r in range(col + 1, n):
            factor = aug[r, col] / diag
            if abs(factor) <= 1e-16:
                continue
            for c in range(col + 1, n + 1):
                aug[r, c] -= factor * aug[col, c]
            aug[r, col] = 0.0

    sol = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        s = aug[i, n]
        for j in range(i + 1, n):
            s -= aug[i, j] * sol[j]
        sol[i] = s / aug[i, i]
    return sol


@njit(cache=True)
def allocate_qp(
    tau_ref: np.ndarray,
    a_rw: np.ndarray,
    a_mtq: np.ndarray,
    b_body: np.ndarray,
    rw_max_torque: np.ndarray,
    mtq_max_dipole: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate reaction-wheel and magnetorquer commands via box-constrained QP.

    Minimizes ``||[A_rw  -[B]_x A_mtq] [u_rw; u_mtq] - tau_ref||_2^2`` subject to::

        |u_rw| <= rw_max_torque,  |u_mtq| <= mtq_max_dipole

    Returns ``(u_rw, u_mtq)``.
    """
    check_combined_sizes(tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole)
    n_rw = a_rw.shape[1]
    n_mtq = a_mtq.shape[1]
    u_rw = np.zeros(n_rw, dtype=np.float64)
    u_mtq = np.zeros(n_mtq, dtype=np.float64)

    tau_norm = np.sqrt(
        tau_ref[0] * tau_ref[0] + tau_ref[1] * tau_ref[1] + tau_ref[2] * tau_ref[2]
    )
    if tau_norm <= 1e-15 or (n_rw == 0 and n_mtq == 0):
        return u_rw, u_mtq

    n_u = n_rw + n_mtq
    m_scaled = np.zeros((3, n_u), dtype=np.float64)
    u_max = np.zeros(n_u, dtype=np.float64)

    for j in range(n_rw):
        lim = rw_max_torque[j]
        if lim > 0.0:
            u_max[j] = lim
            m_scaled[0, j] = a_rw[0, j] * lim
            m_scaled[1, j] = a_rw[1, j] * lim
            m_scaled[2, j] = a_rw[2, j] * lim

    bx = b_body[0]
    by = b_body[1]
    bz = b_body[2]
    for j in range(n_mtq):
        lim = mtq_max_dipole[j]
        if lim > 0.0:
            col = n_rw + j
            u_max[col] = lim
            ax = a_mtq[0, j]
            ay = a_mtq[1, j]
            az = a_mtq[2, j]
            # -[B]_x a = a x B
            m_scaled[0, col] = (ay * bz - az * by) * lim
            m_scaled[1, col] = (az * bx - ax * bz) * lim
            m_scaled[2, col] = (ax * by - ay * bx) * lim

    max_m_abs = 0.0
    for j in range(n_u):
        for i in range(3):
            val = abs(m_scaled[i, j])
            if val > max_m_abs:
                max_m_abs = val

    scale = max_m_abs if max_m_abs > tau_norm else tau_norm
    if scale <= 1e-15:
        return u_rw, u_mtq

    active_idx = np.empty(n_u, dtype=np.int64)
    n_a = 0
    for j in range(n_u):
        if u_max[j] > 0.0:
            col_max = 0.0
            for i in range(3):
                val = abs(m_scaled[i, j])
                if val > col_max:
                    col_max = val
            if col_max > 1e-14 * scale:
                active_idx[n_a] = j
                n_a += 1

    if n_a == 0:
        return u_rw, u_mtq

    # Dimensionless A (3 x n_a) and b (3,)
    a_mat = np.empty((3, n_a), dtype=np.float64)
    for k in range(n_a):
        orig = active_idx[k]
        a_mat[0, k] = m_scaled[0, orig] / scale
        a_mat[1, k] = m_scaled[1, orig] / scale
        a_mat[2, k] = m_scaled[2, orig] / scale
    b_vec = tau_ref / scale

    # H = A^T A (n_a x n_a), g = A^T b (n_a,)
    h_mat = np.zeros((n_a, n_a), dtype=np.float64)
    g_vec = np.zeros(n_a, dtype=np.float64)
    for i in range(n_a):
        g_vec[i] = (
            a_mat[0, i] * b_vec[0]
            + a_mat[1, i] * b_vec[1]
            + a_mat[2, i] * b_vec[2]
        )
        for j in range(i, n_a):
            dot_ij = (
                a_mat[0, i] * a_mat[0, j]
                + a_mat[1, i] * a_mat[1, j]
                + a_mat[2, i] * a_mat[2, j]
            )
            h_mat[i, j] = dot_ij
            h_mat[j, i] = dot_ij

    # Primal Active-Set QP on [-1, 1]^n_a: min 0.5 u^T H u - g^T u
    u = np.zeros(n_a, dtype=np.float64)
    state = np.zeros(n_a, dtype=np.int64)  # 0: free, +1: at +1, -1: at -1
    free_idx = np.empty(n_a, dtype=np.int64)
    grad = np.empty(n_a, dtype=np.float64)
    p_full = np.zeros(n_a, dtype=np.float64)

    max_iter = 6 * n_a + 12
    for _ in range(max_iter):
        for i in range(n_a):
            s = -g_vec[i]
            for j in range(n_a):
                s += h_mat[i, j] * u[j]
            grad[i] = s

        n_f = 0
        for i in range(n_a):
            if state[i] == 0:
                free_idx[n_f] = i
                n_f += 1

        for i in range(n_a):
            p_full[i] = 0.0

        p_max = 0.0
        if n_f > 0:
            h_ff = np.empty((n_f, n_f), dtype=np.float64)
            rhs_f = np.empty(n_f, dtype=np.float64)
            for a in range(n_f):
                ia = free_idx[a]
                rhs_f[a] = -grad[ia]
                for b in range(n_f):
                    ib = free_idx[b]
                    h_ff[a, b] = h_mat[ia, ib]
                h_ff[a, a] += 1e-14
            p_f = _solve_spd(h_ff, rhs_f, n_f)
            for a in range(n_f):
                ia = free_idx[a]
                val = p_f[a]
                p_full[ia] = val
                av = abs(val)
                if av > p_max:
                    p_max = av

        if p_max <= 1e-12:
            # Check KKT multipliers on active bounds
            best_i = -1
            best_viol = 1e-12
            for i in range(n_a):
                if state[i] == 1 and grad[i] > best_viol:
                    best_viol = grad[i]
                    best_i = i
                elif state[i] == -1 and -grad[i] > best_viol:
                    best_viol = -grad[i]
                    best_i = i
            if best_i < 0:
                break
            state[best_i] = 0
        else:
            alpha = 1.0
            block_i = -1
            block_bnd = 0
            for a in range(n_f):
                ia = free_idx[a]
                pi = p_full[ia]
                if pi > 1e-14:
                    step_i = (1.0 - u[ia]) / pi
                    if step_i < alpha:
                        alpha = step_i
                        block_i = ia
                        block_bnd = 1
                elif pi < -1e-14:
                    step_i = (-1.0 - u[ia]) / pi
                    if step_i < alpha:
                        alpha = step_i
                        block_i = ia
                        block_bnd = -1
            if alpha < 0.0:
                alpha = 0.0
            for a in range(n_f):
                ia = free_idx[a]
                u[ia] += alpha * p_full[ia]
                if u[ia] > 1.0:
                    u[ia] = 1.0
                elif u[ia] < -1.0:
                    u[ia] = -1.0
            if block_i >= 0:
                u[block_i] = float(block_bnd)
                state[block_i] = block_bnd

    for k in range(n_a):
        orig = active_idx[k]
        u_val = u_max[orig] * u[k]
        if orig < n_rw:
            u_rw[orig] = u_val
        else:
            u_mtq[orig - n_rw] = u_val

    return u_rw, u_mtq


@dataclass(slots=True)
class QPAllocator(Allocator):
    """Quadratic-programming combined RW + MTQ torque allocator."""

    kind: ClassVar[int] = ALLOC_QP
