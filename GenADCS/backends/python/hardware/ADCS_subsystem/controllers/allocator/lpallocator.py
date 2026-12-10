"""Linear-programming (LP) combined reaction-wheel and magnetorquer torque allocator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numba import njit

from .allocator import ALLOC_LP, Allocator, check_combined_sizes


@njit(cache=True, nogil=True)
def _pivot(
    tableau: np.ndarray,
    basis: np.ndarray,
    m: int,
    n_active_cols: int,
    rhs_col: int,
    piv_r: int,
    piv_c: int,
) -> None:
    piv_val = tableau[piv_r, piv_c]
    for c in range(n_active_cols):
        tableau[piv_r, c] /= piv_val
    tableau[piv_r, rhs_col] /= piv_val
    tableau[piv_r, piv_c] = 1.0

    for r in range(m + 1):
        if r == piv_r:
            continue
        factor = tableau[r, piv_c]
        if abs(factor) <= 1e-15:
            continue
        for c in range(n_active_cols):
            tableau[r, c] -= factor * tableau[piv_r, c]
        tableau[r, rhs_col] -= factor * tableau[piv_r, rhs_col]
        tableau[r, piv_c] = 0.0

    basis[piv_r] = piv_c


@njit(cache=True, nogil=True)
def _run_simplex(
    tableau: np.ndarray,
    basis: np.ndarray,
    m: int,
    n_active_cols: int,
    rhs_col: int,
    art_start: int,
    max_iter: int = 250,
) -> None:
    tol = 1e-11
    for _ in range(max_iter):
        enter_c = -1
        for c in range(n_active_cols):
            if tableau[m, c] < -tol:
                enter_c = c
                break
        if enter_c < 0:
            break

        leave_r = -1
        best_ratio = 1e300
        best_basis = 1_000_000_000
        for r in range(m):
            if art_start >= 0 and basis[r] >= art_start:
                continue
            a_rc = tableau[r, enter_c]
            if a_rc > tol:
                rhs_val = tableau[r, rhs_col]
                if rhs_val < 0.0:
                    rhs_val = 0.0
                ratio = rhs_val / a_rc
                if ratio < best_ratio - 1e-12 or (
                    abs(ratio - best_ratio) <= 1e-12 and basis[r] < best_basis
                ):
                    best_ratio = ratio
                    leave_r = r
                    best_basis = basis[r]
        if leave_r < 0:
            break

        _pivot(tableau, basis, m, n_active_cols, rhs_col, leave_r, enter_c)


@njit(cache=True, nogil=True)
def _min_effort(
    m_norm: np.ndarray,
    b: np.ndarray,
    n_a: int,
) -> tuple[bool, np.ndarray]:
    """Minimize ``sum |y_k|`` subject to ``m_norm @ y = b`` and ``|y_k| <= 1``.

    Uses ``y = p - q`` with ``p, q >= 0`` and ``p_k + q_k <= 1``.
    Returns ``(ok, y)``; ``ok`` is False if Phase I finds no feasible point.
    """
    y = np.zeros(n_a, dtype=np.float64)

    # rows: 3 torque eqs + n_a bound eqs + 1 obj row
    # cols: p (n_a), q (n_a), bound slacks (n_a), 3 artificials, rhs
    m = n_a + 3
    n_non_art = 3 * n_a
    n_all_vars = n_non_art + 3
    rhs_col = n_all_vars
    tableau = np.zeros((m + 1, rhs_col + 1), dtype=np.float64)
    basis = np.empty(m, dtype=np.int64)

    for i in range(3):
        sgn = 1.0 if b[i] >= 0.0 else -1.0
        for k in range(n_a):
            tableau[i, k] = sgn * m_norm[i, k]
            tableau[i, n_a + k] = -sgn * m_norm[i, k]
        tableau[i, rhs_col] = sgn * b[i]
        art_col = n_non_art + i
        tableau[i, art_col] = 1.0
        basis[i] = art_col

    for k in range(n_a):
        r = 3 + k
        tableau[r, k] = 1.0
        tableau[r, n_a + k] = 1.0
        slack_col = 2 * n_a + k
        tableau[r, slack_col] = 1.0
        tableau[r, rhs_col] = 1.0
        basis[r] = slack_col

    # Phase I objective: minimize sum of artificial variables
    for c in range(n_non_art):
        tableau[m, c] = -(tableau[0, c] + tableau[1, c] + tableau[2, c])
    tableau[m, rhs_col] = -(
        tableau[0, rhs_col] + tableau[1, rhs_col] + tableau[2, rhs_col]
    )

    _run_simplex(tableau, basis, m, n_all_vars, rhs_col, -1)

    if tableau[m, rhs_col] < -1e-9:
        return False, y

    # Drive any zero-valued artificial variables out of the basis
    for r in range(m):
        if basis[r] >= n_non_art:
            piv_c = -1
            for c in range(n_non_art):
                if abs(tableau[r, c]) > 1e-11:
                    piv_c = c
                    break
            if piv_c >= 0:
                _pivot(tableau, basis, m, n_non_art, rhs_col, r, piv_c)

    # Phase II objective: minimize sum(p + q)
    for c in range(rhs_col + 1):
        tableau[m, c] = 0.0
    for c in range(2 * n_a):
        tableau[m, c] = 1.0
    for r in range(m):
        if basis[r] < 2 * n_a:
            for c in range(n_non_art):
                tableau[m, c] -= tableau[r, c]
            tableau[m, rhs_col] -= tableau[r, rhs_col]

    _run_simplex(tableau, basis, m, n_non_art, rhs_col, n_non_art)

    for r in range(m):
        j = basis[r]
        if j < n_a:
            y[j] += tableau[r, rhs_col]
        elif j < 2 * n_a:
            y[j - n_a] -= tableau[r, rhs_col]
    for k in range(n_a):
        if y[k] < -1.0:
            y[k] = -1.0
        elif y[k] > 1.0:
            y[k] = 1.0
    return True, y


@njit(cache=True, nogil=True)
def allocate_lp(
    tau_ref: np.ndarray,
    a_rw: np.ndarray,
    a_mtq: np.ndarray,
    b_body: np.ndarray,
    rw_max_torque: np.ndarray,
    mtq_max_dipole: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate reaction-wheel and magnetorquer commands via LP.

    Maximizes ``T in [0, ||tau_ref||]`` subject to::

        [A_rw  -[B]_x A_mtq] [u_rw; u_mtq] = T * (tau_ref / ||tau_ref||)
        |u_rw| <= rw_max_torque,  |u_mtq| <= mtq_max_dipole

    then, at that ``T``, minimizes the normalized effort
    ``sum |u_rw| / rw_max_torque + sum |u_mtq| / mtq_max_dipole`` so that
    redundant actuators are not driven to their limits.

    Returns ``(u_rw, u_mtq)`` and returns zeros if infeasible or ``tau_ref == 0``.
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

    # Tableau dimensions:
    # rows: 3 torque eqs + n_a upper-bound eqs for x + 1 upper-bound eq for T + 1 obj row
    m = n_a + 4
    n_non_art = 2 * n_a + 2
    n_all_vars = n_non_art + 3
    rhs_col = n_all_vars
    tableau = np.zeros((m + 1, rhs_col + 1), dtype=np.float64)
    basis = np.empty(m, dtype=np.int64)

    for i in range(3):
        rhs_i = 0.0
        for k in range(n_a):
            rhs_i += m_scaled[i, active_idx[k]] / scale
        if rhs_i >= 0.0:
            for k in range(n_a):
                tableau[i, k] = m_scaled[i, active_idx[k]] / scale
            tableau[i, n_a] = -tau_ref[i] / scale
            tableau[i, rhs_col] = rhs_i
        else:
            for k in range(n_a):
                tableau[i, k] = -m_scaled[i, active_idx[k]] / scale
            tableau[i, n_a] = tau_ref[i] / scale
            tableau[i, rhs_col] = -rhs_i
        art_col = n_non_art + i
        tableau[i, art_col] = 1.0
        basis[i] = art_col

    for k in range(n_a):
        r = 3 + k
        tableau[r, k] = 1.0
        slack_col = n_a + 1 + k
        tableau[r, slack_col] = 1.0
        tableau[r, rhs_col] = 2.0
        basis[r] = slack_col

    r_t = 3 + n_a
    tableau[r_t, n_a] = 1.0
    slack_t = 2 * n_a + 1
    tableau[r_t, slack_t] = 1.0
    tableau[r_t, rhs_col] = 1.0
    basis[r_t] = slack_t

    # Phase I objective: minimize sum of artificial variables
    for c in range(n_non_art):
        tableau[m, c] = -(tableau[0, c] + tableau[1, c] + tableau[2, c])
    tableau[m, rhs_col] = -(
        tableau[0, rhs_col] + tableau[1, rhs_col] + tableau[2, rhs_col]
    )

    _run_simplex(tableau, basis, m, n_all_vars, rhs_col, -1)

    if tableau[m, rhs_col] < -1e-9:
        return u_rw, u_mtq

    # Drive any zero-valued artificial variables out of the basis
    for r in range(m):
        if basis[r] >= n_non_art:
            piv_c = -1
            for c in range(n_non_art):
                if abs(tableau[r, c]) > 1e-11:
                    piv_c = c
                    break
            if piv_c >= 0:
                _pivot(tableau, basis, m, n_non_art, rhs_col, r, piv_c)

    # Phase II objective: maximize T_tilde (minimize -T_tilde)
    for c in range(rhs_col + 1):
        tableau[m, c] = 0.0
    tableau[m, n_a] = -1.0
    for r in range(m):
        if basis[r] == n_a:
            for c in range(n_non_art):
                tableau[m, c] += tableau[r, c]
            tableau[m, rhs_col] += tableau[r, rhs_col]
            break

    _run_simplex(tableau, basis, m, n_non_art, rhs_col, n_non_art)

    t_norm_val = 0.0
    for r in range(m):
        if basis[r] == n_a:
            t_norm_val = tableau[r, rhs_col]
            break

    if t_norm_val <= 1e-11:
        return u_rw, u_mtq

    # Secondary objective at the optimal T: minimum normalized effort
    m_norm = np.empty((3, n_a), dtype=np.float64)
    for k in range(n_a):
        for i in range(3):
            m_norm[i, k] = m_scaled[i, active_idx[k]] / scale
    b_eff = np.empty(3, dtype=np.float64)
    for i in range(3):
        b_eff[i] = t_norm_val * tau_ref[i] / scale
    ok_eff, y_eff = _min_effort(m_norm, b_eff, n_a)

    for k in range(n_a):
        if ok_eff:
            y_k = y_eff[k]
        else:
            x_k = 0.0
            for r in range(m):
                if basis[r] == k:
                    x_k = tableau[r, rhs_col]
                    break
            if x_k < 0.0:
                x_k = 0.0
            elif x_k > 2.0:
                x_k = 2.0
            y_k = x_k - 1.0
        orig = active_idx[k]
        u_val = u_max[orig] * y_k
        if orig < n_rw:
            u_rw[orig] = u_val
        else:
            u_mtq[orig - n_rw] = u_val

    return u_rw, u_mtq


@dataclass(slots=True)
class LPAllocator(Allocator):
    """Linear-programming combined RW + MTQ torque allocator."""

    kind: ClassVar[int] = ALLOC_LP
