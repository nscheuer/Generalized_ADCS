"""L-infinity (min-max) reaction-wheel torque allocator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numba import njit

from .allocator import (
    ALLOC_LINFINITY,
    Allocator,
    apply_nullspace_desaturation,
    check_nullspace_sizes,
    saturate_wheels,
)
from .lpallocator import allocate_lp


@njit(cache=True)
def _bounded_candidate(u, u_base, a_pinv, null_proj, max_torque):
    """Recover a feasible torque before clipping, minimizing peak fractional load."""
    # B = (A+)^T has the same null space as A. For B v = s B u_base,
    # u_base.T v = s ||u_base||^2, so the box gives an upper bound on s.
    norm_sq = np.dot(u_base, u_base)
    support = np.dot(np.abs(u_base), max_torque)
    if norm_sq == 0.0 or support < norm_sq or not np.isfinite(support):
        return u
    axes = a_pinv.T
    target = (support / norm_sq) * (axes @ u_base)
    peak, _ = allocate_lp(
        target, axes, np.empty((3, 0)), np.zeros(3), max_torque, np.empty(0)
    )
    # Scale the boundary point back to the request. Keep the original
    # saturation policy when the request is infeasible or the solve failed.
    gain = np.dot(peak, u_base) / norm_sq
    if gain >= 1.0 - 1e-12:
        trial = peak / max(gain, 1.0)
        delta = trial - u_base
        if np.linalg.norm(delta - null_proj @ delta) <= 1e-10 * np.sqrt(norm_sq):
            return trial
    return u


@njit(cache=True, nogil=True)
def allocate_linfinity(
    tau_c: np.ndarray,
    a_pinv: np.ndarray,
    null_basis: np.ndarray,
    null_proj: np.ndarray,
    u_0: np.ndarray,
    max_torque: np.ndarray,
) -> np.ndarray:
    """Fast L-infinity (min-max) torque allocation + nullspace desaturation."""
    if tau_c.size != 3:
        raise ValueError("tau_c must have 3 entries")
    if a_pinv.shape[1] != 3:
        raise ValueError("a_pinv must have 3 columns")
    if null_basis.shape[0] != a_pinv.shape[0]:
        raise ValueError("null_basis must have one row per wheel")
    check_nullspace_sizes(a_pinv.shape[0], null_proj, u_0, max_torque)
    u_base = a_pinv @ tau_c
    r = null_basis.shape[1]
    if r == 0:
        return saturate_wheels(u_base, max_torque)

    n_w = u_base.size
    if r == 1:
        v = null_basis[:, 0]
        best_u = u_base.copy()
        best_max = 0.0
        for i in range(n_w):
            a = abs(best_u[i])
            if a > best_max:
                best_max = a
        for i in range(n_w):
            for j in range(i + 1, n_w):
                for sgn in (1.0, -1.0):
                    denom = v[i] - sgn * v[j]
                    if abs(denom) > 1e-12:
                        z = -(u_base[i] - sgn * u_base[j]) / denom
                        cand_max = 0.0
                        for k in range(n_w):
                            a = abs(u_base[k] + z * v[k])
                            if a > cand_max:
                                cand_max = a
                        if cand_max < best_max:
                            best_max = cand_max
                            best_u = u_base + z * v
        u = best_u
    else:
        # General r >= 2: subgradient minimization of ||u_base + V z||_inf,
        # tracking best_u so result is guaranteed <= ||u_base||_inf.
        z = np.zeros(r, dtype=np.float64)
        basis = np.ascontiguousarray(null_basis)  # callers may pass a slice
        u = u_base.copy()
        best_u = u_base.copy()
        best_max = 0.0
        for i in range(n_w):
            a = abs(best_u[i])
            if a > best_max:
                best_max = a
        for it in range(40):
            k_max = 0
            u_max = abs(u[0])
            for i in range(1, n_w):
                a = abs(u[i])
                if a > u_max:
                    u_max = a
                    k_max = i
            if u_max < best_max:
                best_max = u_max
                best_u = u.copy()
            sgn = 1.0 if u[k_max] >= 0.0 else -1.0
            g = sgn * null_basis[k_max, :]
            g_norm = np.sqrt(np.dot(g, g))
            if g_norm <= 1e-12:
                break
            step = (0.4 * best_max / np.sqrt(float(it + 1))) / g_norm
            z = z - step * g
            u = u_base + basis @ z
        u = best_u

    for i in range(n_w):
        if abs(u[i]) > max_torque[i]:
            u = _bounded_candidate(u, u_base, a_pinv, null_proj, max_torque)
            break
    u_null = null_proj @ u_0
    return apply_nullspace_desaturation(u, u_null, max_torque)


@dataclass(slots=True)
class LInfinityAllocator(Allocator):
    """Minimum-L-infinity-norm (min-max wheel torque) allocator.

    If the fast candidate exceeds a limit, try minimizing the maximum
    fraction of each wheel's available torque before resorting to clipping.
    """

    kind: ClassVar[int] = ALLOC_LINFINITY
