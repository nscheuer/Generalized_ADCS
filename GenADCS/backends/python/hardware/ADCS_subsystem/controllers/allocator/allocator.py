"""Base class and shared saturation helper for reaction-wheel torque allocators."""

from __future__ import annotations

from abc import ABC
from typing import ClassVar

import numpy as np
from numba import njit

ALLOC_L2 = 0
ALLOC_LINFINITY = 1
ALLOC_LP = 2
ALLOC_QP = 3
ALLOC_QPW = 4
ALLOC_QPG = 5


@njit(cache=True)
def check_nullspace_sizes(
    n_w: int,
    null_proj: np.ndarray,
    u_0: np.ndarray,
    max_torque: np.ndarray,
) -> None:
    """Raise ``ValueError`` unless the null-space inputs match ``n_w`` wheels."""
    if null_proj.shape[0] != n_w:
        raise ValueError("null_proj must have one row per wheel")
    if null_proj.shape[1] != u_0.size:
        raise ValueError("null_proj must have one column per entry of u_0")
    if max_torque.size != n_w:
        raise ValueError("max_torque must have one entry per wheel")


@njit(cache=True)
def check_combined_sizes(
    tau_ref: np.ndarray,
    a_rw: np.ndarray,
    a_mtq: np.ndarray,
    b_body: np.ndarray,
    rw_max_torque: np.ndarray,
    mtq_max_dipole: np.ndarray,
) -> None:
    """Raise ``ValueError`` unless the LP/QP allocator inputs have matching sizes."""
    if tau_ref.size != 3:
        raise ValueError("tau_ref must have 3 entries")
    if b_body.size != 3:
        raise ValueError("b_body must have 3 entries")
    if a_rw.shape[0] != 3:
        raise ValueError("a_rw must have 3 rows")
    if a_mtq.shape[0] != 3:
        raise ValueError("a_mtq must have 3 rows")
    if rw_max_torque.size != a_rw.shape[1]:
        raise ValueError(
            "rw_max_torque must have one entry per column of a_rw"
        )
    if mtq_max_dipole.size != a_mtq.shape[1]:
        raise ValueError(
            "mtq_max_dipole must have one entry per column of a_mtq"
        )


@njit(cache=True, inline="always")
def saturate_wheels(u_rw: np.ndarray, max_torque: np.ndarray) -> np.ndarray:
    """Clamp wheel torque commands to per-wheel limits."""
    for i in range(u_rw.size):
        lim = max_torque[i]
        if u_rw[i] > lim:
            u_rw[i] = lim
        elif u_rw[i] < -lim:
            u_rw[i] = -lim
    return u_rw


@njit(cache=True, inline="always")
def apply_nullspace_desaturation(
    u_ctrl: np.ndarray,
    u_null: np.ndarray,
    max_torque: np.ndarray,
) -> np.ndarray:
    """Add ``alpha * u_null`` with largest ``alpha in [0, 1]`` within wheel limits.

    Scaling ``u_null`` uniformly preserves ``A @ (u_ctrl + alpha * u_null) == A @ u_ctrl``
    and avoids asymmetric clipping that would introduce unintended body torque.
    If ``u_ctrl`` already exceeds any wheel limit, ``alpha = 0`` and ``u_ctrl`` is saturated.
    """
    n_w = u_ctrl.size
    alpha = 1.0
    for i in range(n_w):
        lim = max_torque[i]
        uc = u_ctrl[i]
        if abs(uc) > lim:
            alpha = 0.0
            break
        d = u_null[i]
        if d > 1e-15:
            bound = (lim - uc) / d
            if bound < alpha:
                alpha = bound
        elif d < -1e-15:
            bound = (lim + uc) / (-d)
            if bound < alpha:
                alpha = bound
    if alpha < 0.0:
        alpha = 0.0
    u_rw = u_ctrl + alpha * u_null
    return saturate_wheels(u_rw, max_torque)


@njit(cache=True)
def desaturate_nullspace(
    u_rw: np.ndarray,
    null_basis: np.ndarray,
    null_proj: np.ndarray,
    u_0: np.ndarray,
    max_torque: np.ndarray,
) -> np.ndarray:
    """Apply constraint-aware null-space desaturation while preserving net torque."""
    n_rw = u_rw.size
    if null_basis.shape[0] != n_rw:
        raise ValueError("null_basis must have one row per wheel")
    check_nullspace_sizes(n_rw, null_proj, u_0, max_torque)
    r = null_basis.shape[1]
    if n_rw == 0 or r == 0 or u_0.size == 0:
        return u_rw
    u_null = null_proj @ u_0
    max_u_null = 0.0
    for i in range(n_rw):
        val = abs(u_null[i])
        if val > max_u_null:
            max_u_null = val
    if max_u_null <= 1e-15:
        return u_rw

    within_bounds = True
    for i in range(n_rw):
        if abs(u_rw[i] + u_null[i]) > max_torque[i]:
            within_bounds = False
            break
    if within_bounds:
        return u_rw + u_null

    if r == 1:
        z_des = 0.0
        for i in range(n_rw):
            z_des += null_basis[i, 0] * u_0[i]
        z_lo = -1e300
        z_hi = 1e300
        for i in range(n_rw):
            lim = max_torque[i]
            if lim <= 0.0:
                continue
            vi = null_basis[i, 0]
            if abs(vi) <= 1e-12:
                continue
            lo_i = (-lim - u_rw[i]) / vi
            hi_i = (lim - u_rw[i]) / vi
            if lo_i > hi_i:
                tmp = lo_i
                lo_i = hi_i
                hi_i = tmp
            if lo_i > z_lo:
                z_lo = lo_i
            if hi_i < z_hi:
                z_hi = hi_i
        if z_lo > 0.0:
            z_lo = 0.0
        if z_hi < 0.0:
            z_hi = 0.0
        z_star = z_des
        if z_star < z_lo:
            z_star = z_lo
        elif z_star > z_hi:
            z_star = z_hi
        out = u_rw + z_star * null_basis[:, 0]
        return saturate_wheels(out, max_torque)

    alpha = 1.0
    for i in range(n_rw):
        lim = max_torque[i]
        if lim <= 0.0:
            continue
        ui = u_null[i]
        if ui > 1e-15:
            cand = (lim - u_rw[i]) / ui
            if cand < 0.0:
                cand = 0.0
            if cand < alpha:
                alpha = cand
        elif ui < -1e-15:
            cand = (-lim - u_rw[i]) / ui
            if cand < 0.0:
                cand = 0.0
            if cand < alpha:
                alpha = cand
    out = u_rw + alpha * u_null
    return saturate_wheels(out, max_torque)


class Allocator(ABC):
    """Base class for reaction-wheel torque allocators."""

    kind: ClassVar[int]

    def to_params(self) -> np.ndarray:
        """Return the allocator's one compiled parameter (``0.0`` when it has none)."""
        return np.zeros(1, dtype=np.float64)
