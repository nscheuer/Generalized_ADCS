"""Innovation-covariance solve and singularity test shared by every attitude filter.

The C++ (``innovation.hpp``) and Rust (``innovation.rs``) backends implement the
same three functions with the same loops, so all backends accept and reject
the same innovation covariances.

Singularity test. ``S`` is first equilibrated, ``S_hat = D S D`` with
``D = diag(S)^(-1/2)``, so the test does not depend on the units of the
stacked measurements. ``S_hat`` has a unit diagonal, and its Cholesky pivots
(without pivoting) lie in ``(0, 1]``; each pivot is the fraction of a
measurement's variance that the earlier rows do not already explain. ``S`` is
treated as singular when it is non-finite, has a non-positive diagonal entry,
or has a pivot at or below ``INNOVATION_PIVOT_TOLERANCE`` (1e-12, about
4500 machine epsilons): that direction is then known to fewer than about four
significant digits, and solving with it amplifies rounding error by more than
1e12.

Null-direction term. A magnetometer (any width-3 direction reading) cannot
see a rotation about the measured vector itself, so its Jacobian has a left
null vector ``u`` (along the predicted field) with ``H^T u = 0``. Then
``S = H P H^T + R`` is only as large as ``R`` along ``u``, and a precise
sensor makes ``S`` numerically singular. In exact arithmetic the gain on the
two observable axes does not depend on the variance along ``u`` when ``R`` is
isotropic (the QUEST measurement model of Shuster and Oh 1981; Shuster 1990;
Markley and Crassidis 2014), so the filters add ``0.5 * tr(H P H^T) u u^T`` to the ``S``
used for the gain. The covariance update keeps the true ``R``.
"""

import numpy as np
from numba import njit

INNOVATION_PIVOT_TOLERANCE = 1e-12
NULL_DIRECTION_TOLERANCE = 1e-6


@njit(cache=True, nogil=True)
def innovation_solve(s: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, bool]:
    """Solve ``s x = b`` (``b`` is ``n x k``); return ``(x, ok)``.

    ``ok`` is False, and ``x`` is zero, when ``s`` fails the shared
    singularity test described in the module docstring.
    """
    n = s.shape[0]
    cols = b.shape[1]
    x = np.zeros((n, cols))
    for i in range(n):
        for j in range(n):
            if not np.isfinite(s[i, j]):
                return x, False
    scale = np.empty(n)
    for i in range(n):
        if not s[i, i] > 0.0:
            return x, False
        scale[i] = 1.0 / np.sqrt(s[i, i])
    lower = np.zeros((n, n))
    for j in range(n):
        pivot = 1.0
        for k in range(j):
            pivot -= lower[j, k] * lower[j, k]
        if not pivot > INNOVATION_PIVOT_TOLERANCE:
            return x, False
        lower[j, j] = np.sqrt(pivot)
        for i in range(j + 1, n):
            value = 0.5 * (s[i, j] + s[j, i]) * scale[i] * scale[j]
            for k in range(j):
                value -= lower[i, k] * lower[j, k]
            lower[i, j] = value / lower[j, j]
    for c in range(cols):
        y = np.empty(n)
        for i in range(n):
            value = scale[i] * b[i, c]
            for k in range(i):
                value -= lower[i, k] * y[k]
            y[i] = value / lower[i, i]
        for i in range(n - 1, -1, -1):
            value = y[i]
            for k in range(i + 1, n):
                value -= lower[k, i] * x[k, c]
            x[i, c] = value / lower[i, i]
        for i in range(n):
            x[i, c] *= scale[i]
    return x, True


@njit(cache=True, nogil=True)
def innovation_nis(s: np.ndarray, residual: np.ndarray) -> float:
    """``residual^T s^-1 residual``, or NaN when ``s`` fails the shared test."""
    n = residual.shape[0]
    rhs = np.empty((n, 1))
    rhs[:, 0] = residual
    x, ok = innovation_solve(s, rhs)
    if not ok:
        return np.nan
    return float(np.dot(residual, x[:, 0]))


@njit(cache=True, nogil=True)
def sqrt_factor_singular(s_z: np.ndarray) -> bool:
    """Shared test for ``S = s_z s_z^T`` given a lower-triangular factor ``s_z``.

    Row ``i`` of ``s_z`` gives ``S_ii``, and ``s_z[i, i]**2 / S_ii`` is the
    equilibrated Cholesky pivot that ``innovation_solve`` would test.
    """
    m = s_z.shape[0]
    for i in range(m):
        diagonal = 0.0
        for j in range(i + 1):
            if not np.isfinite(s_z[i, j]):
                return True
            diagonal += s_z[i, j] * s_z[i, j]
        if not diagonal > 0.0:
            return True
        if not s_z[i, i] * s_z[i, i] / diagonal > INNOVATION_PIVOT_TOLERANCE:
            return True
    return False


@njit(cache=True, nogil=True)
def _null_direction(h: np.ndarray) -> tuple[np.ndarray, bool]:
    """Unit left null vector ``u`` of the 3 x n matrix ``h``, if it has one.

    ``u`` is the normalised largest cross product of two columns of ``h``;
    it counts only when ``|h^T u| <= NULL_DIRECTION_TOLERANCE * |h|_F``.
    """
    n = h.shape[1]
    best = 0.0
    u = np.zeros(3)
    for j in range(n):
        for k in range(j + 1, n):
            c0 = h[1, j] * h[2, k] - h[2, j] * h[1, k]
            c1 = h[2, j] * h[0, k] - h[0, j] * h[2, k]
            c2 = h[0, j] * h[1, k] - h[1, j] * h[0, k]
            norm = np.sqrt(c0 * c0 + c1 * c1 + c2 * c2)
            if norm > best:
                best = norm
                u[0], u[1], u[2] = c0, c1, c2
    if not best > 0.0 or not np.isfinite(best):
        return u, False
    u /= best
    h_norm = 0.0
    projection = 0.0
    for j in range(n):
        column = u[0] * h[0, j] + u[1] * h[1, j] + u[2] * h[2, j]
        projection += column * column
        h_norm += h[0, j] * h[0, j] + h[1, j] * h[1, j] + h[2, j] * h[2, j]
    return u, bool(np.sqrt(projection) <= NULL_DIRECTION_TOLERANCE * np.sqrt(h_norm))


@njit(cache=True, nogil=True)
def null_direction_covariance(s: np.ndarray, h: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Return ``s`` plus ``0.5 * tr(h p h^T) u u^T`` when the width-3 Jacobian
    ``h`` has a left null vector ``u`` (see ``_null_direction``); otherwise
    (or for any other width) return ``s`` unchanged."""
    if h.shape[0] != 3:
        return s
    u, found = _null_direction(h)
    if not found:
        return s
    hph = h @ p @ h.T
    alpha = 0.5 * (hph[0, 0] + hph[1, 1] + hph[2, 2])
    return s + alpha * np.outer(u, u)
