"""Innovation-covariance solve and singularity test shared by every attitude filter.

The C++ (``innovation.hpp``) and Rust (``innovation.rs``) backends implement the
same singularity tests with the same loops, so all backends accept and reject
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
"""

import numpy as np
from numba import njit, objmode

from GenADCS.backends.shared.skipped_updates import warn_skipped_update

INNOVATION_PIVOT_TOLERANCE = 1e-12


# Not nogil: the warning needs the GIL. A simulation counts skips instead.
@njit(cache=True)
def report_skipped_update(sensor: int) -> None:
    """Warn that a direct filter step could not use the reading of ``sensor``."""
    with objmode():
        warn_skipped_update(sensor)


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
    return float(np.dot(residual, np.ascontiguousarray(x[:, 0])))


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


@njit(cache=True, nogil=True, inline="always")
def whiten_in_place(s_z: np.ndarray, rhs: np.ndarray) -> None:
    """Solve S_z x = rhs in place after the lower factor passes sqrt_factor_singular.

    Plain forward substitution with no test of ``rhs``: a non-finite entry
    gives a non-finite result, with Numba on and off. ``srukf_gain`` tests the
    finished gain once.
    """
    for i in range(s_z.shape[0]):
        value = rhs[i]
        for j in range(i):
            value -= s_z[i, j] * rhs[j]
        rhs[i] = value / s_z[i, i]


@njit(cache=True, nogil=True)
def magnetic_projection(
    expected: np.ndarray,
    observed: np.ndarray,
    bias: np.ndarray,
    saturation: float,
    chol: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Condition an unsaturated, fixed-bias magnetometer on its radial noise.

    For the field direction u, u.T H = 0. Project H onto a transverse basis B.
    Before projecting the residual subtract its noise regression on u.T e:
    T = B - (B R u / (u.T R u)) u.T. Use R = L L.T in factored form to keep
    the conditional covariance positive semidefinite. No inverse of L is needed.
    """
    if np.any(np.abs(expected) >= saturation) or np.any(np.abs(observed) >= saturation):
        return None
    field = expected - bias
    norm = np.linalg.norm(field)
    if not norm > 0.0:
        return None
    u = field / norm
    axis = np.zeros(3)
    axis[np.argmin(np.abs(u))] = 1.0
    basis = np.empty((2, 3))
    tangent = np.cross(u, axis)
    basis[0] = tangent / np.linalg.norm(tangent)
    basis[1] = np.cross(u, basis[0])
    factor = np.ascontiguousarray(chol)
    radial = factor.T @ u
    variance = np.dot(radial, radial)
    transform = basis.copy()
    if variance > 0.0:
        transform -= np.outer((basis @ factor @ radial) / variance, u)
    noise = transform @ factor
    return basis, transform, noise @ noise.T, u, variance


@njit(cache=True, nogil=True)
def attitude_nees(p: np.ndarray, error: np.ndarray) -> float:
    """Six-state NEES. Test relative pivots as for innovations, then whiten once."""
    lower = np.zeros((6, 6))
    z = np.empty(6)
    score = 0.0
    for i in range(6):
        if not np.isfinite(p[i, i]) or p[i, i] <= 0.0:
            return np.nan
        value = error[i]
        for j in range(i + 1):
            pivot = 0.5 * p[i, j] + 0.5 * p[j, i] if i != j else p[i, i]
            for k in range(j):
                pivot -= lower[i, k] * lower[j, k]
            if i == j:
                if not (pivot / p[i, i] > INNOVATION_PIVOT_TOLERANCE):
                    return np.nan
                lower[i, i] = np.sqrt(pivot)
            else:
                lower[i, j] = pivot / lower[j, j]
                value -= lower[i, j] * z[j]
        z[i] = value / lower[i, i]
        score += z[i] * z[i]
    return score
