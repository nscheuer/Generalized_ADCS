"""High-precision numerical Jacobians for checking analytic derivatives.

The reference for every analytic Jacobian in GenADCS (issue #882). It uses
``numdifftools`` (a dev dependency): central differences over a sequence of
steps, combined by Richardson extrapolation, with the best step chosen from
the error estimates. On smooth, well-scaled functions this gives about 12 to
14 correct digits, against about 8 for one central difference with a 1e-7
step (rounding of order ``eps / 1e-7``).

Functions on the attitude manifold are differentiated as functions of a
tangent vector:

* ``left_attitude_jacobian``: ``f(Exp(e) * q)`` at ``e = 0``, the left
  (body-frame) error of the attitude filters, ``q_true = Exp(e) * q_hat``;
* ``right_attitude_jacobian``: ``f(q * Exp(e))``;
* ``quaternion_jacobian``: ``f(q / |q|)`` in the four raw components, the
  seven-state EKF convention (a change along ``q`` gives zero).

Quaternions are scalar first and Hamilton (``R(p q) = R(p) R(q)``), as in
GenADCS. The helpers are written in numpy, independent of the GenADCS code.
"""

from __future__ import annotations

from collections.abc import Callable

import numdifftools as nd  # pyright: ignore[reportMissingTypeStubs]
import numpy as np

Function = Callable[[np.ndarray], np.ndarray | float]


def jacobian(function: Function, x: np.ndarray) -> np.ndarray:
    """Jacobian ``d function / d x`` at ``x``, always two-dimensional.

    A scalar or vector result gives one row per output. numdifftools picks
    the steps (from about 1e-6 upwards for a point of order one) and keeps
    the estimate with the smallest error, so ``function`` must be smooth and
    defined within a few 1e-3 of ``x``.
    """
    x = np.asarray(x, dtype=float)
    rows = np.atleast_1d(np.asarray(function(x), dtype=float)).size

    def wrapped(point: np.ndarray) -> np.ndarray:
        return np.atleast_1d(np.asarray(function(point), dtype=float))

    estimator = nd.Jacobian(wrapped, method="central")
    return np.asarray(estimator(x), dtype=float).reshape(rows, x.size)


def quaternion_multiply(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product ``p q`` of scalar-first quaternions."""
    return np.concatenate(
        (
            [p[0] * q[0] - np.dot(p[1:], q[1:])],
            p[0] * q[1:] + q[0] * p[1:] + np.cross(p[1:], q[1:]),
        )
    )


def quaternion_exp(vector: np.ndarray) -> np.ndarray:
    """Unit quaternion ``Exp(v)`` of a rotation vector in radians."""
    angle = float(np.linalg.norm(vector))
    if angle == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.concatenate(([np.cos(0.5 * angle)], vector * (np.sin(0.5 * angle) / angle)))


def left_attitude_jacobian(
    function: Callable[[np.ndarray], np.ndarray | float],
    q: np.ndarray,
) -> np.ndarray:
    """Jacobian of ``function(Exp(e) q)`` with respect to ``e`` at zero."""
    q = np.asarray(q, dtype=float)
    return jacobian(
        lambda e: function(quaternion_multiply(quaternion_exp(e), q)),
        np.zeros(3),
    )


def right_attitude_jacobian(
    function: Callable[[np.ndarray], np.ndarray | float],
    q: np.ndarray,
) -> np.ndarray:
    """Jacobian of ``function(q Exp(e))`` with respect to ``e`` at zero."""
    q = np.asarray(q, dtype=float)
    return jacobian(
        lambda e: function(quaternion_multiply(q, quaternion_exp(e))),
        np.zeros(3),
    )


def quaternion_jacobian(
    function: Callable[[np.ndarray], np.ndarray | float],
    q: np.ndarray,
) -> np.ndarray:
    """Jacobian of ``function(x / |x|)`` in the four components ``x`` at ``q``."""
    return jacobian(
        lambda x: function(x / np.linalg.norm(x)),
        np.asarray(q, dtype=float),
    )


def random_quaternion(rng: np.random.Generator) -> np.ndarray:
    """Uniformly distributed unit quaternion with a positive scalar part."""
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q


def relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    """Largest entry of ``actual - expected`` over the largest of ``expected``.

    The scale is the whole matrix, so a small entry is not judged on its
    own: the rounding of a difference is set by the largest terms.
    """
    scale = float(np.max(np.abs(expected)))
    error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    return error / scale if scale > 0.0 else error
