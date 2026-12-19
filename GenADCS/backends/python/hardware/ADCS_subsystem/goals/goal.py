"""Base contract for compiled attitude-reference goals.

Goal kernels consume the coupled-dynamics state layout
``[q_body_from_inertial (4), omega_body (3), r_inertial (3), v_inertial (3)]``
and the compiled runtime used by the propagators. They return a scalar-first
Hamilton quaternion from inertial to body and the corresponding body-frame
angular rate, both as float64 arrays, or ``None`` for either component when
that reference is unspecified.

Python goal objects hold validated configuration. Their ``kernel`` is a Numba
dispatcher so the numerical reference calculation can run inside compiled
simulation loops without passing Python objects into nopython code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
from numba import njit
from numba.core.registry import CPUDispatcher

from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.shared import _runtime_spec as layout


class Goal(ABC):
    """Configured attitude goal with a compiled reference-generation kernel."""

    kernel: ClassVar[CPUDispatcher]

    @abstractmethod
    def reference(
        self, state: np.ndarray, epoch_jd: float, runtime: Any
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return desired attitude/rate; ``None`` means that component is unset."""

    def __call__(
        self, state: np.ndarray, epoch_jd: float, runtime: Any
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        return self.reference(state, epoch_jd, runtime)


def validate_reference_state(state: np.ndarray) -> np.ndarray:
    """Validate and return a spacecraft state with the canonical prefix."""
    value = np.asarray(state, dtype=np.float64)
    if value.ndim != 1 or value.size < layout.BASE_SIZE or not np.all(np.isfinite(value)):
        raise ValueError("goal state must have a finite 13-element spacecraft-state prefix")
    if np.linalg.norm(value[:4]) == 0.0:
        raise ValueError("goal state quaternion must be nonzero")
    return np.ascontiguousarray(value)


def validate_quaternion(quaternion: np.ndarray) -> np.ndarray:
    """Validate and normalize a scalar-first Hamilton quaternion."""
    value = np.asarray(quaternion, dtype=np.float64)
    if value.shape != (4,) or not np.all(np.isfinite(value)):
        raise ValueError("quaternion must be a finite 4-element vector")
    norm = np.linalg.norm(value)
    if norm == 0.0:
        raise ValueError("quaternion must be nonzero")
    return np.ascontiguousarray(value / norm)


def validate_vector(vector: np.ndarray, name: str = "vector") -> np.ndarray:
    """Validate and normalize a finite nonzero three-vector."""
    value = np.asarray(vector, dtype=np.float64)
    if value.shape != (3,) or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be a finite 3-element vector")
    norm = np.linalg.norm(value)
    if norm == 0.0:
        raise ValueError(f"{name} must be nonzero")
    return np.ascontiguousarray(value / norm)


@njit(cache=True, nogil=True, inline="always")
def shortest_arc_goal_quaternion(
    q_cur: np.ndarray,
    inertial_dir: np.ndarray,
    body_dir: np.ndarray,
) -> np.ndarray:
    """Return shortest-arc inertial-to-body quaternion aligning ``body_dir`` to ``inertial_dir``."""
    q_norm = np.linalg.norm(q_cur)
    q = q_cur / q_norm
    dcm_cur = quaternion_to_dcm(q)
    u_b = dcm_cur @ inertial_dir
    u_b_norm = np.linalg.norm(u_b)
    if u_b_norm > 0.0:
        u_b = u_b / u_b_norm

    c = np.dot(u_b, body_dir)
    v = np.cross(u_b, body_dir)
    # Near opposition the cross product is mostly rounding error; its part
    # along the boresight tilts the slew. Keep only the perpendicular part.
    v = v - np.dot(v, body_dir) * body_dir
    sin2 = np.dot(v, v)
    # Near opposition 1 + cos(theta) can round to zero while the axis
    # is still well resolved. Use sin²(theta) / (1 - cos(theta)) instead.
    tol = 4.0 * np.finfo(np.float64).eps
    if c < 0.0 and sin2 <= tol * tol:
        if abs(body_dir[0]) < 0.9:
            e = np.array([1.0, 0.0, 0.0])
        else:
            e = np.array([0.0, 1.0, 0.0])
        k = np.cross(body_dir, e)
        k /= np.linalg.norm(k)
        dq = np.array([0.0, k[0], k[1], k[2]])
    else:
        scalar = sin2 / (1.0 - c) if c < 0.0 else 1.0 + c
        dq = np.array([scalar, v[0], v[1], v[2]])
        dq /= np.linalg.norm(dq)

    w0, x0, y0, z0 = dq[0], dq[1], dq[2], dq[3]
    w1, x1, y1, z1 = q[0], q[1], q[2], q[3]
    q_goal = np.array(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ]
    )
    return q_goal / np.linalg.norm(q_goal)

