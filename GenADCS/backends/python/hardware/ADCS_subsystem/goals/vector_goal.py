"""Attitude reference aligning one body axis with an inertial direction."""

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import dcm_to_quaternion
from GenADCS.backends.shared import _runtime_spec as layout
from .goal import Goal, shortest_arc_goal_quaternion, validate_reference_state, validate_vector


@njit(cache=True, nogil=True)
def fixed_attitude(
    inertial_axis: np.ndarray,
    body_axis: np.ndarray,
    inertial_roll: np.ndarray,
    body_roll: np.ndarray,
) -> np.ndarray:
    """Resolve roll by aligning the two right-handed triads."""
    i0 = inertial_axis
    i1 = inertial_roll - np.dot(inertial_roll, i0) * i0
    i1 /= np.linalg.norm(i1)
    i2 = np.cross(i0, i1)
    b0 = body_axis
    b1 = body_roll - np.dot(body_roll, b0) * b0
    b1 /= np.linalg.norm(b1)
    b2 = np.cross(b0, b1)
    inertial_basis = np.column_stack((i0, i1, i2))
    body_basis = np.column_stack((b0, b1, b2))
    return dcm_to_quaternion(body_basis @ inertial_basis.T)


@njit(cache=True, nogil=True)
def _vector_reference(
    state: np.ndarray,
    epoch_jd: float,
    runtime: object,
    inertial_axis: np.ndarray,
    body_axis: np.ndarray,
    inertial_roll: np.ndarray,
    body_roll: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    return fixed_attitude(inertial_axis, body_axis, inertial_roll, body_roll), np.zeros(3)


@njit(cache=True, nogil=True)
def _vector_boresight_reference(
    state: np.ndarray, inertial_axis: np.ndarray, body_axis: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Align ``body_axis`` to ``inertial_axis`` via shortest-arc rotation (2-DOF)."""
    return shortest_arc_goal_quaternion(
        state[layout.QUATERNION], inertial_axis, body_axis
    ), np.zeros(3)


class VectorGoal(Goal):
    """Align ``body_axis`` to ``inertial_vector``, optionally constraining roll.

    By default ``constrain_roll=False``, which aligns ``body_axis`` to
    ``inertial_vector`` via the shortest-arc rotation from the current
    attitude without generating a 3rd-axis roll torque. When
    ``constrain_roll=True``, ``inertial_roll`` and ``body_roll`` resolve roll
    (defaulting to +X in each frame).
    """

    kernel = staticmethod(_vector_reference)

    def __init__(self, inertial_vector, body_axis=(0.0, 0.0, 1.0), *,
                 inertial_roll=None, body_roll=None, constrain_roll: bool = False):
        if not isinstance(constrain_roll, bool):
            raise TypeError("constrain_roll must be a bool")
        self.constrain_roll = constrain_roll
        self.inertial_vector = validate_vector(inertial_vector, "inertial_vector")
        self.body_axis = validate_vector(body_axis, "body_axis")

        if inertial_roll is not None:
            self.inertial_roll = validate_vector(inertial_roll, "inertial_roll")
            if abs(np.dot(self.inertial_vector, self.inertial_roll)) > 1.0 - 1e-10:
                raise ValueError("inertial_roll must not be parallel to inertial_vector")
        elif constrain_roll:
            self.inertial_roll = validate_vector((1.0, 0.0, 0.0), "inertial_roll")
            if abs(np.dot(self.inertial_vector, self.inertial_roll)) > 1.0 - 1e-10:
                raise ValueError("inertial_roll must not be parallel to inertial_vector")
        else:
            self.inertial_roll = None

        if body_roll is not None:
            self.body_roll = validate_vector(body_roll, "body_roll")
            if abs(np.dot(self.body_axis, self.body_roll)) > 1.0 - 1e-10:
                raise ValueError("body_roll must not be parallel to body_axis")
        elif constrain_roll:
            self.body_roll = validate_vector((1.0, 0.0, 0.0), "body_roll")
            if abs(np.dot(self.body_axis, self.body_roll)) > 1.0 - 1e-10:
                raise ValueError("body_roll must not be parallel to body_axis")
        else:
            self.body_roll = None

    def reference(self, state, epoch_jd, runtime):
        value = validate_reference_state(state)
        if self.constrain_roll:
            q, _ = self.kernel(value, float(epoch_jd), runtime, self.inertial_vector,
                               self.body_axis, self.inertial_roll, self.body_roll)
            return q, np.zeros(3)
        q, _ = _vector_boresight_reference(value, self.inertial_vector, self.body_axis)
        return q, np.zeros(3)


vectorgoal = VectorGoal
