"""Attitude reference from two vector correspondences."""

import numpy as np
from numba import njit

from .goal import Goal, validate_reference_state, validate_vector
from .vector_goal import fixed_attitude


@njit(cache=True, nogil=True)
def _two_vector_reference(
    state: np.ndarray,
    epoch_jd: float,
    runtime: object,
    inertial_first: np.ndarray,
    inertial_second: np.ndarray,
    body_first: np.ndarray,
    body_second: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    q = fixed_attitude(inertial_first, body_first, inertial_second, body_second)
    return q, np.zeros(3)


class TwoVectorGoal(Goal):
    """Track two nonparallel inertial-to-body vector correspondences."""

    kernel = staticmethod(_two_vector_reference)

    def __init__(self, inertial_vectors, body_vectors):
        inertial = np.asarray(inertial_vectors, dtype=np.float64)
        body = np.asarray(body_vectors, dtype=np.float64)
        if inertial.shape != (2, 3) or body.shape != (2, 3):
            raise ValueError("inertial_vectors and body_vectors must each have shape (2, 3)")
        self.inertial_first = validate_vector(inertial[0], "inertial_vectors[0]")
        self.inertial_second = validate_vector(inertial[1], "inertial_vectors[1]")
        self.body_first = validate_vector(body[0], "body_vectors[0]")
        self.body_second = validate_vector(body[1], "body_vectors[1]")
        if abs(np.dot(self.inertial_first, self.inertial_second)) > 1.0 - 1e-10:
            raise ValueError("inertial vectors must not be parallel")
        if abs(np.dot(self.body_first, self.body_second)) > 1.0 - 1e-10:
            raise ValueError("body vectors must not be parallel")

    def reference(self, state, epoch_jd, runtime):
        value = validate_reference_state(state)
        return self.kernel(value, float(epoch_jd), runtime, self.inertial_first,
                           self.inertial_second, self.body_first, self.body_second)


twovectorgoal = TwoVectorGoal
