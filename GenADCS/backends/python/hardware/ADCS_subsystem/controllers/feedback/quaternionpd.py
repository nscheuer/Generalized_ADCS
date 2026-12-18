"""Passive quaternion PD (+ gyroscopic) attitude tracking controller."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from ..controller import feedback_quaternion, half_turn_axis
from .feedback import FB_QUATERNION_PD, Feedback, to_gain_matrix


@njit(cache=True, nogil=True)
def quaternion_pd_step(
    q: np.ndarray,
    omega: np.ndarray,
    q_d: np.ndarray,
    omega_d: np.ndarray,
    ff_torque: np.ndarray,
    wheel_momenta: np.ndarray,
    total_inertia: np.ndarray,
    wheel_axes: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
) -> np.ndarray:
    """Compute passive quaternion PD torque ``tau_c = -K_p q_e - K_d omega_e + omega x H + ff``."""
    # GenADCS quaternions are body-from-inertial (q_b_from_i), so the active
    # error quaternion satisfying q_err_dot = +1/2 q_err * (0, omega_e) is q_d * q^*.
    q_err = feedback_quaternion(q_d, q)
    norm = np.sqrt(np.dot(q_err, q_err))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("quaternion must be finite and nonzero")
    q_err = q_err / norm
    if q_err[0] < 0.0:
        q_err = -q_err
    q_e = q_err[1:4]
    if q_err[0] == 0.0:
        q_e = half_turn_axis(q_e)
    omega_e = omega - omega_d

    angular_momentum = total_inertia @ omega
    for w in range(wheel_axes.shape[0]):
        angular_momentum += wheel_axes[w] * wheel_momenta[w]

    return -(kp @ q_e) - (kd @ omega_e) + np.cross(omega, angular_momentum) + ff_torque


class QuaternionPD(Feedback):
    """Passive quaternion PD + gyroscopic controller: ``tau_c = -K_P q_e - K_D omega_e + omega x H``."""

    kind: ClassVar[int] = FB_QUATERNION_PD

    def __init__(self, kp: float | ArrayLike, kd: float | ArrayLike) -> None:
        self.kp = to_gain_matrix(kp, "kp")
        self.kd = to_gain_matrix(kd, "kd")

    def to_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        return self.kp, self.kd
