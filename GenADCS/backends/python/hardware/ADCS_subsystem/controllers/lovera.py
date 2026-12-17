"""Lovera-Astolfi magnetorquer-only attitude tracking controller."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from .controller import (
    CTRL_LOVERA,
    Controller,
    allocate_dipoles,
    magnetic_attitude_error,
    read_first_sensor_body,
)
from .feedback.feedback import to_gain_matrix

if TYPE_CHECKING:
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        SensorConfig,
    )


@njit(cache=True, nogil=True)
def step(
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    epsilon: float,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    mtq_pinv: np.ndarray,
    mtq_max_dipole: np.ndarray,
    dipole_commands: np.ndarray,
    gyro_torque: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Lovera-Astolfi magnetic dipole: ``m = (B x (-eps^2 Kp e_q - eps Kd w_e)) / ||B||^2``."""
    ok_mag, b_body = read_first_sensor_body(1, readings, sensor_config)
    if not ok_mag:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return np.full(3, np.nan, dtype=np.float64)
    b_sq = np.dot(b_body, b_body)
    if b_sq <= 1e-18:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return np.full(3, np.nan, dtype=np.float64)

    e_q, w_e = magnetic_attitude_error(q, omega, q_goal, w_goal)
    tau_des = -(epsilon * epsilon) * (kp @ e_q) - epsilon * (kd @ w_e)
    if gyro_torque is not None:
        tau_des = tau_des + gyro_torque
    dipole_body = np.cross(b_body, tau_des) / b_sq
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands)
    return tau_des


@dataclass(slots=True)
class Lovera(Controller):
    """Lovera-Astolfi two-time-scale magnetorquer-only attitude controller.

    Computes ``tau_des = -(epsilon**2 * kp @ e_q + epsilon * kd @ w_e)`` and projects
    onto the subspace orthogonal to the measured body magnetic field:
    ``m = (B x tau_des) / ||B||^2``.

    Set gyro_compensation=True to add the gyroscopic torque from the
    controller inertia and wheel momenta before magnetic projection.
    This option defaults to False and does not feed forward target acceleration.

    Requires a ``Magnetometer`` onboard ``satellite.adcs.sensors``.
    """

    kp: float | ArrayLike
    kd: float | ArrayLike
    epsilon: float = 1.0
    gyro_compensation: bool = False
    kind: ClassVar[int] = CTRL_LOVERA
    kernel = staticmethod(step)

    def __post_init__(self) -> None:
        if type(self.gyro_compensation) is not bool:
            raise TypeError("gyro_compensation must be a bool")
        self.to_matrices()
        self.epsilon = float(self.epsilon)
        if not math.isfinite(self.epsilon) or self.epsilon <= 0.0:
            raise ValueError("Lovera epsilon must be finite and positive")

    def to_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Validate and copy the gains currently requested for this run."""
        return (
            to_gain_matrix(self.kp, "kp", require_spd=True),
            to_gain_matrix(self.kd, "kd", require_spd=False),
        )

    def validate_sensors(self, sensors: Sequence[object]) -> None:
        if not any(type(s).__name__ == "Magnetometer" for s in sensors):
            raise ValueError(
                "Lovera controller requires a Magnetometer onboard the satellite"
            )

    def to_params(self) -> np.ndarray:
        return np.array([self.epsilon, float(self.gyro_compensation)], dtype=np.float64)
