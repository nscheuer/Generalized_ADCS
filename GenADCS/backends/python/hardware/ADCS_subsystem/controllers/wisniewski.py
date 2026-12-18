"""Wisniewski sliding-mode magnetorquer-only attitude controller.

The law of GenADCS 0.2.2, from R. Wisniewski, "Sliding Mode Attitude Control
for Magnetic Actuated Satellite", IFAC Proceedings Volumes 31(21), 1998.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from .controller import (
    CTRL_WISNIEWSKI,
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

#: Raised for the arguments of the PD law that carried this name during 3.0 development.
PD_ARGUMENTS_MESSAGE = (
    "Wisniewski is the sliding-mode law of GenADCS 0.2.2 and takes lambda_s "
    "(sliding-surface gain) and lambda_q (attitude gain), not kp and kd. "
    "The constant-gain PD law with kp and kd is now WisniewskiPD."
)


@njit(cache=True, nogil=True)
def step(
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
    lambda_s: np.ndarray,
    lambda_q: np.ndarray,
    inertia: np.ndarray,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    mtq_pinv: np.ndarray,
    mtq_max_dipole: np.ndarray,
    dipole_commands: np.ndarray,
    gyro_torque: np.ndarray | None = None,
) -> np.ndarray:
    """Write the commanded dipole (A m²) and return the requested torque (N m)."""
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
    # Sliding surface s = J w_e + Lambda_q e_q.
    surface = inertia @ w_e + lambda_q @ e_q
    # Vector part of the error quaternion rate, 0.5 (e_0 I + [e_q x]) w_e.
    e_0 = np.sqrt(max(0.0, 1.0 - np.dot(e_q, e_q)))
    e_q_dot = 0.5 * (e_0 * w_e + np.cross(e_q, w_e))
    tau_des = inertia @ np.cross(omega, w_e) - lambda_q @ e_q_dot - lambda_s @ surface
    if gyro_torque is not None:
        tau_des = tau_des + gyro_torque
    dipole_body = np.cross(b_body, tau_des) / b_sq
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands)
    return tau_des


@dataclass(slots=True, init=False)
class Wisniewski(Controller):
    r"""Wisniewski (1998) sliding-mode magnetorquer-only attitude controller.

    The law of GenADCS 0.2.2. With the attitude error ``e_q`` and the rate
    error ``w_e = w - w_goal``, the sliding surface is
    ``s = J w_e + lambda_q @ e_q`` and the requested torque is
    ``tau = J (w x w_e) - lambda_q @ de_q/dt - lambda_s @ s``, where
    ``de_q/dt = 0.5 (e_0 w_e + e_q x w_e)`` and ``e_0 = sqrt(1 - |e_q|^2)``.
    The dipole is ``m = (B x tau) / ||B||^2``; ``J`` is the controller inertia.

    Set gyro_compensation=True to add the gyroscopic torque
    ``w x (J w + h_wheels)`` to ``tau`` before magnetic projection, as 0.2.2
    always did. This option defaults to False.

    The constant-gain PD law with ``kp`` and ``kd`` is ``WisniewskiPD``.

    Requires a ``Magnetometer`` onboard ``satellite.adcs.sensors``.
    """

    lambda_s: float | ArrayLike
    lambda_q: float | ArrayLike
    gyro_compensation: bool
    kind: ClassVar[int] = CTRL_WISNIEWSKI
    kernel = staticmethod(step)

    def __init__(
        self,
        lambda_s: float | ArrayLike | None = None,
        lambda_q: float | ArrayLike | None = None,
        gyro_compensation: bool = False,
        **unexpected: object,
    ) -> None:
        if "kp" in unexpected or "kd" in unexpected:
            raise TypeError(PD_ARGUMENTS_MESSAGE)
        if unexpected:
            raise TypeError(f"Wisniewski got unexpected keyword arguments {sorted(unexpected)}")
        if lambda_s is None or lambda_q is None:
            raise TypeError("Wisniewski requires the gains lambda_s and lambda_q")
        if type(gyro_compensation) is not bool:
            raise TypeError("gyro_compensation must be a bool")
        self.lambda_s = lambda_s
        self.lambda_q = lambda_q
        self.gyro_compensation = gyro_compensation
        self.to_matrices()

    def to_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Validate and copy ``(lambda_s, lambda_q)`` as requested for this run."""
        return (
            to_gain_matrix(self.lambda_s, "lambda_s"),
            to_gain_matrix(self.lambda_q, "lambda_q"),
        )

    def validate_sensors(self, sensors: Sequence[object]) -> None:
        if not any(type(s).__name__ == "Magnetometer" for s in sensors):
            raise ValueError("Wisniewski controller requires a Magnetometer onboard the satellite")

    def to_params(self) -> np.ndarray:
        return np.array([0.0, float(self.gyro_compensation)], dtype=np.float64)
