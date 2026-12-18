"""Constant-gain unit-field magnetorquer-only attitude tracking controller.

GenADCS variant; see Wisniewski and Blanke (1999) for related work.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from .controller import (
    CTRL_WISNIEWSKI_PD,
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
    readings: np.ndarray,
    sensor_config: SensorConfig,
    mtq_pinv: np.ndarray,
    mtq_max_dipole: np.ndarray,
    dipole_commands: np.ndarray,
    gyro_torque: np.ndarray | None = None,
) -> np.ndarray:
    """Write the commanded dipole (A m²) and return the torque request (N m)."""
    ok_mag, b_body = read_first_sensor_body(1, readings, sensor_config)
    if not ok_mag:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return np.full(3, np.nan, dtype=np.float64)
    b_norm = np.sqrt(np.dot(b_body, b_body))
    if b_norm <= 1e-9:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return np.full(3, np.nan, dtype=np.float64)

    b_hat = b_body / b_norm
    e_q, w_e = magnetic_attitude_error(q, omega, q_goal, w_goal)
    feedback = -(kp @ e_q) - (kd @ w_e)
    if gyro_torque is not None:
        feedback = feedback + gyro_torque / b_norm
    dipole_body = np.cross(b_hat, feedback)
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands)
    # The unit-field cross product takes A m². Report the full request in N m.
    return b_norm * feedback


@dataclass(slots=True)
class WisniewskiPD(Controller):
    """Constant-gain unit-field magnetorquer-only controller (GenADCS variant).

    See Wisniewski and Blanke (1999) for related work. Before the 0.2.2
    sliding-mode law was restored as ``Wisniewski``, this law carried that name.

    With ``u = -(kp @ e_q + kd @ w_e)`` in A m², the default dipole is
    ``m = (B / ||B||) x u``. The torque request is ``||B|| u`` in N m.

    Set gyro_compensation=True to add the gyroscopic torque from the
    controller inertia and wheel momenta before magnetic projection.
    This option defaults to False and does not feed forward target acceleration.

    Requires a ``Magnetometer`` onboard ``satellite.adcs.sensors``.
    """

    kp: float | ArrayLike
    kd: float | ArrayLike
    gyro_compensation: bool = False
    kind: ClassVar[int] = CTRL_WISNIEWSKI_PD
    kernel = staticmethod(step)

    def __post_init__(self) -> None:
        if type(self.gyro_compensation) is not bool:
            raise TypeError("gyro_compensation must be a bool")
        self.to_matrices()

    def to_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Validate and copy the gains currently requested for this run."""
        return (
            to_gain_matrix(self.kp, "kp"),
            to_gain_matrix(self.kd, "kd"),
        )

    def validate_sensors(self, sensors: Sequence[object]) -> None:
        if not any(type(s).__name__ == "Magnetometer" for s in sensors):
            raise ValueError(
                "WisniewskiPD controller requires a Magnetometer onboard the satellite"
            )

    def to_params(self) -> np.ndarray:
        return np.array([0.0, float(self.gyro_compensation)], dtype=np.float64)
