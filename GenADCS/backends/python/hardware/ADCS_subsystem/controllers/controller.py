"""Base contract and shared Numba helpers for compiled ADCS controllers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    conjugate,
    multiply,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.shared import _runtime_spec as runtime_codes

if TYPE_CHECKING:
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        SensorConfig,
    )

# Controller kind codes, generated from tools/runtime_spec.json.
CTRL_NONE = runtime_codes.CTRL_NONE
CTRL_BDOT = runtime_codes.CTRL_BDOT
CTRL_BCROSS = runtime_codes.CTRL_BCROSS
CTRL_ATTITUDE = runtime_codes.CTRL_ATTITUDE
CTRL_LOVERA = runtime_codes.CTRL_LOVERA
CTRL_WISNIEWSKI = runtime_codes.CTRL_WISNIEWSKI
CTRL_MAGSPIN = runtime_codes.CTRL_MAGSPIN
CTRL_CUSTOM = runtime_codes.CTRL_CUSTOM
CTRL_WISNIEWSKI_PD = runtime_codes.CTRL_WISNIEWSKI_PD


class ControllerOutput(NamedTuple):
    """Recorded controller outputs. Wheel and dipole commands are written in place."""

    feedforward_torque: np.ndarray
    feedforward_attitude: np.ndarray
    feedforward_rate: np.ndarray
    reference_torque: np.ndarray


@njit(cache=True, nogil=True, inline="always")
def feedback_quaternion(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Keep cancelling pairs together in the scalar of target * conjugate(current)."""
    error = multiply(target, conjugate(current))
    error[0] = (target[0] * current[0] + target[1] * current[1]) + (
        target[2] * current[2] + target[3] * current[3]
    )
    return error


@njit(cache=True, nogil=True, inline="always")
def half_turn_axis(axis: np.ndarray) -> np.ndarray:
    """At a half-turn choose the largest component positive, breaking ties X, Y, Z."""
    pivot = 0
    for i in range(1, 3):
        if abs(axis[i]) > abs(axis[pivot]):
            pivot = i
    return -axis if axis[pivot] < 0.0 else axis


@njit(cache=True, nogil=True, inline="always")
def magnetic_attitude_error(
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute shortest-path quaternion vector error ``e_q`` and rate error ``w_e``."""
    if (
        np.isnan(q_goal[0])
        or np.isnan(q_goal[1])
        or np.isnan(q_goal[2])
        or np.isnan(q_goal[3])
    ):
        e_q = np.zeros(3, dtype=np.float64)
    else:
        q_err = feedback_quaternion(q, q_goal)
        if q_err[0] < 0.0:
            q_err = -q_err
        e_q = -q_err[1:4]
        if q_err[0] == 0.0:
            e_q = half_turn_axis(e_q)
    if np.isnan(w_goal[0]) or np.isnan(w_goal[1]) or np.isnan(w_goal[2]):
        w_e = omega.copy()
    else:
        w_e = omega - w_goal
    return e_q, w_e


@njit(cache=True, nogil=True, inline="always")
def read_first_sensor_body(
    target_code: int,
    readings: np.ndarray,
    sensor_config: SensorConfig,
) -> tuple[bool, np.ndarray]:
    """Read first enabled sensor of ``target_code`` (0=gyro, 1=mag) in body frame."""
    code = sensor_config.code
    orientation = sensor_config.orientation
    enabled = sensor_config.enabled
    offsets = sensor_config.offsets
    for i in range(code.size):
        if code[i] == target_code and enabled[i]:
            off = offsets[i]
            raw = readings[off : off + 3]
            if not (np.isnan(raw[0]) or np.isnan(raw[1]) or np.isnan(raw[2])):
                dcm = quaternion_to_dcm(orientation[i])
                return True, dcm.T @ raw
    return False, np.zeros(3, dtype=np.float64)


@njit(cache=True, nogil=True, inline="always")
def allocate_dipoles(
    dipole_body: np.ndarray,
    mtq_pinv: np.ndarray,
    mtq_max_dipole: np.ndarray,
    dipole_commands: np.ndarray,
) -> None:
    """Map desired 3D dipole to magnetorquer commands via pseudoinverse and saturate."""
    for i in range(dipole_commands.size):
        cmd = (
            mtq_pinv[i, 0] * dipole_body[0]
            + mtq_pinv[i, 1] * dipole_body[1]
            + mtq_pinv[i, 2] * dipole_body[2]
        )
        limit = mtq_max_dipole[i]
        if cmd > limit:
            cmd = limit
        elif cmd < -limit:
            cmd = -limit
        dipole_commands[i] = cmd


class Controller(ABC):
    """Base class for ADCS control laws compiled to Numba."""

    kind: ClassVar[int]

    @abstractmethod
    def validate_sensors(self, sensors: Sequence[object]) -> None:
        """Raise ``ValueError`` if required onboard sensors are missing."""

    @abstractmethod
    def to_params(self) -> np.ndarray:
        """Return fixed-width ``float64`` parameter vector for the compiled kernel."""


class NoController(Controller):
    """Open-loop controller outputting zero actuator commands."""

    kind: ClassVar[int] = CTRL_NONE

    def validate_sensors(self, sensors: Sequence[object]) -> None:
        return None

    def to_params(self) -> np.ndarray:
        return np.zeros(1, dtype=np.float64)
