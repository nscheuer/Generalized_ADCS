"""B-dot magnetic detumbling controller."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numba import njit

from GenADCS.backends.shared._runtime_spec import SENSOR_MAGNETOMETER

from .controller import CTRL_BDOT, Controller, allocate_dipoles, read_first_sensor_body

if TYPE_CHECKING:
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        SensorConfig,
    )


# B-dot shares the numeric workspace with custom laws. Resetting the controller
# clears the whole workspace. A sensor dropout invalidates just the last sample.
_PREVIOUS_FIELD = slice(0, 3)
_INITIALISED = 3
WORK_SIZE = _INITIALISED + 1


@njit(cache=True, nogil=True)
def step(
    gain: float,
    dt_ctrl: float,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    mtq_pinv: np.ndarray,
    mtq_max_dipole: np.ndarray,
    ctrl_work: np.ndarray,
    dipole_commands: np.ndarray,
) -> None:
    """Compute B-dot magnetorquer commands: ``m = -gain * dB_body / dt``."""
    ok_mag, b_body = read_first_sensor_body(SENSOR_MAGNETOMETER, readings, sensor_config)
    if not ok_mag:
        ctrl_work[_INITIALISED] = 0.0
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return
    if ctrl_work[_INITIALISED] == 0.0 or dt_ctrl <= 0.0:
        ctrl_work[_PREVIOUS_FIELD] = b_body
        ctrl_work[_INITIALISED] = 1.0
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return
    b_dot = (b_body - ctrl_work[_PREVIOUS_FIELD]) / dt_ctrl
    ctrl_work[_PREVIOUS_FIELD] = b_body
    dipole_body = -gain * b_dot
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands)


@dataclass(slots=True)
class BDot(Controller):
    """B-dot detumbling control law: ``m = -gain * dB_body / dt``.

    Requires at least one ``Magnetometer`` onboard ``satellite.adcs.sensors``.
    """

    gain: float
    kind: ClassVar[int] = CTRL_BDOT
    kernel = staticmethod(step)

    def __post_init__(self) -> None:
        self.gain = float(self.gain)
        if not math.isfinite(self.gain) or self.gain <= 0.0:
            raise ValueError("BDot gain must be finite and positive")

    def validate_sensors(self, sensors: Sequence[object]) -> None:
        has_mag = any(type(s).__name__ == "Magnetometer" for s in sensors)
        if not has_mag:
            raise ValueError("BDot controller requires a Magnetometer onboard the satellite")

    def to_params(self) -> np.ndarray:
        return np.array([self.gain], dtype=np.float64)
