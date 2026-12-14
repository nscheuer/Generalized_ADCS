"""Hogan & Schaub continuous nullspace + magnetorquer reaction-wheel momentum management.

Reference: E. A. Hogan and H. Schaub, "Three-Axis Attitude Control Using Redundant
Reaction Wheels with Continuous Momentum Dumping," Journal of Guidance, Control, and
Dynamics, 38(10), 1865-1871, 2015, doi:10.2514/1.G000812.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numba import njit

from ..controller import allocate_dipoles, read_first_sensor_body
from .desaturation import DESAT_HOGAN_SCHAUB, Desaturation

if TYPE_CHECKING:
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        SensorConfig,
    )


@njit(cache=True, nogil=True, inline="always")
def hogan_schaub_u0(
    wheel_momenta: np.ndarray,
    gain: float,
    target_momentum: np.ndarray | float,
) -> np.ndarray:
    """Continuous nullspace momentum management: ``u_0 = +k * (h - h*)``.

    ``target_momentum`` is the per-wheel target ``h*`` (one entry per wheel) or a
    scalar applied to every wheel.
    """
    return gain * (wheel_momenta - target_momentum)


@njit(cache=True, nogil=True)
def hogan_schaub_mtq_dump(
    wheel_momenta: np.ndarray,
    wheel_axes: np.ndarray,
    mtq_gain: float,
    target_momentum: np.ndarray,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    mtq_pinv: np.ndarray,
    mtq_max_dipole: np.ndarray,
    dipole_commands: np.ndarray,
) -> None:
    """Dump net wheel momentum error via magnetorquers: ``m = k_m (H_err x B) / ||B||^2``.

    ``H_err = sum_w a_w (h_w - h*_w)`` with the per-wheel targets ``target_momentum``.
    """
    if mtq_gain <= 0.0 or dipole_commands.size == 0:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return
    ok_mag, b_body = read_first_sensor_body(1, readings, sensor_config)
    if not ok_mag:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return
    b_sq = np.dot(b_body, b_body)
    if b_sq <= 1e-18:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return
    h_err_body = np.zeros(3, dtype=np.float64)
    for w in range(wheel_momenta.size):
        h_err_body += wheel_axes[w] * (wheel_momenta[w] - target_momentum[w])
    dipole_body = (mtq_gain / b_sq) * np.cross(h_err_body, b_body)
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands)


@dataclass(slots=True)
class HoganSchaubManagement(Desaturation):
    """Continuous nullspace + optional magnetorquer wheel momentum management.

    ``target_momentum`` is the wheel momentum target ``h*`` [N m s]: a scalar for
    every wheel, or a sequence with one entry per reaction wheel. Its length and
    ``|h*_i| <= max_momentum_i`` are checked when the simulation is set up.
    """

    gain: float
    target_momentum: float | np.ndarray = 0.0
    mtq_gain: float = 0.0
    kind: ClassVar[int] = DESAT_HOGAN_SCHAUB

    def __post_init__(self) -> None:
        self.gain = float(self.gain)
        self.mtq_gain = float(self.mtq_gain)
        if not math.isfinite(self.gain) or self.gain <= 0.0:
            raise ValueError("HoganSchaubManagement gain must be finite and positive")
        if np.ndim(self.target_momentum) == 0:
            self.target_momentum = float(self.target_momentum)
            if not math.isfinite(self.target_momentum):
                raise ValueError("target_momentum must be finite")
        else:
            target = np.array(self.target_momentum, dtype=np.float64)
            if target.ndim != 1 or target.size == 0:
                raise ValueError(
                    "target_momentum must be a scalar or a non-empty 1-D per-wheel sequence"
                )
            if not np.all(np.isfinite(target)):
                raise ValueError("target_momentum must be finite")
            target.setflags(write=False)
            self.target_momentum = target
        if not math.isfinite(self.mtq_gain) or self.mtq_gain < 0.0:
            raise ValueError("mtq_gain must be finite and nonnegative")

    @property
    def per_wheel(self) -> bool:
        """Whether ``target_momentum`` holds one target per wheel."""
        return isinstance(self.target_momentum, np.ndarray)

    def target_vector(self, n_wheels: int) -> np.ndarray:
        """Return the per-wheel target; a scalar is broadcast to ``n_wheels``."""
        n = int(n_wheels)
        if isinstance(self.target_momentum, np.ndarray):
            if self.target_momentum.size != n:
                raise ValueError(
                    f"target_momentum has {self.target_momentum.size} entries but the "
                    f"satellite has {n} reaction wheels"
                )
            return self.target_momentum.copy()
        return np.full(n, self.target_momentum, dtype=np.float64)

    def to_params(self) -> np.ndarray:
        """Return ``[gain, target, mtq_gain]``; the target is NaN when it is per wheel."""
        target = math.nan if self.per_wheel else self.target_momentum
        return np.array([self.gain, target, self.mtq_gain], dtype=np.float64)
