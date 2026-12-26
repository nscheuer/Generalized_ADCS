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


@njit(cache=True, nogil=True)
def add_leftover_mtq_dump(
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
    wheel_momenta: np.ndarray,
    wheel_axes: np.ndarray,
    a_pinv: np.ndarray,
    mtq_gain: float,
    target_momentum: np.ndarray,
    b_body: np.ndarray,
    mtq_axes: np.ndarray,
    wheel_max_torque: np.ndarray,
    mtq_max_dipole: np.ndarray,
) -> None:
    """Dump wheel momentum with the capacity an LP or QP allocation left over.

    Adds equal and opposite wheel and magnetorquer torques to the commands, in
    place. One factor in ``[0, 1]`` scales both so every actuator stays within
    its limit. The torques cancel when the wheels and magnetorquers can
    both produce them. One or two wheels generally leave a net torque.
    """
    b_sq = np.dot(b_body, b_body)
    if mtq_gain <= 0.0 or wheel_commands.size == 0 or b_sq <= 1e-18:
        return
    h_err = np.zeros(3, dtype=np.float64)
    for w in range(wheel_momenta.size):
        h_err += wheel_axes[w] * (wheel_momenta[w] - target_momentum[w])
    b_hat = b_body / np.sqrt(b_sq)
    tau_mtq = -mtq_gain * (h_err - np.dot(h_err, b_hat) * b_hat)

    # Least-squares dipoles for tau_mtq = sum_j u_j (a_j x B). Every torque
    # is perpendicular to B, so solve the 2x2 system in that plane.
    k = int(np.argmin(np.abs(b_hat)))
    axis = np.zeros(3, dtype=np.float64)
    axis[k] = 1.0
    e1 = np.cross(b_hat, axis)
    e1 /= np.sqrt(np.dot(e1, e1))
    e2 = np.cross(b_hat, e1)
    n_m = dipole_commands.size
    g = np.zeros((n_m, 2), dtype=np.float64)
    s11 = s12 = s22 = 0.0
    for j in range(n_m):
        if mtq_max_dipole[j] <= 0.0:
            continue
        column = np.cross(mtq_axes[j], b_body)
        g[j, 0] = np.dot(e1, column)
        g[j, 1] = np.dot(e2, column)
        s11 += g[j, 0] * g[j, 0]
        s12 += g[j, 0] * g[j, 1]
        s22 += g[j, 1] * g[j, 1]
    largest = 0.5 * (s11 + s22) + np.hypot(0.5 * (s11 - s22), s12)
    if largest <= 0.0:
        return
    t1 = np.dot(e1, tau_mtq)
    t2 = np.dot(e2, tau_mtq)
    det = s11 * s22 - s12 * s12
    if det > 1e-12 * largest * largest:
        x1 = (s22 * t1 - s12 * t2) / det
        x2 = (s11 * t2 - s12 * t1) / det
    else:
        # The magnetorquers produce torque along one line only.
        x1 = (s11 * t1 + s12 * t2) / (largest * largest)
        x2 = (s12 * t1 + s22 * t2) / (largest * largest)
    d_mtq = np.zeros(n_m, dtype=np.float64)
    for j in range(n_m):
        d_mtq[j] = g[j, 0] * x1 + g[j, 1] * x2
    d_rw = np.zeros(wheel_commands.size, dtype=np.float64)
    for i in range(d_rw.size):
        d_rw[i] = -np.dot(a_pinv[i], tau_mtq)

    scale = 1.0
    for i in range(d_rw.size):
        if d_rw[i] != 0.0:
            limit = np.copysign(wheel_max_torque[i], d_rw[i])
            scale = min(scale, (limit - wheel_commands[i]) / d_rw[i])
    for j in range(n_m):
        if d_mtq[j] != 0.0:
            limit = np.copysign(mtq_max_dipole[j], d_mtq[j])
            scale = min(scale, (limit - dipole_commands[j]) / d_mtq[j])
    if scale <= 0.0:
        return
    for i in range(d_rw.size):
        limit = wheel_max_torque[i]
        wheel_commands[i] = min(max(wheel_commands[i] + scale * d_rw[i], -limit), limit)
    for j in range(n_m):
        limit = mtq_max_dipole[j]
        dipole_commands[j] = min(max(dipole_commands[j] + scale * d_mtq[j], -limit), limit)


@dataclass(slots=True, eq=False)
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

    def __eq__(self, other: object) -> bool:
        # target_momentum may be a 1-D ndarray; compare it with np.array_equal
        # so equality always returns a bool.
        if not isinstance(other, HoganSchaubManagement):
            return NotImplemented
        return (
            self.gain == other.gain
            and np.array_equal(np.asarray(self.target_momentum), np.asarray(other.target_momentum))
            and self.mtq_gain == other.mtq_gain
        )

    __hash__ = None  # type: ignore[assignment]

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
