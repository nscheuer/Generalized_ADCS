"""Lyapunov-based magnetorquer-only spin-stabilized vector-pointing controller.

Implements Algorithm 1 from Fisch, Cachim, Holliday, Ventura, Lourenco, and
Manchester (IEEE Aerospace Conference, 2026,
doi:10.1109/AERO66936.2026.11519962).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)

from .controller import (
    CTRL_MAGSPIN,
    Controller,
    allocate_dipoles,
    read_first_sensor_body,
)

if TYPE_CHECKING:
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        SensorConfig,
    )


@njit(cache=True, nogil=True)
def step(
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    inertia: np.ndarray,
    axis: np.ndarray,
    target_momentum: float,
    tol_ss: float,
    tol_p: float,
    k: float,
    max_dipole: float,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    mtq_pinv: np.ndarray,
    mtq_max_dipole: np.ndarray,
    dipole_commands: np.ndarray,
    goal_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Compute Lyapunov spin-stabilized vector-pointing dipole command."""
    ok_mag, b_body = read_first_sensor_body(1, readings, sensor_config)
    if not ok_mag or np.dot(b_body, b_body) <= 1e-18:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return np.full(3, np.nan, dtype=np.float64)

    if (
        np.isnan(q_goal[0])
        or np.isnan(q_goal[1])
        or np.isnan(q_goal[2])
        or np.isnan(q_goal[3])
    ):
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return np.full(3, np.nan, dtype=np.float64)

    # The goal DCM maps the inertial target to its body boresight.
    target_inertial = quaternion_to_dcm(q_goal).T @ np.asarray(goal_axis)
    target_body = quaternion_to_dcm(q) @ target_inertial
    target_norm = np.sqrt(np.dot(target_body, target_body))
    if target_norm <= 1e-12:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return np.full(3, np.nan, dtype=np.float64)
    s = target_body / target_norm

    h = inertia @ omega
    h_norm = np.sqrt(np.dot(h, h))
    h_bar = axis * target_momentum

    err_ss_vec = axis - h / target_momentum
    e_ss = np.sqrt(np.dot(err_ss_vec, err_ss_vec))

    if h_norm > 1e-12:
        err_p_vec = s - h / h_norm
        e_p = np.sqrt(np.dot(err_p_vec, err_p_vec))
    else:
        e_p = np.inf

    if e_ss > tol_ss:
        mu_raw = np.cross(b_body, h_bar - h)
    elif e_p > tol_p:
        mu_raw = np.cross(b_body, s * h_norm - h)
    else:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return np.zeros(3, dtype=np.float64)

    mu_raw_norm = np.sqrt(np.dot(mu_raw, mu_raw))
    if mu_raw_norm <= 1e-18:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return np.zeros(3, dtype=np.float64)

    mu_limit = max_dipole
    if mu_limit <= 0.0:
        for i in range(mtq_max_dipole.size):
            if mtq_max_dipole[i] > mu_limit:
                mu_limit = mtq_max_dipole[i]

    if np.isinf(k):
        alpha = 1.0
    else:
        alpha = math.tanh(k * mu_raw_norm / target_momentum)

    dipole_body = mu_limit * alpha * (mu_raw / mu_raw_norm)
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands)
    return np.cross(dipole_body, b_body)


@dataclass(slots=True)
class MagSpin(Controller):
    """Lyapunov-based magnetorquer-only spin-stabilized vector-pointing controller.

    Stabilizes the full angular momentum vector H = J omega toward
    ``target_momentum * axis``, then steers its direction toward a vector
    goal. The goal boresight can differ from ``axis``. The controller uses
    that boresight to recover the inertial target and does not hold the
    instrument itself on target. A ``QuaternionGoal`` is unsupported.

    Requires a ``Magnetometer`` onboard ``satellite.adcs.sensors``.
    """

    axis: ArrayLike = (0.0, 0.0, 1.0)
    target_momentum: float = 7e-4
    tol_ss: float = 0.26
    tol_p: float = 0.15
    k: float = 1e5
    max_dipole: float | None = None
    _axis_unit: np.ndarray = field(init=False, repr=False)
    kind: ClassVar[int] = CTRL_MAGSPIN
    kernel = staticmethod(step)

    def __post_init__(self) -> None:
        arr = np.asarray(self.axis, dtype=np.float64)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            raise ValueError("MagSpin axis must be a finite 3-vector")
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0:
            raise ValueError("MagSpin axis must be non-zero")
        self._axis_unit = arr / norm

        self.target_momentum = float(self.target_momentum)
        if not math.isfinite(self.target_momentum) or self.target_momentum <= 0.0:
            raise ValueError("MagSpin target_momentum must be finite and positive")

        self.tol_ss = float(self.tol_ss)
        if not math.isfinite(self.tol_ss) or self.tol_ss <= 0.0:
            raise ValueError("MagSpin tol_ss must be finite and positive")

        self.tol_p = float(self.tol_p)
        if not math.isfinite(self.tol_p) or self.tol_p <= 0.0:
            raise ValueError("MagSpin tol_p must be finite and positive")

        self.k = float(self.k)
        if math.isnan(self.k) or self.k <= 0.0:
            raise ValueError("MagSpin k must be positive (or inf)")

        if self.max_dipole is not None:
            self.max_dipole = float(self.max_dipole)
            if not math.isfinite(self.max_dipole) or self.max_dipole <= 0.0:
                raise ValueError("MagSpin max_dipole must be finite and positive")

    def validate_sensors(self, sensors: Sequence[object]) -> None:
        if not any(type(s).__name__ == "Magnetometer" for s in sensors):
            raise ValueError(
                "MagSpin controller requires a Magnetometer onboard the satellite"
            )

    def to_params(self) -> np.ndarray:
        return np.array(
            [
                self._axis_unit[0],
                self._axis_unit[1],
                self._axis_unit[2],
                self.target_momentum,
                self.tol_ss,
                self.tol_p,
                self.k,
                -1.0 if self.max_dipole is None else self.max_dipole,
            ],
            dtype=np.float64,
        )
