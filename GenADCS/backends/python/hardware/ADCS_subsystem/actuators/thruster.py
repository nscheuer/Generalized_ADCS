"""Numba-compiled thruster actuator model."""

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.frames.frames import (
    body_to_inertial,
)
from GenADCS.backends.shared import actuator_records


def thruster_direction_with_misalignment(
    orientation: tuple[float, float, float],
    misalignment: tuple[float, float, float],
) -> np.ndarray:
    """Return the unit thrust direction in body frame with Euler misalignment."""
    return actuator_records.thruster_direction_with_misalignment(orientation, misalignment)


@njit(cache=True, nogil=True, inline="always")
def thruster_body_force_and_torque(
    axes: np.ndarray,
    arms: np.ndarray,
    thrust: np.ndarray,
    enabled: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Accumulate body-frame force [N] and torque [N*m] for enabled thrusters."""
    force_body = np.zeros(3)
    torque_body = np.zeros(3)
    for i in range(axes.shape[0]):
        if not enabled[i]:
            continue
        mag = thrust[i]
        if mag <= 0.0:
            continue
        fx = mag * axes[i, 0]
        fy = mag * axes[i, 1]
        fz = mag * axes[i, 2]
        force_body[0] += fx
        force_body[1] += fy
        force_body[2] += fz
        if arms.shape[0] > 0:
            rx = arms[i, 0]
            ry = arms[i, 1]
            rz = arms[i, 2]
            torque_body[0] += ry * fz - rz * fy
            torque_body[1] += rz * fx - rx * fz
            torque_body[2] += rx * fy - ry * fx
    return force_body, torque_body


@njit(cache=True, nogil=True, inline="always")
def thruster_inertial_force(
    q: np.ndarray,
    axes: np.ndarray,
    thrust: np.ndarray,
    enabled: np.ndarray,
) -> np.ndarray:
    """Return total enabled thruster force [N] in the inertial (GCRS) frame."""
    force_body, _ = thruster_body_force_and_torque(axes, np.zeros((0, 3)), thrust, enabled)
    if force_body[0] == 0.0 and force_body[1] == 0.0 and force_body[2] == 0.0:
        return force_body
    return body_to_inertial(force_body, q)


@njit(cache=True, nogil=True, inline="always")
def thruster_body_torque(
    axes: np.ndarray,
    arms: np.ndarray,
    thrust: np.ndarray,
    enabled: np.ndarray,
) -> np.ndarray:
    """Return total enabled thruster torque [N*m] about the COM in body frame."""
    _, torque_body = thruster_body_force_and_torque(axes, arms, thrust, enabled)
    return torque_body


@dataclass(slots=True)
class Thruster:
    r"""Reaction-control or orbit-raising thruster actuator.

    :param position: Thruster nozzle position in body frame [m].
    :type position: tuple[float, float, float]
    :param orientation: Nominal thrust direction vector in body frame.
    :type orientation: tuple[float, float, float]
    :param thrust: Nominal thrust magnitude [N] (non-negative).
    :type thrust: float
    :param isp: Positive specific impulse [s], stored as metadata. Propagation uses constant mass.
    :type isp: float
    :param misalignment: Small-angle Euler misalignment ``(rx, ry, rz)`` [rad].
    :type misalignment: tuple[float, float, float]
    :param noise: Reserved thrust noise [N]. Simulation requires zero.
    :type noise: float
    :param bias: Constant thrust bias [N].
    :type bias: float
    :param enabled: Set to True to fire immediately. Defaults to False (off).
    :type enabled: bool
    :param name: Optional human-readable actuator identifier.
    :type name: str or None

    """

    position: tuple[float, float, float]
    orientation: tuple[float, float, float]
    thrust: float
    isp: float
    misalignment: tuple[float, float, float] = (0.0, 0.0, 0.0)
    noise: float = 0.0
    bias: float = 0.0
    enabled: bool = False
    name: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.thrust) or self.thrust < 0.0:
            raise ValueError("thrust must be finite and nonnegative")
        if not math.isfinite(self.isp) or self.isp <= 0.0:
            raise ValueError("isp must be finite and positive")
        if not math.isfinite(self.noise) or self.noise < 0.0:
            raise ValueError("noise must be finite and nonnegative")
        if not math.isfinite(self.bias):
            raise ValueError("bias must be finite")
