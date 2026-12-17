from dataclasses import dataclass
import math

import numpy as np


def reaction_wheel_axis(orientation: tuple[float, float, float]) -> np.ndarray:
    """Return the unit spin axis in body frame for a wheel ``orientation``."""
    x, y, z = (float(value) for value in np.asarray(orientation, dtype=np.float64).reshape(3))
    norm = math.sqrt(x * x + y * y + z * z)
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("reaction wheel orientation must be a nonzero finite vector")
    return np.array([x / norm, y / norm, z / norm], dtype=np.float64)


def max_torque_limits(wheels) -> np.ndarray:
    """Return the ``max_torque`` of every wheel as a contiguous float64 array."""
    return np.asarray([wheel.max_torque for wheel in wheels], dtype=np.float64)


@dataclass(slots=True)
class ReactionWheel:
    """Reaction wheel mounted at body-frame ``position`` in metres.

    ``orientation`` is a finite, nonzero spin direction in body axes.
    Simulation setup normalizes it. ``rotational_inertia`` is the rotor
    inertia about that axis in kg m². ``max_torque`` limits the commanded
    body torque in N m, and ``max_momentum`` limits the magnitude of the
    stored rotor momentum in N m s.

    The configuration stores ``misalignment``, but propagation uses only
    ``orientation``. To simulate a tilted wheel, set its actual spin axis
    in ``orientation``.
    """

    position: tuple[float, float, float]
    orientation: tuple[float, float, float]
    rotational_inertia: float
    max_torque: float
    max_momentum: float
    misalignment: tuple[float, float, float] = (0.0, 0.0, 0.0)
    noise: float = 0.0
    bias: float = 0.0
    enabled: bool = True
    name: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.rotational_inertia) or self.rotational_inertia <= 0.0:
            raise ValueError("rotational_inertia must be finite and positive")
        if not math.isfinite(self.max_torque) or self.max_torque <= 0.0:
            raise ValueError("max_torque must be finite and positive")
        if not math.isfinite(self.max_momentum) or self.max_momentum <= 0.0:
            raise ValueError("max_momentum must be finite and positive")
        if not math.isfinite(self.noise) or self.noise < 0.0:
            raise ValueError("noise must be finite and nonnegative")
        if not math.isfinite(self.bias):
            raise ValueError("bias must be finite")
