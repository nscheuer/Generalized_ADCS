from dataclasses import dataclass
import math

import numpy as np


def magnetorquer_axis(orientation: tuple[float, float, float]) -> np.ndarray:
    """Return the unit dipole axis in body frame for a magnetorquer ``orientation``."""
    x, y, z = (float(value) for value in np.asarray(orientation, dtype=np.float64).reshape(3))
    norm = math.sqrt(x * x + y * y + z * z)
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("magnetorquer orientation must be a nonzero finite vector")
    return np.array([x / norm, y / norm, z / norm], dtype=np.float64)


@dataclass(slots=True)
class Magnetorquer:
    """Magnetic dipole actuator at body-frame ``position`` in metres.

    ``orientation`` gives the positive dipole direction in body axes.
    Simulation setup normalizes this finite, nonzero vector. The positive
    ``max_dipole`` bounds the command magnitude in A m². Leave ``bias``,
    ``noise`` and ``misalignment`` at zero for simulation.
    """

    position: tuple[float, float, float]
    orientation: tuple[float, float, float]
    max_dipole: float
    misalignment: tuple[float, float, float] = (0.0, 0.0, 0.0)
    noise: float = 0.0
    bias: float = 0.0
    enabled: bool = True
    name: str | None = None

    def __post_init__(self) -> None:
        if np.shape(self.orientation) != (3,):
            raise ValueError("orientation has an invalid shape")
        if not math.isfinite(self.max_dipole) or self.max_dipole <= 0.0:
            raise ValueError("max_dipole must be finite and positive")
        if not math.isfinite(self.noise) or self.noise < 0.0:
            raise ValueError("noise must be finite and nonnegative")
        if not math.isfinite(self.bias):
            raise ValueError("bias must be finite")
