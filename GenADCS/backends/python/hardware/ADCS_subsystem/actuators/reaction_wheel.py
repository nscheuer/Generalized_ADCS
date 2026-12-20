import math
from dataclasses import dataclass

import numpy as np

from GenADCS.backends.shared import actuator_records
from GenADCS.backends.shared.wheel_speed import WheelSpeedSensor, owned_speed_sensor


def reaction_wheel_axis(orientation: tuple[float, float, float]) -> np.ndarray:
    """Return the unit spin axis in body frame for a wheel ``orientation``."""
    return actuator_records.reaction_wheel_axis(orientation)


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
    stored rotor momentum in N m s. The optional ``speed_sensor`` measures
    the rotor speed relative to its housing independently of motor commands.

    ``misalignment`` is not modelled: simulation setup rejects a nonzero
    value with ``NotImplementedError``. To simulate a tilted wheel, set its
    actual spin axis in ``orientation`` on the real satellite and keep the
    nominal axis in the filter's model satellite (``model_satellite`` or
    ``estimator_models``).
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
    speed_sensor: WheelSpeedSensor | None = None

    def __setattr__(self, name: str, value: object) -> None:
        if name == "speed_sensor":
            value = owned_speed_sensor(value)
        object.__setattr__(self, name, value)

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
