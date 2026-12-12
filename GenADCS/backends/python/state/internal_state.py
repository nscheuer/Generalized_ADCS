from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


class _WheelWithInertia(Protocol):
    rotational_inertia: float


class _SubsystemWithWheels(Protocol):
    reaction_wheels: Sequence[_WheelWithInertia]


@dataclass(slots=True)
class InternalState:
    r"""Internal actuator state storing reaction wheel angular momenta.

    :param wheel_momentum: 1D array of reaction wheel angular momenta in N*m*s.
    :type wheel_momentum: np.ndarray

    """
    wheel_momentum: np.ndarray = field(default_factory=lambda: np.empty(0))

    def __post_init__(self) -> None:
        momentum = np.asarray(self.wheel_momentum, dtype=np.float64)
        if momentum.ndim != 1 or not np.all(np.isfinite(momentum)):
            raise ValueError("wheel_momentum must be a finite 1D array")
        self.wheel_momentum = np.ascontiguousarray(momentum)


class WheelMomentumState(InternalState):
    """Reaction wheel momenta, one entry per wheel of an ADCSSubsystem.

    A ``ReactionWheel`` holds parameters only, not a stored momentum, so
    ``WheelMomentumState(subsystem)`` starts every wheel at rest (zero
    momentum). With ``wheel_speed`` (rad/s, one value per wheel) each momentum
    is ``rotational_inertia * wheel_speed`` in N*m*s. ``wheel_momentum`` sets
    the momenta directly and cannot be combined with a subsystem.
    """

    def __init__(
        self,
        subsystem: _SubsystemWithWheels | None = None,
        *,
        wheel_momentum: object | None = None,
        wheel_speed: object | None = None,
    ) -> None:
        if subsystem is not None and wheel_momentum is not None:
            raise ValueError("provide subsystem or wheel_momentum, not both")
        if wheel_speed is not None and subsystem is None:
            raise ValueError("wheel_speed requires a subsystem")
        if subsystem is not None:
            inertia = np.array(
                [float(wheel.rotational_inertia) for wheel in subsystem.reaction_wheels],
                dtype=np.float64,
            )
            if wheel_speed is None:
                wheel_momentum = np.zeros(inertia.size)
            else:
                speed = np.asarray(wheel_speed, dtype=np.float64)
                if speed.shape != inertia.shape:
                    raise ValueError("wheel_speed must have one value per reaction wheel")
                wheel_momentum = inertia * speed
        super().__init__(np.asarray([] if wheel_momentum is None else wheel_momentum))
