from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence


class _WheelWithInertia(Protocol):
    rotational_inertia: float


class _WheelWithMomentum(Protocol):
    h: float


class _SubsystemWithWheels(Protocol):
    @property
    def reaction_wheels(self) -> Sequence[_WheelWithInertia | _WheelWithMomentum]: ...


@dataclass(slots=True, eq=False)
class InternalState:
    r"""Internal actuator state storing reaction wheel angular momenta.

    :param wheel_momentum: 1D array of reaction wheel angular momenta in N*m*s.
        The stored array is read-only. Assign a complete vector to replace it.
    :type wheel_momentum: np.ndarray

    """
    wheel_momentum: np.ndarray = field(default_factory=lambda: np.empty(0))

    def __eq__(self, other: object) -> bool:
        # See AttitudeState: array fields need np.array_equal for a bool result.
        if not isinstance(other, InternalState):
            return NotImplemented
        return np.array_equal(
            np.asarray(self.wheel_momentum), np.asarray(other.wheel_momentum)
        )

    __hash__ = None  # type: ignore[assignment]

    def __setattr__(self, name: str, value: object) -> None:
        if name == "wheel_momentum":
            momentum = np.asarray(value, dtype=np.float64)
            if momentum.ndim != 1 or not np.all(np.isfinite(momentum)):
                raise ValueError("wheel_momentum must be a finite 1D array")
            # Immutable backing storage also detaches the caller's input buffer.
            value = np.frombuffer(momentum.tobytes(), dtype=np.float64)
        object.__setattr__(self, name, value)


class WheelMomentumState(InternalState):
    r"""Initialize one angular momentum per reaction wheel.

    With no speed input, copy each wheel's stored ``h`` if present.
    A 3.0 ``ReactionWheel`` stores only parameters and starts at rest.
    Explicit speeds take precedence over stored momenta.

    :param subsystem: Source of the wheel definitions, in wheel order.
    :type subsystem: ADCSSubsystem or compatible object, optional
    :param wheel_momentum: Direct momenta in N m s, exclusive with a subsystem.
    :type wheel_momentum: array-like, optional
    :param wheel_speed: Speeds in rad/s. Each wheel must provide
        ``rotational_inertia`` to compute :math:`h_i = J_i \omega_i`.
    :type wheel_speed: array-like, optional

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
            wheels = subsystem.reaction_wheels
            speed = None
            if wheel_speed is not None:
                speed = np.asarray(wheel_speed, dtype=np.float64)
                if speed.shape != (len(wheels),):
                    raise ValueError("wheel_speed must have one value per reaction wheel")
            momenta = []
            for i, wheel in enumerate(wheels):
                if speed is None and hasattr(wheel, "h"):
                    momenta.append(float(wheel.h))
                else:
                    inertia = float(wheel.rotational_inertia)
                    momenta.append(0.0 if speed is None else inertia * speed[i])
            wheel_momentum = momenta
        super().__init__(np.asarray([] if wheel_momentum is None else wheel_momentum))
