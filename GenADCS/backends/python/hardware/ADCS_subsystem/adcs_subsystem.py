from dataclasses import dataclass, field
from typing import cast

from .actuators import Magnetorquer, ReactionWheel, Thruster
from .controllers import Controller
from .estimator.attitude_estimator.base import AttitudeEstimator
from .sensors.sensor import Sensor
from .state_machine import ADCSStateMachine


@dataclass(slots=True)
class ADCSSubsystem:
    reaction_wheels: list[ReactionWheel] = field(
        default_factory=lambda: cast(list[ReactionWheel], [])
    )
    magnetorquers: list[Magnetorquer] = field(
        default_factory=lambda: cast(list[Magnetorquer], [])
    )
    thrusters: list[Thruster] = field(
        default_factory=lambda: cast(list[Thruster], [])
    )
    sensors: list[Sensor] = field(default_factory=lambda: cast(list[Sensor], []))
    N: int = 1
    estimator: AttitudeEstimator | None = None
    state_machine: ADCSStateMachine | None = None
    controller: Controller | None = None

    def __post_init__(self) -> None:
        if isinstance(self.N, bool) or self.N < 1:
            raise ValueError("N must be a positive integer")
