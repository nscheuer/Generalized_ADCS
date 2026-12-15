from dataclasses import dataclass, field
from typing import cast

from .actuators import Magnetorquer, ReactionWheel, Thruster
from .controllers import Controller
from .estimator.attitude_estimator.base import AttitudeEstimator
from .estimator.orbit_estimator.base import OrbitEstimator
from .sensors.sensor import Sensor
from .state_machine import ADCSStateMachine


@dataclass(slots=True)
class ADCSSubsystem:
    """Sensors, actuators, estimation and control for one spacecraft.

    ``N`` gives the number of solver steps between ADCS ticks. The first
    tick is at zero. The order of the sensor and actuator lists determines
    the order of their readings and commands within each output field.

    ``estimator`` and ``controller`` provide the subsystem defaults. A
    ``state_machine`` can select them by mode. An ``orbit_estimator``
    requires a GNSS receiver. With ``use_estimated_orbit=True``, attitude
    references and goals use the estimated orbit once available.
    """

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
    # Optional orbit estimator on the GNSS readings. With use_estimated_orbit
    # the attitude-estimator references and the goal use its estimate.
    orbit_estimator: OrbitEstimator | None = None
    use_estimated_orbit: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.N, bool) or self.N < 1:
            raise ValueError("N must be a positive integer")
        if self.orbit_estimator is not None and not any(
            type(sensor).__name__ == "GNSS" for sensor in self.sensors
        ):
            raise ValueError("an orbit estimator requires at least one GNSS sensor")
        if not isinstance(self.use_estimated_orbit, bool):
            raise TypeError("use_estimated_orbit must be a bool")
