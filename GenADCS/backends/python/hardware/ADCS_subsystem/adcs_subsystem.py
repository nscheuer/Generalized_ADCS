from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import cast

from .actuators import Magnetorquer, ReactionWheel, Thruster
from .controllers import Controller
from .estimator.attitude_estimator.base import AttitudeEstimator
from .estimator.orbit_estimator.base import OrbitEstimator
from .sensors import (
    GNSS,
    Accelerometer,
    AutonomousStarTracker,
    CoarseSunSensor,
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
    Magnetometer,
    Sensor,
)
from .state_machine import ADCSStateMachine


_SensorConfig = (
    Sensor
    | Accelerometer
    | AutonomousStarTracker
    | CoarseSunSensor
    | FineEarthSensor
    | FineSunSensor
    | GNSS
    | Gyroscope
    | Magnetometer
)


@dataclass(slots=True)
class ADCSSubsystem:
    """Sensors, actuators, estimation and control for one spacecraft.

    ``N`` gives the number of solver steps between ADCS ticks. The first
    tick is at zero. Sensor and actuator order determines the order of
    readings and commands within each output field. Construction and
    assignment store each device sequence as a tuple. To change membership
    before a run, assign a new sequence. The devices retain their identity.

    ``estimator`` and ``controller`` provide the subsystem defaults. A
    ``state_machine`` can select them by mode. An ``orbit_estimator``
    requires a GNSS receiver. With ``use_estimated_orbit=True``, attitude
    references use the estimated orbit once available. A controller that
    needs an orbit requires a GNSS fix or an orbit filter prior.
    """

    reaction_wheels: Sequence[ReactionWheel] = ()
    magnetorquers: Sequence[Magnetorquer] = ()
    thrusters: Sequence[Thruster] = ()
    sensors: Sequence[_SensorConfig] = ()
    N: int = 1
    estimator: AttitudeEstimator | None = None
    state_machine: ADCSStateMachine | None = None
    controller: Controller | None = None
    # Optional orbit estimator on the GNSS readings. With use_estimated_orbit
    # the attitude-estimator references and the goal use its estimate.
    orbit_estimator: OrbitEstimator | None = None
    use_estimated_orbit: bool = True

    def __setattr__(self, name: str, value: object) -> None:
        if name in ("reaction_wheels", "magnetorquers", "thrusters", "sensors"):
            value = tuple(cast(Iterable[object], value))
        object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        if isinstance(self.N, bool) or self.N < 1:
            raise ValueError("N must be a positive integer")
        if self.orbit_estimator is not None and not any(
            type(sensor).__name__ == "GNSS" for sensor in self.sensors
        ):
            raise ValueError("an orbit estimator requires at least one GNSS sensor")
        if not isinstance(self.use_estimated_orbit, bool):
            raise TypeError("use_estimated_orbit must be a bool")
