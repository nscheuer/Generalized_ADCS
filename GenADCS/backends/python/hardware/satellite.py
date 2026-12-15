from dataclasses import dataclass, field

from .ADCS_subsystem import ADCSSubsystem
from .OBC_subsystem import OBCSubsystem
from .satellite_geometry import SatelliteGeometry
from .state_machine import StateMachine


@dataclass(slots=True)
class Satellite:
    r"""Top-level satellite hardware configuration.

    :param geometry: Satellite structural geometry and mass properties.
    :type geometry: SatelliteGeometry
    :param adcs: Attitude Determination and Control System subsystem.
    :type adcs: ADCSSubsystem
    :param obc: Optional On-Board Computer subsystem.
    :type obc: OBCSubsystem | None
    :param state_machine: Top-level spacecraft mode state machine.
    :type state_machine: ~GenADCS.backends.python.hardware.state_machine.state_machine.StateMachine
    """

    geometry: SatelliteGeometry
    adcs: ADCSSubsystem = field(default_factory=ADCSSubsystem)
    obc: OBCSubsystem | None = None
    state_machine: StateMachine = field(default_factory=StateMachine)
