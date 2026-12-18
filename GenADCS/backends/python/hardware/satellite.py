import warnings
from dataclasses import dataclass, field

from .ADCS_subsystem import ADCSSubsystem
from .OBC_subsystem import OBCSubsystem
from .satellite_geometry import SatelliteGeometry
from .state_machine import StateMachine


@dataclass(slots=True)
class Satellite:
    r"""Top-level satellite hardware configuration.

    Use ``state_machine=`` and ``obc=`` when supplying either optional component.
    The former Python positional order, with the OBC first, is deprecated.

    :param geometry: Satellite structural geometry and mass properties.
    :type geometry: SatelliteGeometry
    :param adcs: Attitude Determination and Control System subsystem.
    :type adcs: ADCSSubsystem
    :param state_machine: Top-level spacecraft mode state machine.
    :type state_machine: StateMachine
    :param obc: Optional On-Board Computer subsystem.
    :type obc: OBCSubsystem | None
    """

    geometry: SatelliteGeometry
    adcs: ADCSSubsystem = field(default_factory=ADCSSubsystem)
    state_machine: StateMachine = field(default_factory=StateMachine)
    obc: OBCSubsystem | None = None

    def __post_init__(self) -> None:
        """Recognize the former Python order before the OBC can be silently lost."""
        if isinstance(self.state_machine, OBCSubsystem) or (
            self.state_machine is None and isinstance(self.obc, StateMachine)
        ):
            if self.obc is not None and not isinstance(self.obc, StateMachine):
                raise TypeError("conflicting Satellite arguments, use state_machine= and obc=")
            warnings.warn(
                "Passing the OBC before the state machine is deprecated. Use state_machine= and obc=.",
                DeprecationWarning,
                stacklevel=3,
            )
            self.state_machine, self.obc = (
                StateMachine() if self.obc is None else self.obc,
                self.state_machine,
            )
        elif self.state_machine is None:
            self.state_machine = StateMachine()
