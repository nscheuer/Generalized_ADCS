"""On-Board Computer (OBC) subsystem holding the mission state machine and FDIR."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from GenADCS.backends.shared.mission import Command, command_timeline

from .fdir import FDIR
from .state_machine import StateMachine


@dataclass(frozen=True, slots=True)
class OBCSubsystem:
    """On-Board Computer executing the state machine and FDIR every ``N`` steps."""

    state_machine: StateMachine | None = None
    fdir: FDIR | None = None
    N: int = 1
    timeline: list[Command] = field(default_factory=list)

    # With "hold", count ADCS updates from the first failed tick inclusive.
    estimator_failure: str = "raise"
    estimator_hold_ticks: int = 0

    def __post_init__(self) -> None:
        from GenADCS.backends.shared.validation import validate_estimator_failure

        validate_estimator_failure(self)
        if isinstance(self.N, bool) or self.N < 1:
            raise ValueError("N must be a positive integer")
        object.__setattr__(self, "timeline", command_timeline(self.timeline))

    def to_puml(self, title: str | None = None) -> str:
        """Render this subsystem's state machine as a PlantUML (.puml) diagram."""
        if self.state_machine is None:
            raise ValueError("OBCSubsystem has no state_machine")
        return self.state_machine.to_puml(title=title)

    def export_puml(self, path: str | Path, title: str | None = None) -> Path:
        """Export this subsystem's state machine to a PlantUML (.puml) file."""
        if self.state_machine is None:
            raise ValueError("OBCSubsystem has no state_machine")
        return self.state_machine.export_puml(path, title=title)
