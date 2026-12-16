"""On-Board Computer (OBC) subsystem holding the mission state machine and FDIR."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, cast

from .fdir import FDIR
from .state_machine import StateMachine


@dataclass(slots=True)
class OBCSubsystem:
    """On-Board Computer executing the state machine and FDIR every ``N`` steps."""

    state_machine: StateMachine | None = None
    fdir: FDIR | None = None
    N: int = 1
    timeline: list[tuple[float, str] | tuple[float, str, Any]] = field(
        default_factory=lambda: cast(list[tuple[float, str] | tuple[float, str, Any]], [])
    )

    # With "hold", count ADCS updates from the first failed tick inclusive.
    estimator_failure: str = "raise"
    estimator_hold_ticks: int = 0

    def __post_init__(self) -> None:
        from GenADCS.backends.shared.validation import validate_estimator_failure

        validate_estimator_failure(self)
        if isinstance(self.N, bool) or self.N < 1:
            raise ValueError("N must be a positive integer")
        for entry in self.timeline:
            if len(entry) not in (2, 3):
                raise ValueError("timeline entries must be (time, command) or (time, command, goal)")
            t, cmd = entry[0], entry[1]
            if not math.isfinite(t) or t < 0.0:
                raise ValueError("timeline times must be finite and nonnegative")
            if not cmd:
                raise ValueError("timeline telecommand names must be nonempty")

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
