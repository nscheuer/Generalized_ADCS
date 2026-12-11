"""Thruster opt-in of the split (Keplerian) solver, shared by every backend.

The split solver flies a two-body orbit. ``Solver(ignore_thruster_force=True)``
lets it run thrusters anyway: their torque acts on the attitude, their net
force is not applied to the orbit. Each backend's ``simulate()`` reads the flag
with :func:`ignore_thruster_force` and warns once with
:func:`warn_thruster_force_ignored`.
"""

from __future__ import annotations

import warnings
from typing import Any

__all__ = [
    "ThrusterForceIgnoredWarning",
    "ignore_thruster_force",
    "warn_thruster_force_ignored",
]


class ThrusterForceIgnoredWarning(UserWarning):
    """A split-solver run applies thruster torque but not thruster force."""


def ignore_thruster_force(solver: Any) -> bool:
    """Return the split solver's ``ignore_thruster_force`` flag.

    :raises TypeError: If the flag is not a bool.
    """
    value = getattr(solver, "ignore_thruster_force", False)
    if not isinstance(value, bool):
        raise TypeError("ignore_thruster_force must be a bool")
    return value


def warn_thruster_force_ignored(satellite: Any, stacklevel: int = 3) -> None:
    """Warn once that the two-body orbit ignores the thrusters' net force.

    Only satellites with a thruster of non-zero thrust warn. A disabled
    thruster counts, because an OBC state or ADCS mode can enable it.
    """
    thrusters = getattr(satellite.adcs, "thrusters", None) or ()
    if any(max(0.0, float(t.thrust) + float(t.bias)) > 0.0 for t in thrusters):
        warnings.warn(
            "Solver(ignore_thruster_force=True): the split (Keplerian) solver "
            "applies thruster torque to the attitude, but the two-body orbit "
            "ignores the thrusters' net force; use a CoupledSolver to apply it",
            ThrusterForceIgnoredWarning,
            stacklevel=stacklevel,
        )
