"""Native capability checks must visit the same goal sources as the runtimes."""

import numpy as np
import pytest

from GenADCS import ADCSSubsystem, Goal, NadirGoal, Satellite, SatelliteGeometry, ZenithGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.python.hardware.OBC_subsystem.obc_subsystem import OBCSubsystem
from GenADCS.backends.python.hardware.OBC_subsystem.state_machine import (
    After,
    HoldFor,
    InFOV,
    Mode,
    Not,
    StateMachine,
    Telecommand,
    Transition,
)
from GenADCS.backends.shared.validation import validate_simulation_config


class UnregisteredGoal(NadirGoal):
    """A goal that has no native registration."""


def _satellite(route: str, goal: Goal) -> Satellite:
    leaf = Mode("leaf")
    parent = Mode("parent", submodes=[leaf])
    mission = StateMachine("parent", [parent, Mode("safe")])
    obc = OBCSubsystem(state_machine=mission)
    machine = ADCSStateMachine("hold", [ADCSMode("hold")], timeline=[(0.0, "hold")])
    if route == "adcs":
        machine.timeline.append((1.0, goal))
    elif route == "inherited":
        parent.bindings["adcs"] = goal
    elif route == "pair":
        leaf.bindings["adcs"] = ("hold", goal)
    elif route == "overridden":
        parent.bindings["adcs"] = goal
        leaf.bindings["adcs"] = "hold"
    elif route == "telecommand":
        mission.transitions.append(
            Transition("*", "safe", Telecommand("go", goal=goal))
        )
    elif route == "fov":
        mission.transitions.append(Transition("*", "safe", InFOV(0.0, 0.0, goal=goal)))
    elif route == "nested":
        inner = HoldFor(Not(InFOV(0.0, 0.0, goal=goal)), 1.0)
        trigger = After(1.0) & (inner | After(2.0))
        mission.transitions.append(Transition("*", "safe", trigger))
    elif route == "mission":
        mission.timeline.append((1.0, "go", goal))
    elif route == "obc":
        obc.timeline.append((1.0, "go", goal))
    else:
        raise AssertionError(route)
    return Satellite(
        SatelliteGeometry(12.0, np.diag([0.1, 0.11, 0.12])),
        adcs=ADCSSubsystem(state_machine=machine),
        obc=obc,
    )


@pytest.mark.parametrize("backend", ["C", "Rust"])
@pytest.mark.parametrize(
    "route",
    ["adcs", "inherited", "overridden", "pair", "telecommand", "fov", "nested", "mission", "obc"],
)
def test_unregistered_goal_is_caught_before_native_conversion(
    backend: str, route: str
) -> None:
    validate_simulation_config(_satellite(route, NadirGoal()), backend)
    with pytest.raises(NotImplementedError, match="UnregisteredGoal"):
        validate_simulation_config(_satellite(route, UnregisteredGoal()), backend)


@pytest.mark.parametrize("backend", ["C", "Rust"])
@pytest.mark.parametrize("route", ["adcs", "inherited", "nested"])
def test_same_name_does_not_register_a_different_goal(backend: str, route: str) -> None:
    # Python sees a zenith goal. Native name-based conversion would point at nadir.
    impostor = type("NadirGoal", (ZenithGoal,), {"__module__": NadirGoal.__module__})
    validate_simulation_config(_satellite(route, ZenithGoal()), backend)
    sat = _satellite(route, impostor())
    validate_simulation_config(sat, "Python")
    with pytest.raises(NotImplementedError, match="NadirGoal.*built-in"):
        validate_simulation_config(sat, backend)


@pytest.mark.parametrize("backend", ["C", "Rust"])
def test_adcs_mode_and_command_names_are_not_goals(backend: str) -> None:
    sat = _satellite("overridden", NadirGoal())
    sat.obc.timeline = [(0.0, "command"), (1.0, "another", None)]
    validate_simulation_config(sat, backend)
