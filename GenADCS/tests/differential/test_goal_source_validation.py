"""Native capability checks must visit the same goal sources as the runtimes."""

import warnings

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    Goal,
    NadirGoal,
    Satellite,
    SatelliteGeometry,
    ZenithGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.python.hardware.OBC_subsystem.obc_subsystem import OBCSubsystem
from GenADCS.backends.python.hardware.OBC_subsystem.state_machine import (
    InFOV,
    Mode,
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
    ["adcs", "inherited", "overridden", "pair", "telecommand", "fov", "mission", "obc"],
)
def test_unregistered_goal_is_caught_before_native_conversion(
    backend: str, route: str
) -> None:
    validate_simulation_config(_satellite(route, NadirGoal()), backend)
    with pytest.raises(NotImplementedError, match="UnregisteredGoal"):
        validate_simulation_config(_satellite(route, UnregisteredGoal()), backend)


@pytest.mark.parametrize("backend", ["C", "Rust"])
@pytest.mark.parametrize("route", ["adcs", "inherited"])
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


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("binding", [123, ("hold",), (42, NadirGoal()), ("hold", 123)])
def test_malformed_obc_binding_fails_before_dispatch(backend: str, binding: object) -> None:
    sat = _satellite("inherited", NadirGoal())
    sat.obc.state_machine.modes[0].bindings["adcs"] = binding
    with pytest.raises(ValueError, match="parent.*adcs"):
        validate_simulation_config(sat, backend)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("key", ["actuator", "sensor", "goal", "ADCS"])
def test_likely_binding_typos_warn_without_changing_metadata(backend: str, key: str) -> None:
    sat = _satellite("inherited", NadirGoal())
    child = sat.obc.state_machine.modes[0].submodes[0]
    child.bindings = {"payload": {"camera": False}, key: {}}
    with pytest.warns(UserWarning, match=f"leaf.*{key}") as warnings_seen:
        validate_simulation_config(sat, backend)
    assert len(warnings_seen) == 1
    assert child.bindings == {"payload": {"camera": False}, key: {}}


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_extra_obc_metadata_is_preserved_without_warnings(backend: str) -> None:
    sat = _satellite("pair", NadirGoal())
    parent = sat.obc.state_machine.modes[0]
    parent.bindings = {"payload": {"camera": False}, "description": "Coast"}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        validate_simulation_config(sat, backend)
    assert parent.bindings == {"payload": {"camera": False}, "description": "Coast"}
