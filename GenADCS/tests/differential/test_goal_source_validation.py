"""Capability checks must visit the same goal sources as the runtimes."""

import warnings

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


def _satellite(
    route: str,
    goal: Goal,
    *,
    child_metadata: dict[str, object] | None = None,
    parent_metadata: dict[str, object] | None = None,
) -> Satellite:
    child_bindings = dict(child_metadata or {})
    parent_bindings = dict(parent_metadata or {})
    adcs_schedule = [(0.0, "hold")]
    transitions: list[Transition] = []
    if route == "adcs":
        adcs_schedule.append((1.0, goal))
    elif route == "inherited":
        parent_bindings["adcs"] = goal
    elif route == "pair":
        child_bindings["adcs"] = ("hold", goal)
    elif route == "overridden":
        parent_bindings["adcs"] = goal
        child_bindings["adcs"] = "hold"
    elif route == "telecommand":
        transitions.append(Transition("*", "safe", Telecommand("go", goal=goal)))
    elif route == "fov":
        transitions.append(Transition("*", "safe", InFOV(0.0, 0.0, goal=goal)))
    elif route == "nested":
        inner = HoldFor(Not(InFOV(0.0, 0.0, goal=goal)), 1.0)
        trigger = After(1.0) & (inner | After(2.0))
        transitions.append(Transition("*", "safe", trigger))
    elif route not in ("mission", "obc"):
        raise AssertionError(route)
    leaf = Mode("leaf", bindings=child_bindings)
    parent = Mode("parent", submodes=[leaf], bindings=parent_bindings)
    mission = StateMachine("parent", [parent, Mode("safe")], transitions)
    obc = OBCSubsystem(state_machine=mission)
    machine = ADCSStateMachine("hold", [ADCSMode("hold")], timeline=adcs_schedule)
    if route == "mission":
        mission.timeline.append((1.0, "go", goal))
    elif route == "obc":
        obc.timeline.append((1.0, "go", goal))
    return Satellite(
        SatelliteGeometry(12.0, np.diag([0.1, 0.11, 0.12])),
        adcs=ADCSSubsystem(state_machine=machine),
        obc=obc,
    )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize(
    "route",
    ["adcs", "inherited", "overridden", "pair", "telecommand", "fov", "nested", "mission", "obc"],
)
def test_unregistered_goal_is_caught_before_compilation(backend: str, route: str) -> None:
    validate_simulation_config(_satellite(route, NadirGoal()), backend)
    with pytest.raises(NotImplementedError, match="UnregisteredGoal"):
        validate_simulation_config(_satellite(route, UnregisteredGoal()), backend)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("route", ["adcs", "inherited", "nested"])
def test_same_name_does_not_register_a_different_goal(backend: str, route: str) -> None:
    # Neither the inherited implementation nor a copied name registers this class.
    impostor = type("NadirGoal", (ZenithGoal,), {"__module__": NadirGoal.__module__})
    validate_simulation_config(_satellite(route, ZenithGoal()), backend)
    sat = _satellite(route, impostor())
    with pytest.raises(NotImplementedError, match="NadirGoal.*built-in"):
        validate_simulation_config(sat, backend)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_adcs_mode_and_command_names_are_not_goals(backend: str) -> None:
    sat = _satellite("overridden", NadirGoal())
    sat.obc.timeline[:] = [(0.0, "command"), (1.0, "another", None)]
    validate_simulation_config(sat, backend)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("key", ["actuator", "sensor", "goal", "ADCS"])
def test_likely_binding_typos_warn_without_changing_metadata(backend: str, key: str) -> None:
    sat = _satellite("inherited", NadirGoal(), child_metadata={"payload": {"camera": False}, key: {}})
    child = sat.obc.state_machine.modes[0].submodes[0]
    with pytest.warns(UserWarning, match=f"leaf.*{key}") as warnings_seen:
        validate_simulation_config(sat, backend)
    assert len(warnings_seen) == 1
    assert child.bindings == {"payload": {"camera": False}, key: {}}


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_extra_obc_metadata_is_preserved_without_warnings(backend: str) -> None:
    sat = _satellite("pair", NadirGoal(), parent_metadata={"payload": {"camera": False}, "description": "Coast"})
    parent = sat.obc.state_machine.modes[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        validate_simulation_config(sat, backend)
    assert parent.bindings == {"payload": {"camera": False}, "description": "Coast"}
