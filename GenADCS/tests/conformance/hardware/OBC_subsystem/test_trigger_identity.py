"""Only an exported condition can select a built-in compiled trigger."""

from importlib import import_module
from types import SimpleNamespace

import pytest

from GenADCS.backends.python.hardware import OBC_subsystem as obc
from GenADCS.backends.shared.mission import trigger_kind
from GenADCS.backends.shared.validation import validate_simulation_config


@pytest.mark.parametrize("backend", ("python", "cpp", "rust"))
def test_builtin_triggers_keep_their_identity(backend: str) -> None:
    api = import_module(f"GenADCS.backends.{backend}.hardware.OBC_subsystem")
    assert trigger_kind(api.After(0.5)) == "After"
    assert trigger_kind(api.Telecommand("SAFE")) == "Telecommand"
    assert trigger_kind(api.And([api.InEclipse(), api.After(0.5)])) == "And"


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("nested", (False, True))
def test_unsupported_condition_is_rejected_before_compilation(backend: str, nested: bool) -> None:
    disguised = type("After", (obc.After,), {})(0.5)
    trigger = obc.And((obc.InEclipse(), disguised)) if nested else disguised
    machine = obc.StateMachine(
        "idle",
        [obc.Mode("idle"), obc.Mode("safe")],
        [obc.Transition("idle", "safe", trigger)],
    )
    satellite = SimpleNamespace(
        adcs=SimpleNamespace(
            N=1,
            sensors=(),
            reaction_wheels=(),
            magnetorquers=(),
            thrusters=(),
            controller=None,
            estimator=None,
            state_machine=None,
        ),
        obc=obc.OBCSubsystem(state_machine=machine),
    )
    with pytest.raises(NotImplementedError, match="Unsupported OBC trigger: After"):
        validate_simulation_config(satellite, backend)


def test_a_non_trigger_is_a_type_error() -> None:
    with pytest.raises(TypeError, match="Expected an OBC trigger"):
        trigger_kind(type("After", (), {"duration": 0.5})())


def test_non_trigger_on_the_left_of_and_is_unsupported() -> None:
    # A plain object has no __and__ and Trigger defines no __rand__.
    with pytest.raises(TypeError, match="unsupported operand"):
        _ = object() & obc.After(0.5)  # type: ignore[operator]


def test_non_trigger_on_the_right_of_and_is_named() -> None:
    with pytest.raises(TypeError, match="expected Trigger, got object"):
        _ = obc.After(0.5) & object()  # type: ignore[operator]
