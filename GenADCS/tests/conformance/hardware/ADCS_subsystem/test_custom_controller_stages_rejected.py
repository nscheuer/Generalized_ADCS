"""A user-defined controller stage is rejected before integration on every backend.

The compiled attitude-controller kernel runs each of its four stages by a fixed
``kind``. On the Python backend a stage of any other type used to be run as
something else without a message: a custom allocator as L-infinity allocation,
a custom feedback as a zero torque, a custom feedforward as none, a custom
desaturation as none. C++ and Rust raise ``NotImplementedError`` naming the
stage, and the Python backend now raises the same error before it integrates
(``simulate()`` is called here with a configuration that cannot run, so a run
that is not rejected would fail differently).

Also checked: the built-in stages of ``AttitudeController`` pass validation on
every backend, in the controller of the subsystem and in a state-machine mode.
"""

from types import SimpleNamespace

import pytest

from GenADCS.backends.python import simulate
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
    AttitudeController,
    L2Allocator,
    LInfinityAllocator,
    LPAllocator,
    MRPFeedbackLinearized,
    NoDesaturation,
    Passthrough,
    QPAllocator,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal
from GenADCS.backends.shared.validation import validate_simulation_config

BACKENDS = ("Python", "C", "Rust")


def _satellite(controller=None, state_machine=None):
    adcs = SimpleNamespace(
        N=1,
        sensors=(),
        reaction_wheels=(),
        magnetorquers=(),
        thrusters=(),
        estimator=None,
        controller=controller,
        state_machine=state_machine,
    )
    return SimpleNamespace(adcs=adcs, obc=None)


def _controller(**stages):
    """Same type name as the real controller, with stages that can be replaced."""
    values = {"feedback": None, "feedforward": None, "allocator": None, "desaturation": None}
    values.update(stages)
    return type("AttitudeController", (), values)()


class CustomAllocator:
    pass


class CustomFeedback:
    pass


class CustomFeedforward:
    pass


class CustomDesaturation:
    pass


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("stages", "match"),
    [
        ({"allocator": CustomAllocator()}, "Allocator 'CustomAllocator'"),
        ({"feedback": CustomFeedback()}, "Feedback 'CustomFeedback'"),
        ({"feedforward": CustomFeedforward()}, "Feedforward 'CustomFeedforward'"),
        ({"desaturation": CustomDesaturation()}, "Desaturation 'CustomDesaturation'"),
    ],
)
def test_custom_stage_is_rejected(backend: str, stages: dict, match: str) -> None:
    satellite = _satellite(controller=_controller(**stages))
    with pytest.raises(NotImplementedError, match=match):
        simulate(satellite, None, None, None, None, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_custom_stage_in_a_state_machine_mode_is_rejected(backend: str) -> None:
    mode = SimpleNamespace(
        name="m", goal=NadirGoal(), controller=_controller(allocator=CustomAllocator())
    )
    satellite = _satellite(state_machine=SimpleNamespace(modes=(mode,)))
    with pytest.raises(NotImplementedError, match="Allocator 'CustomAllocator'"):
        simulate(satellite, None, None, None, None, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "allocator", (L2Allocator, LInfinityAllocator, LPAllocator, QPAllocator)
)
@pytest.mark.parametrize("feedback", (QuaternionPD, MRPFeedbackLinearized))
def test_built_in_stages_are_accepted(backend: str, allocator, feedback) -> None:
    controller = AttitudeController(
        feedback=feedback(kp=1.0, kd=1.0),
        feedforward=Passthrough(),
        allocator=allocator(),
        desaturation=NoDesaturation(),
    )
    validate_simulation_config(_satellite(controller=controller), backend)
    mode = SimpleNamespace(name="m", goal=NadirGoal(), controller=controller)
    validate_simulation_config(
        _satellite(state_machine=SimpleNamespace(modes=(mode,))), backend
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_same_name_allocator_subclass_is_rejected(backend):
    custom = type("L2Allocator", (L2Allocator,), {"kind": -1})
    controller = AttitudeController(
        feedback=QuaternionPD(kp=1.0, kd=1.0), allocator=custom()
    )
    with pytest.raises(NotImplementedError, match="Allocator 'L2Allocator'"):
        validate_simulation_config(_satellite(controller=controller), backend)


@pytest.mark.parametrize("module", ["python", "cpp", "rust"])
def test_direct_entry_rejects_an_unsupported_feedback_before_conversion(module: str) -> None:
    from importlib import import_module

    run = import_module(f"GenADCS.backends.{module}.simulate").simulate
    sat = _satellite(controller=_controller(feedback=CustomFeedback()))
    with pytest.raises(NotImplementedError, match="Feedback 'CustomFeedback'"):
        run(sat, None, None, None, None)
