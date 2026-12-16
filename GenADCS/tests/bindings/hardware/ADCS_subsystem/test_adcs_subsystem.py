"""Python-facing ownership, constructor, and behavior tests for ADCS bindings."""

import gc
import weakref
from typing import Any

import pytest


def make_wheel(api: Any) -> Any:
    return api.ReactionWheel((1, 0, 0), (0, 0, 1), 0.02, 0.1, 2.0)


def make_magnetorquer(api: Any) -> Any:
    return api.Magnetorquer((0, 1, 0), (1, 0, 0), 0.25)


def test_subsystem_retains_devices_independently_of_input_lists(subsystem_backend: Any) -> None:
    wheel, torquer = make_wheel(subsystem_backend), make_magnetorquer(subsystem_backend)
    wheels, torquers = [wheel], [torquer]
    system = subsystem_backend.ADCSSubsystem(wheels, torquers)
    wheels.clear()
    torquers.clear()
    assert system.reaction_wheels[0] is wheel
    assert system.magnetorquers[0] is torquer
    system.reaction_wheels = []
    assert system.reaction_wheels == ()


def test_device_and_subsystem_keep_references_and_release_on_replacement(
    subsystem_backend: Any,
) -> None:
    class Retained:
        pass

    position = Retained()
    position_ref = weakref.ref(position)
    wheel = subsystem_backend.ReactionWheel(position, position, 0.1, 0.2, 1.0)
    del position
    gc.collect()
    assert wheel.position is wheel.orientation is position_ref()
    wheel.noise = 0.02
    wheel.bias = -0.01
    system = subsystem_backend.ADCSSubsystem([wheel], [])
    del wheel
    gc.collect()
    assert (system.reaction_wheels[0].noise, system.reaction_wheels[0].bias) == (0.02, -0.01)
    del system
    gc.collect()
    assert position_ref() is None


@pytest.mark.parametrize("subsystem_backend_name", ("cpp",), indirect=True)
def test_mode_estimator_survives_state_machine_copies(subsystem_backend: Any) -> None:
    api = subsystem_backend
    estimator = api.AttitudeQUEST()
    ref = weakref.ref(estimator)
    mode = api.ADCSMode("safe", estimator=estimator)
    machine = api.ADCSStateMachine(initial="safe", modes=[mode])
    del estimator, mode
    gc.collect()
    assert ref() is not None
    assert machine.modes[0].estimator is ref()
    del machine
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("subsystem_backend_name", ("cpp",), indirect=True)
def test_mode_estimator_is_read_only_and_released_with_last_copy(subsystem_backend: Any) -> None:
    api = subsystem_backend
    estimator = api.AttitudeQUEST()
    ref = weakref.ref(estimator)
    mode = api.ADCSMode("safe", estimator=estimator)
    with pytest.raises(AttributeError):
        mode.estimator = api.AttitudeTRIAD()
    with pytest.raises(TypeError, match="AttitudeEstimator"):
        api.ADCSMode("safe", estimator=object())
    machine = api.ADCSStateMachine(initial="safe", modes=[mode])
    copy = machine.modes[0]
    del estimator, mode, machine
    gc.collect()
    assert ref() is not None
    assert copy.estimator is ref()
    with pytest.raises(AttributeError):
        copy.estimator = None
    del copy
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize("bad", (0.0, -1.0, float("nan"), float("inf")))
def test_wheel_limit_setters_reject_what_the_constructor_rejects(
    subsystem_backend: Any, bad: float
) -> None:
    wheel = subsystem_backend.ReactionWheel((0, 0, 0), (0, 0, 1), 0.04, 0.2, 5.0)
    for field, value in (("rotational_inertia", 0.04), ("max_torque", 0.2), ("max_momentum", 5.0)):
        with pytest.raises(ValueError, match=f"^{field} must be finite and positive$"):
            setattr(wheel, field, bad)
        assert getattr(wheel, field) == value
        setattr(wheel, field, 2.0 * value)
        assert getattr(wheel, field) == 2.0 * value
