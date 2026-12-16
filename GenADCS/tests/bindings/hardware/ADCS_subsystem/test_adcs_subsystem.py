"""Python-facing ownership, constructor, and behavior tests for ADCS bindings."""

import gc
import weakref
from typing import Any

import numpy as np
import pytest


def make_wheel(api: Any) -> Any:
    return api.ReactionWheel((1, 0, 0), (0, 0, 1), 0.02, 0.1, 2.0)


def make_magnetorquer(api: Any) -> Any:
    return api.Magnetorquer((0, 1, 0), (1, 0, 0), 0.25)


def test_subsystem_defaults_and_list_ownership_quirks(
    subsystem_backend: Any, subsystem_backend_name: str
) -> None:
    first, second = subsystem_backend.ADCSSubsystem(), subsystem_backend.ADCSSubsystem()
    assert first.reaction_wheels == first.magnetorquers == []
    first.reaction_wheels = [make_wheel(subsystem_backend)]
    assert second.reaction_wheels == []

    wheel, torquer = make_wheel(subsystem_backend), make_magnetorquer(subsystem_backend)
    wheels, torquers = [wheel], [torquer]
    system = subsystem_backend.ADCSSubsystem(wheels, torquers)
    assert system.reaction_wheels[0] is wheel and system.magnetorquers[0] is torquer
    if subsystem_backend_name == "cpp":
        assert system.reaction_wheels is wheels
        wheels.append(make_wheel(subsystem_backend))
        assert len(system.reaction_wheels) == 2
    else:
        assert system.reaction_wheels is not wheels
        wheels.append(make_wheel(subsystem_backend))
        assert len(system.reaction_wheels) == 1
        exposed = system.reaction_wheels
        exposed.clear()
        assert len(system.reaction_wheels) == 1
        system.reaction_wheels = exposed
        assert system.reaction_wheels == []


def test_device_and_subsystem_keep_references_and_release_on_replacement(
    subsystem_backend: Any,
) -> None:
    # Keep a weak reference while supplying a valid vector to each binding.
    class Retained(list[int]):
        pass

    position = Retained([0, 0, 1])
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
def test_mode_estimator_replacement_and_release(subsystem_backend: Any) -> None:
    api = subsystem_backend
    first, second = api.AttitudeQUEST(), api.AttitudeTRIAD()
    first_ref, second_ref = weakref.ref(first), weakref.ref(second)
    mode = api.ADCSMode("safe", estimator=first)
    mode.estimator = second
    with pytest.raises(TypeError, match="AttitudeEstimator"):
        mode.estimator = object()
    machine = api.ADCSStateMachine(initial="safe", modes=[mode])
    del first, second, mode
    gc.collect()
    assert first_ref() is None
    assert second_ref() is not None
    copy = machine.modes[0]
    del machine
    gc.collect()
    assert second_ref() is not None
    assert copy.estimator is second_ref()
    copy.estimator = None
    gc.collect()
    assert copy.estimator is None
    assert second_ref() is None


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


@pytest.mark.parametrize("subsystem_backend_name", ("rust",), indirect=True)
@pytest.mark.parametrize("field", ("position", "orientation", "misalignment"))
def test_rust_wheel_vector_validation_is_atomic(subsystem_backend: Any, field: str) -> None:
    values = {
        "position": (1, 0, 0),
        "orientation": (0, 0, 2),
        "misalignment": (0, 0, 0),
        "rotational_inertia": 0.02,
        "max_torque": 0.1,
        "max_momentum": 2.0,
    }
    wheel = subsystem_backend.ReactionWheel(**values)
    valid = np.array([0.25, -0.75, 2.0])
    setattr(wheel, field, valid)
    assert getattr(wheel, field) is valid
    invalid: list[Any] = [
        object(), ["bad", 0, 1], [], [1, 2], [1, 2, 3, 4], [[1, 2, 3]], np.ones((3, 1)),
        [1j, 0, 0], np.array([np.complex128(1j), 1, 2], dtype=object),
        np.array([1, 2, 3], dtype="datetime64[D]"),
        [10**400, 1, 2], [1, 2, np.nan], [np.inf, 1, 2], [1, -np.inf, 2],
    ]
    if field == "orientation":
        invalid.append([0, 0, 0])
    if field != "misalignment":
        invalid.append(None)
    for bad in invalid:
        with pytest.raises(ValueError, match=field):
            subsystem_backend.ReactionWheel(**{**values, field: bad})
        with pytest.raises(ValueError, match=field):
            setattr(wheel, field, bad)
        assert getattr(wheel, field) is valid
    np.testing.assert_array_equal(valid, [0.25, -0.75, 2.0])


@pytest.mark.parametrize("subsystem_backend_name", ("rust",), indirect=True)
def test_rust_wheel_default_misalignment_is_constructor_only(subsystem_backend: Any) -> None:
    wheel = subsystem_backend.ReactionWheel(
        (0, 0, 0), (0, 1, 0), 0.02, 0.1, 2.0, misalignment=None
    )
    assert wheel.misalignment == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="misalignment"):
        wheel.misalignment = None
    assert wheel.misalignment == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("subsystem_backend_name", ("rust",), indirect=True)
def test_rust_wheel_propagates_conversion_errors(subsystem_backend: Any) -> None:
    class BrokenVector:
        def __array__(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("failed to load wheel position")

    wheel = make_wheel(subsystem_backend)
    before = wheel.position
    with pytest.raises(ValueError, match="position") as error:
        wheel.position = [0, "invalid", 0]
    assert isinstance(error.value.__cause__, ValueError)
    with pytest.raises(RuntimeError, match="failed to load wheel position"):
        wheel.position = BrokenVector()
    assert wheel.position is before
