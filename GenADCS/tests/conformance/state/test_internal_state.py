from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


def test_empty_and_finite_momentum(state_backend: Any) -> None:
    assert np.asarray(state_backend.InternalState().wheel_momentum).size == 0
    source = np.array([1.5, -2], dtype=np.float32)
    state = state_backend.InternalState(source)
    np.testing.assert_array_equal(state.wheel_momentum, [1.5, -2])
    source[0] = 9
    assert np.asarray(state.wheel_momentum)[0] == 1.5


@pytest.mark.parametrize("momentum", (1.0, [[1, 2]], [np.nan], [np.inf]))
def test_invalid_momentum_rejected(state_backend: Any, momentum: Any) -> None:
    with pytest.raises(ValueError):
        state_backend.InternalState(momentum)


def _subsystem(state_backend: Any) -> Any:
    """Two real reaction wheels (2e-4 and 5e-4 kg m^2) from the same backend."""
    name = state_backend.__name__.split(".")[2]
    adcs = import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem")
    limits = {"max_torque": 1e-3, "max_momentum": 0.1}
    wheels = [
        adcs.ReactionWheel((0, 0, 0), (1, 0, 0), rotational_inertia=2e-4, **limits),
        adcs.ReactionWheel((0, 0, 0), (0, 0, 1), rotational_inertia=5e-4, **limits),
    ]
    return adcs.ADCSSubsystem(reaction_wheels=wheels)


def test_wheel_momentum_from_subsystem_starts_at_rest(state_backend: Any) -> None:
    state = state_backend.WheelMomentumState(_subsystem(state_backend))
    np.testing.assert_array_equal(state.wheel_momentum, [0.0, 0.0])


def test_wheel_state_copies_stored_momentum_per_wheel(state_backend: Any) -> None:
    legacy = SimpleNamespace(h=0.025)
    both = SimpleNamespace(h=-0.015, rotational_inertia=2e-4)
    modern = _subsystem(state_backend).reaction_wheels[0]
    source = SimpleNamespace(reaction_wheels=[legacy, modern, both])
    state = state_backend.WheelMomentumState(source)
    legacy.h = 0.0
    both.h = 0.0
    np.testing.assert_array_equal(state.wheel_momentum, [0.025, 0.0, -0.015])


def test_explicit_speed_overrides_stored_momentum(state_backend: Any) -> None:
    wheel = SimpleNamespace(h=0.025, rotational_inertia=2e-4)
    source = SimpleNamespace(reaction_wheels=[wheel])
    state = state_backend.WheelMomentumState(source, wheel_speed=[-300.0])
    np.testing.assert_allclose(state.wheel_momentum, [-0.06], rtol=1e-14)
    assert wheel.h == 0.025


def test_invalid_stored_momentum_is_not_replaced_by_zero(state_backend: Any) -> None:
    wheel = SimpleNamespace(h=np.nan, rotational_inertia=2e-4)
    with pytest.raises(ValueError):
        state_backend.WheelMomentumState(SimpleNamespace(reaction_wheels=[wheel]))


def test_missing_wheel_attributes_are_rejected(state_backend: Any) -> None:
    with pytest.raises(AttributeError):
        state_backend.WheelMomentumState(SimpleNamespace(reaction_wheels=[object()]))
    source = SimpleNamespace(reaction_wheels=[SimpleNamespace(h=0.025)])
    with pytest.raises(AttributeError):
        state_backend.WheelMomentumState(source, wheel_speed=[300.0])


def test_wheel_momentum_from_subsystem_and_wheel_speeds(state_backend: Any) -> None:
    # h = J * speed: 2e-4 * 300 = 0.06 N m s and 5e-4 * -80 = -0.04 N m s.
    state = state_backend.WheelMomentumState(
        _subsystem(state_backend), wheel_speed=[300.0, -80.0]
    )
    np.testing.assert_allclose(state.wheel_momentum, [0.06, -0.04], rtol=1e-14)


def test_wheel_speed_needs_a_subsystem_and_one_value_per_wheel(
    state_backend: Any,
) -> None:
    with pytest.raises(ValueError, match="wheel_speed requires a subsystem"):
        state_backend.WheelMomentumState(wheel_speed=[1.0])
    with pytest.raises(ValueError, match="one value per reaction wheel"):
        state_backend.WheelMomentumState(
            _subsystem(state_backend), wheel_speed=[1.0, 2.0, 3.0]
        )
    with pytest.raises(ValueError):
        state_backend.WheelMomentumState(
            _subsystem(state_backend), wheel_speed=[np.inf, 0.0]
        )


def test_wheel_sources_are_mutually_exclusive(state_backend: Any) -> None:
    with pytest.raises(ValueError):
        state_backend.WheelMomentumState(
            SimpleNamespace(reaction_wheels=[]), wheel_momentum=[]
        )
