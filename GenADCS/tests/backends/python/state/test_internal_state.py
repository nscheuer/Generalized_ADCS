from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSSubsystem,
    ReactionWheel,
)
from GenADCS.backends.python.state.internal_state import (
    InternalState,
    WheelMomentumState,
)


def test_empty_default_is_independent() -> None:
    first, second = InternalState(), InternalState()
    assert np.asarray(first.wheel_momentum).shape == (0,)
    first.wheel_momentum = np.array([1.0])
    assert np.asarray(second.wheel_momentum).shape == (0,)


def test_momentum_is_finite_contiguous_float64_and_detached() -> None:
    source = np.array([1, 2], dtype=np.float32)
    state = InternalState(source)
    momentum = np.asarray(state.wheel_momentum)
    assert momentum.dtype == np.float64
    assert momentum.flags.c_contiguous
    source[0] = 99
    np.testing.assert_array_equal(state.wheel_momentum, [1, 2])


@pytest.mark.parametrize("momentum", [2, [[1, 2]], [1, np.inf], [np.nan]])
def test_rejects_invalid_momentum(momentum: object) -> None:
    with pytest.raises(ValueError, match="wheel_momentum must be a finite 1D array"):
        InternalState(momentum)


def _subsystem() -> ADCSSubsystem:
    wheels = [
        ReactionWheel((0, 0, 0), (1, 0, 0), rotational_inertia=2e-4, max_torque=1e-3, max_momentum=0.1),
        ReactionWheel((0, 0, 0), (0, 0, 1), rotational_inertia=5e-4, max_torque=1e-3, max_momentum=0.1),
    ]
    return ADCSSubsystem(reaction_wheels=wheels)


def test_wheel_state_from_real_wheels_starts_at_rest() -> None:
    state = WheelMomentumState(_subsystem())
    np.testing.assert_array_equal(state.wheel_momentum, [0.0, 0.0])
    assert isinstance(state, InternalState)


def test_wheel_state_from_wheel_speeds_is_inertia_times_speed() -> None:
    # 2e-4 kg m^2 * 300 rad/s = 0.06 N m s; 5e-4 kg m^2 * -80 rad/s = -0.04 N m s.
    subsystem = _subsystem()
    state = WheelMomentumState(subsystem, wheel_speed=[300.0, -80.0])
    np.testing.assert_allclose(state.wheel_momentum, [0.06, -0.04], rtol=1e-14)
    subsystem.reaction_wheels[0].rotational_inertia = 9.0
    np.testing.assert_allclose(state.wheel_momentum, [0.06, -0.04], rtol=1e-14)


def test_wheel_speed_needs_a_subsystem_and_one_value_per_wheel() -> None:
    with pytest.raises(ValueError, match="wheel_speed requires a subsystem"):
        WheelMomentumState(wheel_speed=[1.0])
    with pytest.raises(ValueError, match="one value per reaction wheel"):
        WheelMomentumState(_subsystem(), wheel_speed=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="wheel_momentum"):
        WheelMomentumState(_subsystem(), wheel_speed=[np.inf, 0.0])


def test_wheel_state_explicit_values_and_conflicting_inputs() -> None:
    state = WheelMomentumState(wheel_momentum=[3, 4])
    np.testing.assert_array_equal(state.wheel_momentum, [3, 4])
    with pytest.raises(ValueError, match="provide subsystem or wheel_momentum"):
        WheelMomentumState(SimpleNamespace(reaction_wheels=[]), wheel_momentum=[])


def test_replacing_momentum_copies_the_array_and_accepts_lists() -> None:
    state = InternalState([1, 2])
    replacement = np.array([3.0, 4.0])
    state.wheel_momentum = replacement
    replacement[0] = 99.0
    np.testing.assert_array_equal(state.wheel_momentum, [3, 4])
    state.wheel_momentum = [5, 6]
    np.testing.assert_array_equal(state.wheel_momentum, [5, 6])


def test_wheel_state_none_sources_and_empty_subsystem() -> None:
    assert np.asarray(WheelMomentumState().wheel_momentum).shape == (0,)
    assert np.asarray(
        WheelMomentumState(SimpleNamespace(reaction_wheels=[])).wheel_momentum
    ).shape == (0,)
