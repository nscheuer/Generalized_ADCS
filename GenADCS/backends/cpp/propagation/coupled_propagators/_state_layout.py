"""State packing for the C coupled backend."""
import numpy as np

from GenADCS.backends.shared._sgp4_time import stepped_orbit
from GenADCS.backends.shared._runtime_spec import (
    QUATERNION,
    RATES,
    POSITION,
    VELOCITY,
    WHEEL_MOMENTUM,
)
from GenADCS.backends.cpp.state import AttitudeState, OrbitalState, State, WheelMomentumState

def pack_state(state, wheel_count):
    momentum = np.asarray(state.internal.wheel_momentum, dtype=np.float64)
    if momentum.size != wheel_count:
        raise ValueError(f"expected {wheel_count} wheel momenta, got {momentum.size}")
    return np.concatenate((state.attitude.quaternion_array, state.attitude.rates,
                           state.orbit.position, state.orbit.velocity, momentum))

def unpack_state(values, initial_state, elapsed_s):
    return State(
        AttitudeState(values[QUATERNION].copy(), values[RATES].copy()),
        stepped_orbit(
            OrbitalState.from_cartesian,
            initial_state.orbit,
            elapsed_s,
            values[POSITION].copy(),
            values[VELOCITY].copy(),
        ),
        WheelMomentumState(wheel_momentum=values[WHEEL_MOMENTUM].copy()),
    )
