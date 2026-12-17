"""The numeric state layout shared by both compiled integrators."""

import numpy as np
from numpy.typing import NDArray

from GenADCS.backends.shared._runtime_spec import (
    QUATERNION,
    RATES,
    POSITION,
    VELOCITY,
    WHEEL_MOMENTUM,
    BASE_SIZE as _BASE_SIZE,
)

from GenADCS.backends.python.state import (
    AttitudeState,
    OrbitalState,
    State,
    WheelMomentumState,
)

BASE_SIZE = _BASE_SIZE


def pack_state(state: State, wheel_count: int) -> NDArray[np.float64]:
    momentum = state.internal.wheel_momentum
    if momentum.size != wheel_count:
        raise ValueError(f"expected {wheel_count} wheel momenta, got {momentum.size}")
    return np.concatenate(
        (
            state.attitude.quaternion_array,
            state.attitude.rates,
            state.orbit.position,
            state.orbit.velocity,
            momentum,
        )
    )


def unpack_state(values: np.ndarray, initial_state: State, elapsed_s: float) -> State:
    return State(
        AttitudeState(values[QUATERNION].copy(), values[RATES].copy()),
        OrbitalState.from_cartesian(
            values[POSITION].copy(),
            values[VELOCITY].copy(),
            initial_state.orbit.julian_date + elapsed_s / 86400.0,
            initial_state.orbit.ephemeris,
        ),
        WheelMomentumState(wheel_momentum=values[WHEEL_MOMENTUM].copy()),
    )
