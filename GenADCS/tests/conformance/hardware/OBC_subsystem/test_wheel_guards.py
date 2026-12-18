"""OBC wheel guards distinguish an absent actuator from zero momentum."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    ReactionWheel,
    Transition,
)
from GenADCS.backends.python.hardware.OBC_subsystem import WheelAbove, WheelBelow


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("guard", [WheelBelow, WheelAbove])
@pytest.mark.parametrize("momentum", [None, 0.0, 0.05, -0.06])
def test_wheel_guard_requires_wheel_state(backend, guard, momentum):
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="wait",
            modes=[Mode("wait"), Mode("ready")],
            transitions=[Transition("wait", "ready", guard(0.05))],
        )
    )
    wheels = (
        []
        if momentum is None
        else [ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.001, 0.004, 0.1)]
    )
    sat = Satellite(
        SatelliteGeometry(4.0, 0.1 * np.eye(3)),
        adcs=ADCSSubsystem(reaction_wheels=wheels),
        obc=obc,
    )
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451545.0),
        (
            WheelMomentumState()
            if momentum is None
            else WheelMomentumState(wheel_momentum=np.array([momentum]))
        ),
    )
    rows = simulate(
        sat,
        Environment(),
        DynamicsConfig(),
        state,
        CoupledSolver(CoupledRK4Propagator(0.25), tf=0.5, progress=False),
        backend=backend,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal", on_missing="inhibit"),
        resultsformat=ResultsFormat(obc_mode=True),
    ).satellites["sat_000"]
    ready = momentum is not None and (
        abs(momentum) < 0.05 if guard is WheelBelow else abs(momentum) > 0.05
    )
    np.testing.assert_array_equal(rows.obc_mode.reshape(-1), np.full(3, int(ready)))
