"""Onboard wheel fractions use the design capacity. The plant clips at its own limit."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    QuaternionPD,
    ReactionWheel,
    Transition,
    WheelSaturationAbove,
    WheelSaturationBelow,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.OBC_subsystem import FDIR, WheelSaturationMonitor


def _solver(path: str) -> Solver | CoupledSolver:
    if path == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
            tf=1.0,
            progress=False,
        )
    prop = CoupledDOP853Propagator(0.25) if path == "dop853" else CoupledRK4Propagator(0.25)
    return CoupledSolver(prop, tf=1.0, progress=False)


def _spacecraft(
    capacity: float, rotor_inertia: float, obc: OBCSubsystem | None = None
) -> Satellite:
    wheel = ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), rotor_inertia, 0.005, capacity)
    mode = ADCSMode(
        "point",
        goal=QuaternionGoal([np.cos(0.5), 0.0, 0.0, -np.sin(0.5)]),
        controller=AttitudeController(QuaternionPD(kp=0.1, kd=0.0)),
    )
    return Satellite(
        SatelliteGeometry(4.0, 0.1 * np.eye(3)),
        adcs=ADCSSubsystem(
            reaction_wheels=[wheel],
            state_machine=ADCSStateMachine(initial="point", modes=[mode]),
        ),
        obc=obc,
    )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("condition", ["above", "below", "monitor"])
@pytest.mark.parametrize("design_limit", [0.001, 0.004])
def test_wheel_monitor_uses_design_capacity(
    backend: str, path: str, condition: str, design_limit: float
) -> None:
    threshold = 0.75
    guard = WheelSaturationBelow if condition == "below" else WheelSaturationAbove
    monitor = condition == "monitor"
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="wait",
            modes=[Mode("wait"), Mode("ready")],
            transitions=[] if monitor else [Transition("wait", "ready", guard(threshold))],
        ),
        fdir=FDIR([WheelSaturationMonitor(threshold)], safe_mode="ready") if monitor else None,
    )
    # Exactly half full physically. The two designs see 100% and 25%.
    # Supplied momentum is already in N m s. A different assumed rotor
    # inertia must not rescale that observable as if it were wheel speed.
    limit = 0.002
    initial = -0.001
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
        WheelMomentumState(wheel_momentum=[initial]),
    )
    fields = (
        simulate(
            _spacecraft(limit, 1e-4, obc),
            Environment(),
            DynamicsConfig(forces=[], torques=[]),
            state,
            _solver(path),
            backend=backend,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
            model_satellite=_spacecraft(design_limit, 4e-4),
            resultsformat=ResultsFormat(obc_mode=True, satellite_wheel_momenta=True),
        )
        .satellites["sat_000"]
        .fields
    )
    fraction = abs(initial) / design_limit
    triggered = fraction < threshold if condition == "below" else fraction > threshold
    np.testing.assert_array_equal(fields["obc_mode"][:, 0], int(triggered))
    h = fields["satellite_wheel_momenta"][:, 0]
    assert h[0] == initial
    assert np.max(np.abs(h)) <= limit
    assert abs(h[-1]) == pytest.approx(limit, abs=1e-13, rel=0)
