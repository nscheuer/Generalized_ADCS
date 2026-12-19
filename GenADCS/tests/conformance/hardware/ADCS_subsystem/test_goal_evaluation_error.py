"""A goal that cannot be evaluated stops the run with an error on every backend.

``NadirGoal`` needs the along-track direction, the part of the velocity
perpendicular to the position. A body at rest has none, so the goal frame is
undefined: ``r x v = 0`` exactly. Python and C++ raise ``reference direction is
undefined``. Rust used to turn the error into a NaN goal, which the controller
then answered with a zero command, and the run finished without a sign of it.
"""

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    Passthrough,
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal

BACKENDS = ("Python", "C", "Rust")
PROPAGATORS = {"coupled_rk4": CoupledRK4Propagator, "coupled_dop853": CoupledDOP853Propagator}
DT = 0.5
TF = 2.0
RADIUS = 6_878_137.0


def _satellite() -> Satellite:
    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=tuple(axis),
            rotational_inertia=1e-5,
            max_torque=1.0,
            max_momentum=10.0,
        )
        for axis in np.eye(3)
    ]
    machine = ADCSStateMachine(
        initial="track",
        modes=[
            ADCSMode(
                "track",
                goal=NadirGoal(),
                controller=AttitudeController(
                    feedback=QuaternionPD(kp=0.01, kd=0.04),
                    feedforward=Passthrough(),
                    allocator=L2Allocator(),
                ),
            )
        ],
    )
    return Satellite(
        geometry=SatelliteGeometry(mass=10.0, inertia=0.1 * np.eye(3), panels=[]),
        adcs=ADCSSubsystem(reaction_wheels=wheels, N=1, state_machine=machine),
    )


def _run(backend: str, propagator: str, velocity: tuple[float, float, float]):
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0), velocity=velocity, julian_date=2_461_000.5
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    return simulate(
        _satellite(),
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(PROPAGATORS[propagator](dt=DT), tf=TF, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=1, goal_attitude=True),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    )


@pytest.mark.parametrize("propagator", PROPAGATORS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_degenerate_goal_raises(backend: str, propagator: str) -> None:
    with pytest.raises(Exception, match="reference direction is undefined"):
        _run(backend, propagator, (0.0, 0.0, 0.0))


@pytest.mark.parametrize("propagator", PROPAGATORS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_defined_goal_runs(backend: str, propagator: str) -> None:
    speed = float(np.sqrt(Earth().gravitational_parameter / RADIUS))
    sat = _run(backend, propagator, (0.0, speed, 0.0)).satellites["sat_000"]
    goal = np.asarray(sat.goal_attitude, dtype=np.float64)
    assert goal.shape == (int(TF / DT) + 1, 4)
    assert np.all(np.isfinite(goal))
    np.testing.assert_allclose(np.linalg.norm(goal, axis=1), 1.0, atol=1e-12)
