"""Free roll must be resolved around the estimated attitude used for feedback."""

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
    OnboardInputs,
    OrbitalSolver,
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
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CrossTrackGoal, NadirGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
RADIUS, SPEED = 7e6, 7500.0
KP, KD = 0.01, 0.02


def _solver(path: str) -> CoupledSolver | Solver:
    if path == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
            tf=0.25,
            progress=False,
        )
    prop = CoupledRK4Propagator(0.25) if path == "rk4" else CoupledDOP853Propagator(0.25)
    return CoupledSolver(prop, tf=0.25, progress=False)


def _first_command(
    backend: str, path: str, goal: NadirGoal | CrossTrackGoal, yaw: float, kp: float = KP
):
    zero = np.zeros(3)
    track = ADCSMode(
        "track",
        goal=goal,
        controller=AttitudeController(feedback=QuaternionPD(kp=kp, kd=KD)),
        sensors={"*": False},
    )
    adcs = ADCSSubsystem(
        reaction_wheels=[
            ReactionWheel((0.0, 0.0, 0.0), axis, 1e-4, 0.02, 0.1)
            for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ],
        sensors=[Gyroscope(zero, IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3), zero)],
        estimator=AttitudeMEKF(IDENTITY, zero, 1e-3 * np.eye(6), 1e-10),
        state_machine=ADCSStateMachine(initial="track", modes=[track]),
    )
    orbit = OrbitalState.from_cartesian(
        position=(RADIUS, 0.0, 0.0), velocity=(0.0, SPEED, 0.0), julian_date=2_461_000.5
    )
    q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    result = simulate(
        Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs),
        Environment(),
        DynamicsConfig(),
        State(AttitudeState(q, zero), orbit, WheelMomentumState(wheel_momentum=zero)),
        _solver(path),
        backend=backend,
        resultsformat=ResultsFormat(estimated_attitude=True, commanded_wheel_torque=True),
        onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
    )
    fields = result.satellites["sat_000"].fields
    np.testing.assert_allclose(fields["estimated_attitude"][0], IDENTITY, rtol=0, atol=1e-14)
    return fields["commanded_wheel_torque"][0]


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("fixed", [False, True], ids=["free", "fixed"])
def test_nadir_wheel_command_uses_estimated_attitude(backend: str, path: str, fixed: bool) -> None:
    # From identity, the shortest rotation taking nadir (-X) to body +Z
    # is +90 degrees about Y. It maps the orbit normal (+Z) to body +X.
    # Fixed roll instead maps the tangent (+Y) to body +X. The body axes
    # (+Y, -Z, -X) give q = (1, 1, 1, -1)/2, with the orbit normal along -Y.
    # Initial rates and wheel momenta vanish, leaving -kp*q_vec + kd*w_goal.
    spin = KD * SPEED / RADIUS
    if fixed:
        expected = [-KP / 2, -KP / 2 - spin, KP / 2]
    else:
        expected = [spin, -KP / np.sqrt(2.0), 0.0]
    goal = NadirGoal(constrain_roll=fixed)
    commands = [_first_command(backend, path, goal, yaw) for yaw in (-np.pi / 3, np.pi / 3)]
    np.testing.assert_allclose(commands, [expected, expected], rtol=0, atol=1e-12)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("path", ["rk4", "dop853", "split"])
def test_unobserved_roll_about_cross_track_does_not_command_wheels(backend: str, path: str) -> None:
    # +X position and +Y velocity put the orbit normal on +Z. A one-degree
    # twist about +Z cannot change the boresight. Leaking it into the target
    # would command 0.0016 * sin(0.5 deg) = 13.96 micro-N m on the Z wheel.
    goal = CrossTrackGoal(constrain_roll=False)
    for yaw in (0.0, np.deg2rad(1.0)):
        command = _first_command(backend, path, goal, yaw, kp=0.0016)
        np.testing.assert_allclose(command, np.zeros(3), rtol=0, atol=1e-12)
