"""What the OBC commands reaches the ADCS and the thrusters on every backend and solver.

The OBC steps first on each tick, then the ADCS takes the OBC's command, so a
state entered on a tick drives the goal, the masks and the controller from that
tick's row. The expected values are written out from that rule and from closed
forms, not taken from another backend:

- An OBC that binds goals to an ADCS without a state machine of its own still
  commands the ADCS: the recorded goal is the bound goal from row 0, and a
  telecommand switches it on its tick. The reaction wheels carry a
  ``QuaternionPD`` controller, which makes the goal the one the ADCS tracks.
- Entering an OBC mode that names the ADCS mode the ADCS is already in drops the
  goal an earlier OBC mode had bound, and the ADCS tracks that mode's own goal.
- A thruster switch from an OBC mode, a telecommand or an ADCS mode reaches the
  thruster on every solver, the split solver included. A thruster at
  ``r = (0, d, 0)`` firing ``F`` along +x gives the body torque
  ``r x F = (0, 0, -d F)``. On a spherical inertia ``J`` the rate then grows as
  ``w_z = -d F t / J`` for as long as the thruster is enabled and stays constant
  after it is switched off.
"""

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
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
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
    L2Allocator,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
    QuaternionPD,
    ReactionWheel,
    Telecommand,
    Thruster,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal

BACKENDS = ("Python", "C", "Rust")
PATHS = ("coupled_rk4", "coupled_dop853", "split")
DT = 0.25
TF = 4.0
SWITCH_S = 2.0
SWITCH_ROW = int(round(SWITCH_S / DT))
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
GOAL_A = np.array([np.cos(0.1), 0.0, np.sin(0.1), 0.0])
GOAL_B = np.array([np.cos(0.2), np.sin(0.2), 0.0, 0.0])
GOAL_DEFAULT = np.array([np.cos(0.3), 0.0, 0.0, np.sin(0.3)])
RADIUS = 6_878_137.0
INERTIA = 0.1
ARM = 0.1  # m
THRUST = 0.01  # N
TORQUE_Z = -ARM * THRUST  # N m, r x F with r = (0, ARM, 0) and F = (THRUST, 0, 0)


def _solver(path: str):
    if path == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt=DT)),
            tf=TF,
            progress=False,
            ignore_thruster_force=True,
        )
    if path == "coupled_dop853":
        propagator = CoupledDOP853Propagator(dt=DT, rtol=1e-11, atol=1e-13)
    else:
        propagator = CoupledRK4Propagator(dt=DT)
    return CoupledSolver(propagator, tf=TF, progress=False)


def _wheels():
    return [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=tuple(axis),
            rotational_inertia=1e-5,
            max_torque=1.0,
            max_momentum=10.0,
        )
        for axis in np.eye(3)
    ]


def _controller():
    return AttitudeController(
        feedback=QuaternionPD(kp=0.01, kd=0.04),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )


def _run(backend: str, path: str, adcs: ADCSSubsystem, obc: OBCSubsystem | None):
    environment = Environment(planetary_body=Earth())
    speed = float(np.sqrt(environment.planetary_body.gravitational_parameter / RADIUS))
    state = State(
        attitude=AttitudeState(orientation=tuple(IDENTITY), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, 0.6 * speed, 0.8 * speed),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(len(adcs.reaction_wheels))),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=10.0, inertia=INERTIA * np.eye(3), panels=[]),
        adcs=adcs,
        obc=obc,
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(path),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1, goal_attitude=True, satellite_rate=True, adcs_mode=True
        ),
    )
    return result.satellites["sat_000"]


def _goal_rows(sat) -> np.ndarray:
    goal = np.asarray(sat.goal_attitude, dtype=np.float64)
    assert goal.shape == (int(TF / DT) + 1, 4)
    return goal


def _switch_telecommand(first, second, **mode_bindings):
    """OBC with modes x and y and a telecommand x -> y at SWITCH_S."""
    return OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="x",
            modes=[Mode("x", bindings=first), Mode("y", bindings=second)],
            transitions=[Transition("x", "y", Telecommand("GO"))],
        ),
        timeline=[(SWITCH_S, "GO")],
    )


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_goal_binding_reaches_an_adcs_without_a_state_machine(
    backend: str, path: str
) -> None:
    adcs = ADCSSubsystem(reaction_wheels=_wheels(), N=1, controller=_controller())
    obc = _switch_telecommand(
        {"adcs": QuaternionGoal(tuple(GOAL_A))}, {"adcs": QuaternionGoal(tuple(GOAL_B))}
    )
    goal = _goal_rows(_run(backend, path, adcs, obc))

    np.testing.assert_allclose(
        goal[:SWITCH_ROW], np.tile(GOAL_A, (SWITCH_ROW, 1)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        goal[SWITCH_ROW:],
        np.tile(GOAL_B, (len(goal) - SWITCH_ROW, 1)),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_entering_an_obc_mode_bound_to_the_same_adcs_mode_drops_the_override_goal(
    backend: str, path: str
) -> None:
    adcs = ADCSSubsystem(
        reaction_wheels=_wheels(),
        N=1,
        state_machine=ADCSStateMachine(
            initial="track",
            modes=[
                ADCSMode(
                    "track",
                    goal=QuaternionGoal(tuple(GOAL_DEFAULT)),
                    controller=_controller(),
                )
            ],
        ),
    )
    obc = _switch_telecommand(
        {"adcs": ("track", QuaternionGoal(tuple(GOAL_A)))}, {"adcs": "track"}
    )
    goal = _goal_rows(_run(backend, path, adcs, obc))

    np.testing.assert_allclose(
        goal[:SWITCH_ROW], np.tile(GOAL_A, (SWITCH_ROW, 1)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        goal[SWITCH_ROW:],
        np.tile(GOAL_DEFAULT, (len(goal) - SWITCH_ROW, 1)),
        rtol=0,
        atol=1e-12,
    )


def _thruster(enabled: bool = True) -> Thruster:
    return Thruster(
        position=(0.0, ARM, 0.0),
        orientation=(1.0, 0.0, 0.0),
        thrust=THRUST,
        isp=220.0,
        enabled=enabled,
        name="main",
    )


def _rate_z(sat) -> np.ndarray:
    rate = np.asarray(sat.satellite_rate, dtype=np.float64)
    assert rate.shape == (int(TF / DT) + 1, 3)
    np.testing.assert_allclose(rate[:, :2], 0.0, atol=1e-12)
    return rate[:, 2]


def _burn_then_coast(rows: int = int(TF / DT) + 1) -> np.ndarray:
    """w_z when the thruster fires until SWITCH_S and is off afterwards."""
    t = np.arange(rows) * DT
    return TORQUE_Z / INERTIA * np.minimum(t, SWITCH_S)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_obc_mode_thruster_switch_at_t0_keeps_the_thruster_off(
    backend: str, path: str
) -> None:
    adcs = ADCSSubsystem(thrusters=[_thruster()], N=1)
    obc = OBCSubsystem(
        N=1,
        state_machine=OBCStateMachine(
            initial="coast",
            modes=[Mode("coast", bindings={"actuators": {"main": False}})],
            transitions=[],
        ),
    )
    np.testing.assert_allclose(_rate_z(_run(backend, path, adcs, obc)), 0.0, atol=1e-12)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_telecommand_thruster_switch_stops_the_torque(backend: str, path: str) -> None:
    adcs = ADCSSubsystem(thrusters=[_thruster()], N=1)
    obc = _switch_telecommand({}, {"actuators": {"main": False}})
    np.testing.assert_allclose(
        _rate_z(_run(backend, path, adcs, obc)), _burn_then_coast(), rtol=0, atol=1e-9
    )


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_adcs_mode_thruster_switch_stops_the_torque(backend: str, path: str) -> None:
    adcs = ADCSSubsystem(
        thrusters=[_thruster()],
        N=1,
        state_machine=ADCSStateMachine(
            initial="burn",
            modes=[ADCSMode("burn"), ADCSMode("coast", actuators={"main": False})],
            timeline=[(SWITCH_S, "coast")],
        ),
    )
    np.testing.assert_allclose(
        _rate_z(_run(backend, path, adcs, None)), _burn_then_coast(), rtol=0, atol=1e-9
    )
