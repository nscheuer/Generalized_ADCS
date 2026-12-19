"""Recorded rows between ADCS ticks hold the latest modes, commands and logs."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS import OnboardInputs


DT = 0.25
ADCS_N = 4
GOAL = np.array([np.cos(0.3), 0.0, np.sin(0.3), 0.0])
HELD_FIELDS = (
    "feedforward_torque",
    "feedforward_attitude",
    "feedforward_rate",
    "reference_torque",
    "commanded_wheel_torque",
)


def _scenario(backend: SimpleNamespace):
    """ADCS every 4 steps: idle until t = 1 s, then a fixed QuaternionGoal.

    The OBC runs every step and switches mode at t = 1.5 s, between ADCS ticks.
    """
    hw = backend.hardware
    goals = import_module(f"GenADCS.backends.{backend.name}.hardware.ADCS_subsystem.goals")
    env = backend.environment.Environment()
    mu = env.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = backend.state.State(
        backend.state.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.02, -0.01, 0.03]),
        backend.state.OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, float(np.sqrt(mu / radius)), 0.0], 2461000.5
        ),
        backend.state.InternalState(wheel_momentum=np.zeros(3)),
    )
    idle = hw.ADCSMode(name="idle", goal=goals.NoGoal(), controller=hw.NoController())
    point = hw.ADCSMode(
        name="point",
        goal=goals.QuaternionGoal(GOAL),
        controller=hw.AttitudeController(
            feedback=hw.MRPFeedbackLinearized(kp=0.5 * np.eye(3), kd=0.2 * np.eye(3))
        ),
    )
    adcs = hw.ADCSSubsystem(
        N=ADCS_N,
        reaction_wheels=[
            hw.ReactionWheel(np.zeros(3), axis, 1e-4, 0.05, 0.5) for axis in np.eye(3)
        ],
        state_machine=hw.ADCSStateMachine(
            initial="idle", modes=[idle, point], timeline=[(1.0, "point")]
        ),
    )
    obc = hw.OBCSubsystem(
        N=1,
        state_machine=hw.OBCStateMachine(
            initial="safe",
            modes=[hw.Mode(name="safe"), hw.Mode(name="nominal")],
            transitions=[
                hw.Transition(source="safe", target="nominal", trigger=hw.After(1.5))
            ],
        ),
    )
    sat = hw.Satellite(
        hw.SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05])), adcs=adcs, obc=obc
    )
    return state, sat, env, backend.config.DynamicsConfig()


@pytest.mark.parametrize("solver_kind", ["rk4", "dop853", "split"])
def test_logs_hold_between_adcs_ticks(
    solver_backend: SimpleNamespace, solver_kind: str
) -> None:
    state, sat, env, dyn = _scenario(solver_backend)
    prop = solver_backend.propagation
    tf = 4.0
    if solver_kind == "split":
        solver = solver_backend.solver.Solver(
            dynamics=dyn,
            orbital=solver_backend.solver.OrbitalSolver(
                prop.KeplerianOrbitalPropagator(DT)
            ),
            attitude=solver_backend.solver.AttitudeSolver(
                prop.RK4AttitudePropagator(DT)
            ),
            tf=tf,
        )
    else:
        propagator = (
            prop.CoupledRK4Propagator(DT)
            if solver_kind == "rk4"
            else prop.CoupledDOP853Propagator(DT)
        )
        solver = solver_backend.solver.Solver(
            dynamics=dyn, coupled=solver_backend.solver.CoupledSolver(propagator, tf=tf)
        )
    fmt = solver_backend.ResultsFormat(
        N=1,
        obc_mode=True,
        adcs_mode=True,
        adcs_goal=True,
        goal_attitude=True,
        **{name: True for name in HELD_FIELDS},
    )
    samples = solver_backend.simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        resultsformat=fmt,
        seed=0,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]
    t = np.asarray(samples.times_s)
    np.testing.assert_allclose(t, np.arange(17) * DT, rtol=0, atol=1e-12)

    # Modes on every row are the active modes, ticks or not.
    np.testing.assert_array_equal(
        np.asarray(samples.fields["obc_mode"]).ravel(), np.where(t < 1.5, 0, 1)
    )
    expected_adcs = np.where(t < 1.0, 0, 1)
    np.testing.assert_array_equal(
        np.asarray(samples.fields["adcs_mode"]).ravel(), expected_adcs
    )
    np.testing.assert_array_equal(
        np.asarray(samples.fields["adcs_goal"]).ravel(), expected_adcs
    )

    pointing = t >= 1.0
    goal = np.asarray(samples.fields["goal_attitude"])[pointing]
    np.testing.assert_allclose(goal, np.tile(GOAL, (goal.shape[0], 1)), atol=1e-15)

    # Feedforward, reference and commands hold the last ADCS tick's values.
    last_tick = (np.arange(t.size) // ADCS_N) * ADCS_N
    for name in HELD_FIELDS:
        log = np.asarray(samples.fields[name]).reshape(t.size, -1)
        np.testing.assert_array_equal(log, log[last_tick], err_msg=name)
        assert np.isfinite(log[pointing]).all(), name
    # A fixed goal has zero rate, so the Passthrough feedforward is zero.
    for name in ("feedforward_torque", "feedforward_rate"):
        np.testing.assert_array_equal(np.asarray(samples.fields[name])[pointing], 0.0)
    wheel = np.asarray(samples.fields["commanded_wheel_torque"])
    assert not np.array_equal(wheel[4], wheel[8])
