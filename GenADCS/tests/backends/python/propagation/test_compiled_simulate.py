"""Exercise each public simulation branch with Numba enabled in one process.

Keep the cases additive. All use the same compiled loops, so multiplying the
solver, estimator and pointing combinations adds little compilation coverage.
"""

import inspect

import numpy as np
import pytest
from numba import config

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem import estimator as est
from GenADCS.backends.python.hardware.ADCS_subsystem import goals
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import runtime
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import FineEarthSensor
from GenADCS.backends.python.propagation import ReferenceAttitudePropagator
from GenADCS.backends.python.propagation.coupled_propagators import (
    coupled_dop853_propagator,
    coupled_rk4_propagator,
)
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    _Runtime,
)
from GenADCS.backends.python.propagation.uncoupled import (
    _kepler_rk4_att_chunk,  # pyright: ignore[reportPrivateUsage] -- chunk kernel under test.
    _sgp4_ref_att_chunk,  # pyright: ignore[reportPrivateUsage] -- chunk kernel under test.
)
from GenADCS.tests.conformance.propagation.sgp4_reference import TEME_CASES

pytestmark = pytest.mark.skipif(
    bool(getattr(config, "DISABLE_JIT", False)),
    reason="compiled simulation smoke tests",
)
Q = np.array([1.0, 0.0, 0.0, 0.0])
W = np.array([0.0, 0.0, 0.01])
R = np.array([7e6, 0.0, 0.0])
V = np.array([0.0, 7500.0, 0.0])
DT = 0.25


@pytest.fixture(scope="module")
def environment():
    return g.Environment(ephemeris=g.DE421(), magnetic_field=g.IGRF14())


def _run(
    environment: g.Environment,
    adcs: g.ADCSSubsystem,
    solver: g.Solver | g.CoupledSolver | None = None,
    orbit: g.OrbitalState | None = None,
    *,
    onboard_inputs: g.OnboardInputs | None = None,
    **record: bool,
):
    if solver is None:
        solver = g.CoupledSolver(g.CoupledRK4Propagator(DT), tf=2 * DT, progress=False)
    if orbit is None:
        orbit = g.OrbitalState.from_cartesian(R, V, 2461000.5)
    state = g.State(
        g.AttitudeState(Q, W),
        orbit,
        g.WheelMomentumState(wheel_momentum=np.zeros(len(adcs.reaction_wheels))),
    )
    result = g.simulate(
        g.Satellite(g.SatelliteGeometry(10.0, np.diag([0.13, 0.10, 0.05])), adcs),
        environment,
        g.DynamicsConfig(),
        state,
        solver,
        backend="Python",
        resultsformat=g.ResultsFormat(satellite_position=True, **record),
        seed=123,
        onboard_inputs=onboard_inputs,
    ).satellites["sat_000"]
    np.testing.assert_array_equal(result.times_s, [0.0, DT, 2 * DT])
    position = result.fields["satellite_position"]
    assert np.linalg.norm(position[2] - position[0]) > 1000
    np.testing.assert_allclose(
        np.linalg.norm(result.satellite_attitude, axis=1), 1, rtol=0, atol=1e-10
    )
    return result


@pytest.mark.parametrize("kind", ["rk4", "dop853", "split", "sgp4_reference"])
def test_compiled_solver(environment: g.Environment, kind: str) -> None:
    orbit = None
    if kind == "rk4":
        solver = g.CoupledSolver(g.CoupledRK4Propagator(DT), tf=2 * DT, progress=False)
        # An empty ADCS takes the dynamics-only chunk; the full chunk is
        # exercised by the estimator/controller cases below.
        loop = coupled_rk4_propagator._integrate_chunk_dynamics  # pyright: ignore[reportPrivateUsage] -- chunk kernel under test.
    elif kind == "dop853":
        solver = g.CoupledSolver(g.CoupledDOP853Propagator(DT), tf=2 * DT, progress=False)
        loop = coupled_dop853_propagator._integrate_adaptive_dynamics  # pyright: ignore[reportPrivateUsage] -- chunk kernel under test.
    else:
        if kind == "split":
            orbital = g.KeplerianOrbitalPropagator(DT)
            attitude = g.RK4AttitudePropagator(DT)
            loop = _kepler_rk4_att_chunk
        else:
            tle = TEME_CASES[7][:2]
            orbit = g.OrbitalState.from_tle(*tle)
            orbital = g.SGP4OrbitalPropagator(DT, tle)
            attitude = ReferenceAttitudePropagator(DT, "nadir")
            loop = _sgp4_ref_att_chunk
        solver = g.Solver(
            orbital=g.OrbitalSolver(orbital),
            attitude=g.AttitudeSolver(attitude),
            tf=2 * DT,
            progress=False,
        )
    out = _run(environment, g.ADCSSubsystem(), solver, orbit)
    if kind != "sgp4_reference":
        # Torque-free spin about a principal axis.
        np.testing.assert_allclose(out.satellite_rate, np.tile(W, (3, 1)), atol=1e-12)
    assert loop.nopython_signatures
    if kind in ("rk4", "dop853"):
        # Numba passes every field of a named tuple by value, so the stages
        # must not be compiled for the full runtime.
        step = (
            coupled_rk4_propagator._rk4_step
            if kind == "rk4"
            else coupled_dop853_propagator._dop853_attempt
        )
        # A loop loaded from Numba's cache leaves step.signatures empty, so also
        # check the types the loop itself received.
        names = list(inspect.signature(loop.py_func).parameters)
        for signature in loop.signatures:
            types = dict(zip(names, signature, strict=True))
            assert types["p"].instance_class is _Runtime
            assert types["stages"].instance_class is not _Runtime
        for signature in step.signatures:
            assert all(getattr(arg, "instance_class", None) is not _Runtime for arg in signature)


@pytest.mark.parametrize(
    "model",
    [
        est.AttitudeEKF,
        est.AttitudeMEKF,
        est.AttitudeSequentialUKF,
        est.AttitudeBatchedUKF,
        est.AttitudeSequentialSRUKF,
        est.AugmentedAttitudeMEKF,
        est.AugmentedAttitudeUKF,
        est.AugmentedAttitudeSRUKF,
        est.AttitudeQUEST,
        est.AttitudeTRIAD,
        est.AttitudeREQUEST,
    ],
)
def test_compiled_attitude_estimator(environment, model):
    augmented = model in (
        est.AugmentedAttitudeMEKF,
        est.AugmentedAttitudeUKF,
        est.AugmentedAttitudeSRUKF,
    )
    sensors = [
        g.Gyroscope(
            np.zeros(3),
            Q,
            Q,
            1.0,
            np.eye(3) * 1e-10,
            np.zeros(3),
            estimate_bias=augmented,
        )
    ]
    determination = model in (est.AttitudeQUEST, est.AttitudeTRIAD, est.AttitudeREQUEST)
    if determination:
        # Sensor +Z looks toward Earth (-X). Nadir and the magnetic field
        # give two independent directions for the attitude solution.
        sensors.extend(
            [
                g.Magnetometer(np.zeros(3), Q, Q, 1e-3, np.eye(3) * 1e-16, np.zeros(3)),
                FineEarthSensor(
                    np.zeros(3),
                    np.array([1.0, 0.0, 1.0, 0.0]) / np.sqrt(2.0),
                    Q,
                    np.eye(2) * 1e-10,
                    np.zeros(2),
                    np.ones(2),
                ),
            ]
        )
        estimator = model()
    else:
        n = 9 if augmented else (7 if model is est.AttitudeEKF else 6)
        # Constrain the initial bias separately. A gyro alone cannot
        # distinguish an unknown constant bias from the true rate.
        prior = np.eye(n) * 1e-5
        if augmented:
            prior[-3:, -3:] = np.eye(3) * 1e-12
        estimator = model(Q, np.zeros(3), prior, 1e-12)
    out = _run(
        environment,
        g.ADCSSubsystem(sensors=sensors, estimator=estimator),
        estimated_attitude=True,
        estimated_rate=True,
        estimated_covariance=True,
        onboard_inputs=g.OnboardInputs(orbit="ideal") if determination else None,
    )
    assert np.isfinite(out.estimated_covariance).all()
    np.testing.assert_allclose(out.estimated_rate[-1], W, atol=1e-4)
    # A valid attitude solution has finite covariance and unit norm.
    np.testing.assert_allclose(
        np.linalg.norm(out.estimated_attitude, axis=1), 1.0, rtol=0, atol=1e-10
    )
    assert abs(out.estimated_attitude[-1, 0]) > 0.99


@pytest.mark.parametrize("model", [est.OrbitEKF, est.OrbitGNSS])
def test_compiled_orbit_estimator(environment: g.Environment, model: object) -> None:
    receiver = g.GNSS(np.diag([1.0] * 3 + [1e-4] * 3), np.zeros(6))
    orbit = (
        model(R, V, np.eye(6), np.zeros((6, 6)), gravity_degree=0)
        if model is est.OrbitEKF
        else model()
    )
    out = _run(
        environment,
        g.ADCSSubsystem(sensors=[receiver], orbit_estimator=orbit),
        estimated_position=True,
    )
    np.testing.assert_allclose(
        out.fields["estimated_position"], out.fields["satellite_position"], atol=10.0, rtol=0
    )


@pytest.mark.parametrize(
    "goal",
    [
        goals.NoGoal(),
        goals.QuaternionGoal(Q),
        goals.AngularRateGoal(W),
        goals.VectorGoal([1.0, 0.0, 0.0]),
        goals.TwoVectorGoal(np.eye(3)[:2], np.eye(3)[:2]),
        goals.NadirGoal(),
        goals.ZenithGoal(),
        goals.AlongTrackGoal(),
        goals.CrossTrackGoal(),
        goals.VelocityGoal(),
        goals.SunGoal(),
        goals.CoordinateGoal(0.0, 0.0),
        goals.CoordinateFMCGoal(0.0, 0.0),
        goals.BFieldGoal(),
        goals.AntiBFieldGoal(),
        goals.PerpBFieldGoal(),
    ],
    ids=lambda goal: type(goal).__name__,
)
def test_compiled_goal(environment: g.Environment, goal: goals.Goal) -> None:
    ctrl = g.AttitudeController(feedback=g.QuaternionPD(kp=0.01, kd=0.02))
    mode = ADCSMode("point", goal=goal, controller=ctrl)
    adcs = g.ADCSSubsystem(
        reaction_wheels=[
            g.ReactionWheel((0.0, 0.0, 0.0), tuple(axis), 1e-4, 0.01, 0.1) for axis in np.eye(3)
        ],
        state_machine=ADCSStateMachine(initial="point", modes=[mode]),
    )
    out = _run(
        environment,
        adcs,
        goal_attitude=True,
        goal_rate=True,
        onboard_inputs=g.OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    )
    if isinstance(goal, goals.AngularRateGoal):
        np.testing.assert_allclose(out.goal_rate, np.tile(W, (3, 1)))
    elif isinstance(goal, goals.NoGoal):
        assert np.isnan(out.goal_attitude).all()
    else:
        np.testing.assert_allclose(
            np.linalg.norm(out.goal_attitude, axis=1), 1.0, rtol=0, atol=1e-10
        )


def test_compiled_split_solver_with_state_machine(environment: g.Environment) -> None:
    """Step 0 of the split solver still calls the compiled ``estimator_tick``."""
    gyro = g.Gyroscope(np.zeros(3), Q, Q, 10.0, np.eye(3) * 1e-16, np.zeros(3))
    adcs = g.ADCSSubsystem(
        sensors=[gyro],
        estimator=est.AttitudeMEKF(Q, W, np.eye(6) * 1e-6, 1e-10),
        state_machine=ADCSStateMachine(initial="a", modes=[ADCSMode("a"), ADCSMode("b")]),
    )
    solver = g.Solver(
        orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(DT)),
        attitude=g.AttitudeSolver(g.RK4AttitudePropagator(DT)),
        tf=2 * DT,
        progress=False,
    )
    out = _run(environment, adcs, solver, estimated_rate=True)
    np.testing.assert_allclose(out.fields["estimated_rate"], np.tile(W, (3, 1)), atol=1e-6)


def test_programming_error_in_an_estimator_is_not_a_failed_estimate(
    environment: g.Environment, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise TypeError("broken estimator step")

    monkeypatch.setattr(runtime, "mekf_step_py", broken)
    gyro = g.Gyroscope(np.zeros(3), Q, Q, 10.0, np.eye(3) * 1e-16, np.zeros(3))
    adcs = g.ADCSSubsystem(
        sensors=[gyro], estimator=est.AttitudeMEKF(Q, W, np.eye(6) * 1e-6, 1e-10)
    )
    with pytest.raises(TypeError, match="broken estimator step"):
        _run(environment, adcs, estimated_rate=True)


def test_compiled_live_and_ordinary_obc_share_the_solver(environment: g.Environment) -> None:
    """Exercise both paths in one interpreter, including the compiled handoff."""
    from GenADCS.backends.python.hardware import (
        Mode,
        OBCStateMachine,
        OBCSubsystem,
        Telecommand,
        Transition,
    )

    obc = OBCSubsystem(
        OBCStateMachine(
            "idle",
            [Mode("idle"), Mode("track")],
            [Transition("idle", "track", Telecommand("GO"))],
        )
    )
    satellite = g.Satellite(g.SatelliteGeometry(10.0, np.eye(3)), obc=obc)
    orbit = g.OrbitalState.from_cartesian(R, V, 2461000.5)
    args = (
        satellite,
        environment,
        g.DynamicsConfig(),
        g.State(g.AttitudeState(Q, W), orbit),
        g.CoupledSolver(g.CoupledRK4Propagator(DT), tf=2 * DT, progress=False),
    )
    fields = g.ResultsFormat(obc_mode=True)
    with g.SimulationSession(*args, resultsformat=fields) as session:
        session.advance_to(DT)
        session.send_command("GO")
        live = session.finish()
    regular = g.simulate(*args, resultsformat=fields)
    np.testing.assert_array_equal(live.satellites["sat_000"].obc_mode[:, 0], [0, 1, 1])
    np.testing.assert_array_equal(regular.satellites["sat_000"].obc_mode, 0)

    # A threaded fleet must keep the recipient on the session's thread.
    # With JIT disabled the serial loop would hide a misplaced handoff.
    state, solver = args[3:]
    with g.SimulationSession.for_constellation(
        satellite,
        environment,
        args[2],
        [state, state],
        solver,
        recipient="sat_001",
        resultsformat=fields,
    ) as session:
        session.advance_to(DT)
        session.send_command("GO")
        fleet = session.finish()
    np.testing.assert_array_equal(fleet.satellites["sat_000"].obc_mode, 0)
    np.testing.assert_array_equal(fleet.satellites["sat_001"].obc_mode[:, 0], [0, 1, 1])
