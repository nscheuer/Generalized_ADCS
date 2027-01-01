import inspect
import weakref
from importlib import import_module

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS.backends.python import simulate
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.dynamics import ZonalForceModel
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    ControllerInput,
    CustomController,
    PointingKind,
    PointingReference,
    CustomEstimator,
    NoController,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import ReactionWheel
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
    AttitudeController,
    MRPFeedbackLinearized,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal, QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.python.helpers.input_output.resultsformat import ResultsFormat
from GenADCS.backends.python.propagation import (
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    KeplerianOrbitalPropagator,
    RK4AttitudePropagator,
    ReferenceAttitudePropagator,
    uncoupled as uncoupled_mod,
)
from GenADCS.backends.python.solver import (
    AttitudeSolver,
    CoupledSolver,
    OrbitalSolver,
    Solver,
)
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State, WheelMomentumState

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")


def _make_setup(*, with_adcs: bool = True, with_j2: bool = False):
    env = Environment()
    mu = env.planetary_body.gravitational_parameter
    r = 7_000_000.0
    v = float(np.sqrt(mu / r))
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    if with_adcs:
        gyro = Gyroscope(
            np.zeros(3),
            identity,
            identity,
            10.0,
            np.eye(3) * 1e-8,
            np.zeros(3),
        )
        estimator = AttitudeMEKF(identity, np.array([0.05, 0.05, 0.05]), np.eye(6) * 0.1, 1e-8)
        rw = ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=(0.0, 0.0, 1.0),
            rotational_inertia=1e-4,
            max_torque=0.05,
            max_momentum=0.5,
        )
        ctrl = AttitudeController(feedback=MRPFeedbackLinearized(0.01, 0.05))
        adcs = ADCSSubsystem(
            sensors=[gyro],
            estimator=estimator,
            controller=ctrl,
            reaction_wheels=[rw],
            N=2,
        )
    else:
        adcs = ADCSSubsystem()
    state = State(
        AttitudeState(identity, np.array([0.02, -0.01, 0.03])),
        OrbitalState.from_cartesian([r, 0.0, 0.0], [0.0, v, 0.0], 2461000.5),
        internal=WheelMomentumState(
            wheel_momentum=np.array([0.0]) if with_adcs else np.empty(0)
        ),
    )
    geom = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    sat = Satellite(geom, adcs=adcs)
    dyn = (
        DynamicsConfig(forces=[ZonalForceModel(geom, env, degrees=(2,))], torques=[])
        if with_j2
        else DynamicsConfig()
    )
    rf = ResultsFormat(
        N=2,
        satellite_position=True,
        satellite_velocity=True,
        gyroscope_reading=with_adcs,
        estimated_attitude=with_adcs,
        estimated_rate=with_adcs,
        commanded_wheel_torque=with_adcs,
    )
    return env, state, sat, dyn, rf


def _assert_results_equal(a, b, fields_to_check):
    sa = a.satellites["sat_000"]
    sb = b.satellites["sat_000"]
    np.testing.assert_allclose(sa.times_s, sb.times_s, rtol=0, atol=0)
    for name in fields_to_check:
        np.testing.assert_allclose(
            sa.fields[name], sb.fields[name], rtol=0, atol=0, equal_nan=True
        )


def test_uncoupled_is_single_threaded_chunked() -> None:
    src = inspect.getsource(uncoupled_mod)
    assert "Thread" not in src
    assert "Event(" not in src


def test_split_prepares_one_stage_view_for_all_chunks(monkeypatch) -> None:
    env, state, sat, dyn, rf = _make_setup()
    select = uncoupled_mod._stage_runtime
    stages = []

    def select_once(runtime):
        stage = select(runtime)
        assert not hasattr(stage, "magnetic_g")
        assert not hasattr(stage, "disturbance_factors")
        assert not hasattr(stage, "disturbance_profiles")
        assert stage.wheel_commands is runtime.wheel_commands
        assert stage.disturbance_torque_b is runtime.disturbance_torque_b
        stages.append(stage)
        return stage

    monkeypatch.setattr(uncoupled_mod, "_stage_runtime", select_once)
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
        tf=1.0,
        progress=True,
        progress_chunk_steps=1,
    )
    simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        resultsformat=rf,
        seed=42,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    assert len(stages) == 1


def test_split_attitude_step_rejects_missing_stage_tables(monkeypatch) -> None:
    env, state, sat, dyn, _ = _make_setup(with_adcs=False)
    select = uncoupled_mod._stage_runtime

    def missing_field(runtime):
        # A magnetorquer needs the field even while its command is zero.
        return select(runtime)._replace(mtq_axes=np.eye(3), dipole_commands=np.zeros(3))

    monkeypatch.setattr(uncoupled_mod, "_stage_runtime", missing_field)
    with pytest.raises(ValueError, match="missing required environment tables"):
        uncoupled_mod.simulate_uncoupled(
            state, sat, env, dyn, dt=0.25, tf=0.25, record_every=1,
            sensor_every=0, seed=0, estimator_flags=0,
        )


@pytest.mark.parametrize("chunk_steps", [1, 3, 7, 500])
def test_uncoupled_progress_matches_non_progress_exact(chunk_steps: int) -> None:
    env, state, sat, dyn, rf = _make_setup(with_adcs=True)
    dt = 0.25
    tf = 2.6  # includes remainder step (10 full + 0.1s)

    base = simulate(
        sat,
        env,
        dyn,
        state,
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
            tf=tf,
            progress=False,
        ),
        resultsformat=rf,
        seed=42,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    chunked = simulate(
        sat,
        env,
        dyn,
        state,
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
            tf=tf,
            progress=True,
            progress_chunk_steps=chunk_steps,
        ),
        resultsformat=rf,
        seed=42,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    _assert_results_equal(
        base,
        chunked,
        (
            "satellite_attitude",
            "satellite_rate",
            "satellite_position",
            "satellite_velocity",
            "gyroscope_reading",
            "estimated_attitude",
            "estimated_rate",
            "commanded_wheel_torque",
        ),
    )


def test_uncoupled_reference_attitude_and_zero_tf_progress(
    capfd: pytest.CaptureFixture[str],
) -> None:
    env, state, sat, dyn, _ = _make_setup(with_adcs=False)
    dt = 0.25
    rf = ResultsFormat(N=1, satellite_position=True)

    res_zero = simulate(
        sat,
        env,
        dyn,
        state,
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(ReferenceAttitudePropagator(dt, mode="nadir")),
            tf=0.0,
            progress=True,
            progress_chunk_steps=3,
        ),
        resultsformat=rf,
    )
    np.testing.assert_allclose(res_zero.satellites["sat_000"].times_s, [0.0])

    base_ref = simulate(
        sat,
        env,
        dyn,
        state,
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(ReferenceAttitudePropagator(dt, mode="nadir")),
            tf=1.5,
            progress=False,
        ),
        resultsformat=rf,
    )
    prog_ref = simulate(
        sat,
        env,
        dyn,
        state,
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(ReferenceAttitudePropagator(dt, mode="nadir")),
            tf=1.5,
            progress=True,
            progress_chunk_steps=2,
        ),
        resultsformat=rf,
    )
    _assert_results_equal(base_ref, prog_ref, ("satellite_attitude", "satellite_position"))
    err = capfd.readouterr().err
    assert "Running Python (Numba)" in err
    assert "6/6" in err


def test_rk4_control_log_without_sensor_ticks_preserves_dynamics() -> None:
    """Requesting a control row still needs the full loop with an empty ADCS."""
    env, state, sat, dyn, rf = _make_setup(with_adcs=False, with_j2=True)
    solver = CoupledSolver(CoupledRK4Propagator(0.25), tf=2.6, progress=False)
    plain = simulate(sat, env, dyn, state, solver, resultsformat=rf, seed=42)
    logged = simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        resultsformat=ResultsFormat(
            N=2, satellite_position=True, satellite_velocity=True, goal_attitude=True
        ),
        seed=42,
    )
    _assert_results_equal(
        plain,
        logged,
        ("satellite_attitude", "satellite_rate", "satellite_position", "satellite_velocity"),
    )
    goal = logged.satellites["sat_000"].goal_attitude
    assert goal is not None and goal.shape == (6, 4)
    assert np.isnan(goal).all()


@pytest.mark.parametrize("chunk_steps", [1, 3, 500])
def test_coupled_rk4_progress_matches_non_progress_exact(chunk_steps: int) -> None:
    env, state, sat, dyn, rf = _make_setup(with_adcs=True, with_j2=True)
    dt = 0.25
    tf = 2.6

    base = simulate(
        sat,
        env,
        dyn,
        state,
        CoupledSolver(CoupledRK4Propagator(dt), tf=tf, progress=False),
        resultsformat=rf,
        seed=42,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    chunked = simulate(
        sat,
        env,
        dyn,
        state,
        CoupledSolver(
            CoupledRK4Propagator(dt),
            tf=tf,
            progress=True,
            progress_chunk_steps=chunk_steps,
        ),
        resultsformat=rf,
        seed=42,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    _assert_results_equal(
        base,
        chunked,
        (
            "satellite_attitude",
            "satellite_rate",
            "satellite_position",
            "satellite_velocity",
            "gyroscope_reading",
            "estimated_attitude",
            "estimated_rate",
            "commanded_wheel_torque",
        ),
    )


@pytest.mark.parametrize("role", ["controller", "mode", "pointing", "estimator"])
@pytest.mark.parametrize("progress", [False, True])
def test_constellation_preserves_python_callback_order(role: str, progress: bool) -> None:
    fleet = import_module("GenADCS.backends.python.simulate_constellation")
    env, state, sat, dyn, _ = _make_setup()
    ticks: list[float] = []

    def control(inputs, memory, torque, dipole):
        ticks.append(inputs.time_s)
        torque[0] = 0.001 * len(ticks)

    def estimate(inputs, memory, attitude, rate, covariance):
        ticks.append(inputs.time_s)
        rate[2] = 0.001 * len(ticks)

    if role == "estimator":
        sat.adcs.estimator = CustomEstimator.from_python(
            estimate, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.eye(6)
        )
    elif role == "pointing":

        def observe(
            inputs: ControllerInput,
            memory: np.ndarray,
            torque: np.ndarray,
            dipole: np.ndarray,
            reference: PointingReference,
        ) -> None:
            ticks.append(inputs.time_s)
            torque[0] = 0.001 * len(ticks)

        sat.adcs.controller = CustomController.from_python(observe, with_pointing=True)
    elif role == "mode":
        mode = ADCSMode("track", controller=CustomController.from_python(control))
        sat.adcs.state_machine = ADCSStateMachine(initial="track", modes=[mode])
    else:
        sat.adcs.controller = CustomController.from_python(control)

    result = fleet.simulate_constellation(
        sat, env, dyn, [state, state],
        CoupledSolver(
            CoupledRK4Propagator(0.25), tf=1.5, progress=progress, progress_chunk_steps=3
        ),
        resultsformat=ResultsFormat(N=2, commanded_wheel_torque=True, estimated_rate=True),
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    assert ticks == [0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.5, 1.5]
    for i, member in enumerate(result.satellites.values()):
        values = (
            member.estimated_rate[:, 2]
            if role == "estimator"
            else member.commanded_wheel_torque[:, 0]
        )
        np.testing.assert_allclose(values, 0.001 * np.arange(i + 1, 9, 2), rtol=0, atol=1e-15)


@pytest.mark.parametrize("role", ["controller", "estimator"])
def test_compiled_custom_laws_share_random_draws_in_tick_order(role: str) -> None:
    fleet = import_module("GenADCS.backends.python.simulate_constellation")
    env, state, first, dyn, _ = _make_setup()
    second = _make_setup()[2]
    second.adcs.N = 3

    def control(inputs, memory, torque, dipole):
        if inputs.time_s == 0.0:
            np.random.seed(17)
        torque[0] = 0.01 * np.random.random()

    def estimate(inputs, memory, attitude, rate, covariance):
        if inputs.time_s == 0.0:
            np.random.seed(17)
        rate[2] = 0.01 * np.random.random()

    if role == "controller":
        first.adcs.controller = CustomController(control)
        second.adcs.state_machine = ADCSStateMachine(
            initial="track",
            modes=[ADCSMode("track", controller=CustomController(control)), ADCSMode("idle")],
        )
    else:
        for sat in (first, second):
            sat.adcs.estimator = CustomEstimator(
                estimate, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.eye(6)
            )

    # Each law restarts the stream at t=0. Then ticks 2, 3, 4, 6, 6 consume
    # the next five draws, with the first member winning the tie at tick 6.
    draws = 0.01 * np.random.RandomState(17).random_sample(6)
    saved = np.random.get_state()
    try:
        for progress, chunk in ((False, 6), (True, 1), (True, 4)):
            result = fleet.simulate_constellation(
                [first, second], env, dyn, [state, state],
                CoupledSolver(
                    CoupledRK4Propagator(0.25), tf=1.625,
                    progress=progress, progress_chunk_steps=chunk,
                ),
                resultsformat=ResultsFormat(N=1, commanded_wheel_torque=True, estimated_rate=True),
                onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
            )
            for member, ticks, indices in zip(
                result.satellites.values(), ([0, 2, 4, 6], [0, 3, 6]),
                ([0, 1, 3, 4], [0, 2, 5]), strict=True,
            ):
                values = (
                    member.estimated_rate[ticks, 2]
                    if role == "estimator"
                    else member.commanded_wheel_torque[ticks, 0]
                )
                np.testing.assert_allclose(values, draws[indices], rtol=0, atol=1e-15)
    finally:
        np.random.set_state(saved)


def test_quiet_constellation_returns_to_python_between_chunks(monkeypatch) -> None:
    fleet = import_module("GenADCS.backends.python.simulate_constellation")
    env, state, sat, dyn, rf = _make_setup(with_adcs=False)
    integrate = fleet._integrate_constellation_chunk
    chunks = []

    def capture(*args):
        chunks.append(args[1:3])  # start, count
        integrate(*args)

    monkeypatch.setattr(fleet, "SIGNAL_CHUNK_STEPS", 3)
    monkeypatch.setattr(fleet, "_integrate_constellation_chunk", capture)
    result = fleet.simulate_constellation(
        sat, env, dyn, [state, state],
        CoupledSolver(CoupledRK4Propagator(0.25), tf=2.0, progress=False),
        resultsformat=rf,
    )
    assert chunks == [(0, 3), (3, 3), (6, 2)]
    for member in result.satellites.values():
        np.testing.assert_array_equal(member.times_s, np.arange(5) * 0.5)


def test_coupled_rk4_progress_bar_output(capfd: pytest.CaptureFixture[str]) -> None:
    env, state, sat, dyn, _ = _make_setup(with_adcs=False, with_j2=True)
    simulate(
        sat,
        env,
        dyn,
        state,
        CoupledSolver(
            CoupledRK4Propagator(0.25),
            tf=2.0,
            progress=True,
            progress_chunk_steps=3,
        ),
        resultsformat=ResultsFormat(N=1),
    )
    err = capfd.readouterr().err
    assert "Compiling Numba kernels" in err
    assert "Running Python (Numba)" in err
    assert "8/8" in err


@pytest.mark.parametrize("chunk_steps", [1, 3, 500])
def test_coupled_dop853_progress_matches_non_progress_exact(chunk_steps: int) -> None:
    env, state, sat, dyn, rf = _make_setup(with_adcs=True, with_j2=True)
    dt = 0.25
    tf = 2.0

    base = simulate(
        sat,
        env,
        dyn,
        state,
        CoupledSolver(CoupledDOP853Propagator(dt), tf=tf, progress=False),
        resultsformat=rf,
        seed=42,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    chunked = simulate(
        sat,
        env,
        dyn,
        state,
        CoupledSolver(
            CoupledDOP853Propagator(dt),
            tf=tf,
            progress=True,
            progress_chunk_steps=chunk_steps,
        ),
        resultsformat=rf,
        seed=42,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    _assert_results_equal(
        base,
        chunked,
        (
            "satellite_attitude",
            "satellite_rate",
            "satellite_position",
            "satellite_velocity",
            "gyroscope_reading",
            "estimated_attitude",
            "estimated_rate",
            "commanded_wheel_torque",
        ),
    )


def test_dop853_progress_preserves_held_noise_and_command_times(monkeypatch) -> None:
    """The magnetic torque depends on epoch even between the noise and ADCS ticks."""
    from GenADCS.backends.python.dynamics import ConstantTorqueModel, StaticResidualDipoleModel
    from GenADCS.backends.python.environment import IGRF14
    from GenADCS.backends.python.noise import GaussianWhiteNoise
    from GenADCS.backends.python.propagation.coupled_propagators import (
        coupled_dop853_propagator as dop,
    )

    _, state, sat, _, _ = _make_setup(with_adcs=True)
    env = Environment(magnetic_field=IGRF14())
    dyn = DynamicsConfig(torques=[
        ConstantTorqueModel([1e-6, 0.0, -1e-6], noise=GaussianWhiteNoise(1e-6)),
        StaticResidualDipoleModel(np.array([0.01, -0.02, 0.03])),
    ])
    dt = 0.1
    fields = ResultsFormat(
        N=1, satellite_position=True, satellite_velocity=True, gyroscope_reading=True,
        estimated_attitude=True, estimated_rate=True, commanded_wheel_torque=True,
        disturbance_torque=True,
    )

    def run(progress, steps):
        # Each 0.07 s substep ends inside the 0.1 s hold, then the next
        # substep lands on the hold boundary. Every second hold is an ADCS tick.
        solver = CoupledSolver(
            CoupledDOP853Propagator(dt, max_step=0.07), tf=2.43,
            progress=progress, progress_chunk_steps=steps,
        )
        return simulate(
            sat,
            env,
            dyn,
            state,
            solver,
            resultsformat=fields,
            seed=42,
            onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
        )

    base = run(False, 500)
    member = base.satellites["sat_000"]
    changes = np.any(np.diff(member.commanded_wheel_torque, axis=0) != 0.0, axis=1)
    np.testing.assert_array_equal(member.times_s[1:][changes], np.arange(2, 25, 2) * dt)
    for steps in (1, 3, 7, 500):
        _assert_results_equal(base, run(True, steps), member.fields)
    # Quiet runs also yield to Python between chunks to check signals.
    monkeypatch.setattr(dop, "SIGNAL_CHUNK_STEPS", 1)
    _assert_results_equal(base, run(False, 500), member.fields)


def test_dop853_retries_keep_the_same_draw_through_the_final_fraction() -> None:
    """After a rejected trial, integrate the held torque over two steps and 0.03 s."""
    from GenADCS.backends.python.dynamics import BodyFixedForceModel, ConstantTorqueModel
    from GenADCS.backends.python.helpers.random.philox import standard_normals
    from GenADCS.backends.python.noise import GaussianWhiteNoise

    dt, tf, seed = 24.0, 48.03, 42
    arm = np.array([0.0, 0.1, 0.0])
    sat = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    state = State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.1]),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451545.0),
    )
    dyn = DynamicsConfig(
        forces=[BodyFixedForceModel(np.zeros(3), arm, GaussianWhiteNoise(1e-5))],
        torques=[ConstantTorqueModel(np.zeros(3), noise=GaussianWhiteNoise(1e-6))],
    )
    prop = CoupledDOP853Propagator(dt)
    times, states = prop.integrate(state, sat, Environment(), dyn, tf, seed=seed)
    assert 0.0 < times[1] < dt  # The initial dt trial failed the error test.
    assert times[-1] == tf
    # Spherical unit inertia gives dw = (torque + arm x force) * duration.
    expected = np.array([0.0, 0.0, 0.1])
    for tick, duration in enumerate((dt, dt, tf - 2 * dt)):
        force = 1e-5 * standard_normals(np.uint64(seed), tick, 0x60000000, 3)
        torque = 1e-6 * standard_normals(np.uint64(seed), tick, 0x60000001, 3)
        expected += (torque + np.cross(arm, force)) * duration
    np.testing.assert_allclose(states[-1, 4:7], expected, rtol=0.0, atol=1e-15)
    chunk_times, chunk_states = prop.integrate(
        state, sat, Environment(), dyn, tf, seed=seed, progress=True, progress_chunk_steps=1,
    )
    np.testing.assert_array_equal(chunk_times, times)
    np.testing.assert_array_equal(chunk_states, states)


def test_quiet_dop853_releases_chunks_between_sparse_samples(monkeypatch) -> None:
    from GenADCS.backends.python.propagation.coupled_propagators import (
        coupled_dop853_propagator as dop,
    )

    env, state, sat, dyn, _ = _make_setup(with_adcs=False)
    integrate = dop._integrate_adaptive_chunk
    buffers = []

    def capture(*args):
        # A view of even an empty slice keeps the whole chunk allocation alive.
        if len(buffers) >= 2:
            assert buffers[-2]() is None
        times, states, *other = integrate(*args)
        owner = states.copy()
        buffers.append(weakref.ref(owner))
        return times, owner, *other

    monkeypatch.setattr(dop, "SIGNAL_CHUNK_STEPS", 2)
    monkeypatch.setattr(dop, "_integrate_adaptive_chunk", capture)
    times, _ = CoupledDOP853Propagator(0.125, max_step=0.125).integrate(
        state, sat, env, dyn, tf=2.0, record_every=8, progress=False,
    )
    assert len(buffers) >= 8
    np.testing.assert_array_equal(times, [0.0, 1.0, 2.0])


def test_coupled_dop853_progress_bar_output(capfd: pytest.CaptureFixture[str]) -> None:
    env, state, sat, dyn, _ = _make_setup(with_adcs=False, with_j2=True)
    simulate(
        sat,
        env,
        dyn,
        state,
        CoupledSolver(
            CoupledDOP853Propagator(0.25),
            tf=2.0,
            progress=True,
            progress_chunk_steps=2,
        ),
        resultsformat=ResultsFormat(N=1),
    )
    err = capfd.readouterr().err
    assert "Compiling Numba kernels" in err
    assert "Running Python (Numba)" in err
    assert "8/8" in err


_CONTROL_LOGS = (
    "adcs_mode",
    "adcs_goal",
    "goal_attitude",
    "feedforward_torque",
    "feedforward_attitude",
    "feedforward_rate",
    "reference_torque",
    "commanded_wheel_torque",
)


@pytest.mark.parametrize("solver_kind", ["split", "rk4", "dop853"])
def test_progress_chunks_keep_held_control_logs(solver_kind: str) -> None:
    """Control logs between ADCS ticks do not depend on progress_chunk_steps."""
    env = Environment()
    mu = env.planetary_body.gravitational_parameter
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.02, -0.01, 0.03])),
        OrbitalState.from_cartesian(
            [7_000_000.0, 0.0, 0.0], [0.0, np.sqrt(mu / 7e6), 0.0], 2461000.5
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=tuple(axis),
            rotational_inertia=1e-4,
            max_torque=0.05,
            max_momentum=0.5,
        )
        for axis in np.eye(3)
    ]
    idle = ADCSMode(name="idle", goal=NoGoal(), controller=NoController())
    point = ADCSMode(
        name="point",
        goal=QuaternionGoal(np.array([np.cos(0.3), 0.0, np.sin(0.3), 0.0])),
        controller=AttitudeController(feedback=MRPFeedbackLinearized(0.5, 0.2)),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        state_machine=ADCSStateMachine(
            initial="idle", modes=[idle, point], timeline=[(1.0, "point")]
        ),
        N=4,
    )
    geom = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    sat = Satellite(geom, adcs=adcs)
    rf = ResultsFormat(N=1, **{name: True for name in _CONTROL_LOGS})

    def run(**progress):
        if solver_kind == "split":
            solver = Solver(
                orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
                attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
                tf=4.0,
                **progress,
            )
        else:
            propagator = (
                CoupledRK4Propagator(0.25)
                if solver_kind == "rk4"
                else CoupledDOP853Propagator(0.25)
            )
            solver = CoupledSolver(propagator, tf=4.0, **progress)
        return simulate(
            sat,
            env,
            DynamicsConfig(),
            state,
            solver,
            resultsformat=rf,
            seed=0,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
        )

    base = run(progress=False)
    logs = base.satellites["sat_000"].fields
    assert np.isfinite(logs["reference_torque"][4:]).all()
    for chunk_steps in (1, 7, 500):
        chunked = run(progress=True, progress_chunk_steps=chunk_steps)
        _assert_results_equal(base, chunked, _CONTROL_LOGS)


@pytest.mark.parametrize("bad_chunk", [0, -5, True, False, 1.5])
def test_solver_progress_chunk_steps_validation(bad_chunk) -> None:
    with pytest.raises(ValueError, match="progress_chunk_steps must be a positive integer"):
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.25)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.25)),
            tf=1.0,
            progress_chunk_steps=bad_chunk,
        )
    with pytest.raises(ValueError, match="progress_chunk_steps must be a positive integer"):
        CoupledSolver(
            CoupledRK4Propagator(0.25),
            tf=1.0,
            progress_chunk_steps=bad_chunk,
        )


def test_custom_runtimes_retain_compiled_callbacks_after_configuration_release() -> None:
    """Detect dangling function pointers before attempting to invoke a dead callback."""
    import gc

    from GenADCS import ControllerInput, EstimatorInput
    from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.custom import (
        prepare_custom,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.custom import (
        prepare_custom_estimator,
    )

    def control(
        inputs: ControllerInput, memory: np.ndarray, wheel: np.ndarray, dipole: np.ndarray
    ) -> None:
        wheel[0] = inputs.time_s

    def estimate(
        inputs: EstimatorInput, memory: np.ndarray, q: np.ndarray, w: np.ndarray, p: np.ndarray
    ) -> None:
        w[0] = inputs.time_s

    def point(
        inputs: ControllerInput,
        memory: np.ndarray,
        wheel: np.ndarray,
        dipole: np.ndarray,
        reference: PointingReference,
    ) -> None:
        if reference.kind == PointingKind.DIRECTION:
            wheel[0] = reference.target_i[0]

    controller = CustomController.from_python(control)
    pointing = CustomController.from_python(point, with_pointing=True)
    estimator = CustomEstimator.from_python(
        estimate, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.eye(6)
    )
    control_ref = weakref.ref(controller.kernel)
    estimate_ref = weakref.ref(estimator.kernel)
    pointing_ref = weakref.ref(pointing.kernel)
    controls = prepare_custom([controller, pointing])
    estimates = prepare_custom_estimator(estimator)
    del controller, estimator, pointing
    gc.collect()
    assert control_ref() is not None
    assert pointing_ref() is not None
    assert estimate_ref() is not None
    del controls, estimates
