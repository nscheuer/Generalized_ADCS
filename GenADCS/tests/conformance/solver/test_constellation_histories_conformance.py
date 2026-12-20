"""Estimator rows follow sensor ticks and commands hold between ticks."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledDOP853Propagator,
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
    simulate_constellation,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import AngularRateGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")

# Only unfiltered rate controllers need an ideal body rate. All filtered
# members keep their measured gyro input and the original estimation path.
_FILTERED = OnboardInputs(wheel_momentum="ideal")
_UNFILTERED = OnboardInputs(angular_rate="ideal", wheel_momentum="ideal")


def _scenario(every: int, *, record: tuple[str, ...] = ()) -> tuple[Satellite, list[State]]:
    q = np.array([1.0, 0.0, 0.0, 0.0])
    w = np.array([0.0, 0.0, 0.03])
    mode = ADCSMode(
        "track",
        goal=AngularRateGoal(np.zeros(3)),
        controller=AttitudeController(feedback=QuaternionPD(kp=0.1, kd=0.025)),
    )
    adcs = ADCSSubsystem(
        N=every,
        reaction_wheels=[
            ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.001, 0.004, 0.01)
        ],
        sensors=[Gyroscope(np.zeros(3), q, q, 10.0, 4e-6 * np.eye(3), np.zeros(3))],
        estimator=AttitudeMEKF(q, w, np.eye(6) * 1e-5, 0.0, record=record),
        state_machine=ADCSStateMachine(initial="track", modes=[mode]),
    )
    sat = Satellite(SatelliteGeometry(4.0, np.diag([0.08, 0.09, 0.1])), adcs=adcs)
    states = [
        State(
            AttitudeState(q, w),
            OrbitalState.from_cartesian([r, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451545.0),
            WheelMomentumState(wheel_momentum=np.zeros(1)),
        )
        for r in (7000000.0, 7000100.0)
    ]
    return sat, states


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_records_member_histories(backend):
    satellite, states = _scenario(2)
    solver = CoupledSolver(CoupledRK4Propagator(0.25), tf=1.125, progress=False)
    fmt = ResultsFormat(
        estimated_rate=True,
        estimated_covariance=True,
        gyroscope_reading=True,
        reference_torque=True,
        commanded_wheel_torque=True,
    )
    result = simulate_constellation(
        satellite,
        Environment(),
        DynamicsConfig(),
        states,
        solver,
        resultsformat=fmt,
        seed=17,
        backend=backend,
        onboard_inputs=_FILTERED,
    )
    assert len(result.satellites) == 2
    for member in result.satellites.values():
        np.testing.assert_array_equal(member.times_s, np.arange(5) * 0.25)
        fields = member.fields
        # With zero elapsed time the first gyro update has scalar gain P/(P+R).
        prior = np.array([0.0, 0.0, 0.03])
        rate = prior + (5.0 / 7.0) * (fields["gyroscope_reading"][0] - prior)
        np.testing.assert_allclose(
            fields["estimated_rate"][0], rate, rtol=0, atol=1e-12
        )
        covariance = fields["estimated_covariance"][0].reshape(6, 6)
        np.testing.assert_allclose(
            covariance[3:, 3:], np.eye(3) * 20e-6 / 7, atol=1e-14
        )
        for name in ("estimated_rate", "estimated_covariance"):
            assert np.isnan(fields[name][1::2]).all()
            assert np.isfinite(fields[name][::2]).all()
        torque = fields["reference_torque"]
        assert abs(torque[0, 2]) > 1e-5
        np.testing.assert_array_equal(torque[1::2], torque[:-1:2])
        np.testing.assert_allclose(
            fields["commanded_wheel_torque"][:, 0], torque[:, 2], rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("progress", [False, True])
@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_samples_each_member_on_its_own_grid(progress, backend):
    sat, states = _scenario(2)
    other, _ = _scenario(3)
    solver = CoupledSolver(
        CoupledRK4Propagator(0.25), tf=3.125, progress=progress, progress_chunk_steps=3
    )
    names = (
        "estimated_attitude",
        "estimated_rate",
        "estimated_rate_covariance",
        "estimated_covariance",
        "goal_rate",
        "reference_torque",
        "commanded_wheel_torque",
        "gyroscope_reading",
    )
    fmt = ResultsFormat(N=3, **dict.fromkeys(names, True))
    satellites = [sat, other]
    env, dyn = Environment(), DynamicsConfig()
    pair = simulate_constellation(
        satellites,
        env,
        dyn,
        states,
        solver,
        backend=backend,
        onboard_inputs=_FILTERED,
        resultsformat=fmt,
        seed=17,
    )
    for i, satellite in enumerate(satellites):
        seed = (17 + i * 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF
        expected = simulate(
            satellite,
            env,
            dyn,
            states[i],
            solver,
            backend=backend,
            onboard_inputs=_FILTERED,
            resultsformat=fmt,
            seed=seed,
        ).satellites["sat_000"]
        actual = pair.satellites[f"sat_{i:03d}"]
        np.testing.assert_array_equal(actual.times_s, expected.times_s)
        for name in names:
            assert np.isfinite(expected.fields[name]).any(), name
            np.testing.assert_allclose(
                actual.fields[name],
                expected.fields[name],
                rtol=0,
                atol=1e-13,
                err_msg=name,
            )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_mixes_members_of_different_layouts(backend: str) -> None:
    # One member runs a one-mode state machine with an estimator; the other
    # has neither, so their runtimes differ in type. Each must match its own
    # single-satellite run.
    sat, states = _scenario(2)
    q = np.array([1.0, 0.0, 0.0, 0.0])
    plain = Satellite(
        SatelliteGeometry(3.0, np.diag([0.05, 0.06, 0.07])),
        adcs=ADCSSubsystem(N=3, sensors=[Gyroscope(np.zeros(3), q, q, 10.0, 4e-6 * np.eye(3), np.zeros(3))]),
    )
    states[1] = State(states[1].attitude, states[1].orbit)
    satellites = [sat, plain]
    solver = CoupledSolver(CoupledRK4Propagator(0.25), tf=2.125, progress=False)
    fmt = ResultsFormat(satellite_attitude=True, satellite_rate=True, gyroscope_reading=True)
    env, dyn = Environment(), DynamicsConfig()
    pair = simulate_constellation(
        satellites,
        env,
        dyn,
        states,
        solver,
        backend=backend,
        resultsformat=fmt,
        seed=5,
        onboard_inputs=_FILTERED,
    )
    for i, satellite in enumerate(satellites):
        seed = (5 + i * 0x9E3779B97F4A7C15) & 0xFFFF_FFFF_FFFF_FFFF
        expected = simulate(
            satellite,
            env,
            dyn,
            states[i],
            solver,
            backend=backend,
            resultsformat=fmt,
            seed=seed,
            onboard_inputs=_FILTERED,
        ).satellites["sat_000"]
        actual = pair.satellites[f"sat_{i:03d}"]
        np.testing.assert_array_equal(actual.times_s, expected.times_s)
        for name in ("satellite_attitude", "satellite_rate", "gyroscope_reading"):
            assert np.isfinite(expected.fields[name]).any(), name
            np.testing.assert_allclose(
                actual.fields[name], expected.fields[name], rtol=0, atol=1e-13, err_msg=name
            )


def _solver(kind):
    import GenADCS as g

    if kind == "split":
        return g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(0.25)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(0.25)),
            tf=1.625, progress=False,
        )
    prop = g.CoupledRK4Propagator if kind == "rk4" else g.CoupledDOP853Propagator
    solver = g.CoupledSolver(prop(0.25), tf=1.625, progress=False)
    return g.Solver(coupled=solver) if kind == "nested" else solver


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("kind", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("override", [False, True])
def test_single_estimator_records_follow_the_mode(backend: str, kind: str, override: bool) -> None:
    satellite, states = _scenario(1, record=("estimated_rate",))
    if override:
        satellite.adcs.state_machine = ADCSStateMachine(
            initial="track", modes=[ADCSMode("track", estimator=satellite.adcs.estimator)]
        )
        satellite.adcs.estimator = None

    fmt = ResultsFormat(N=2, gyroscope_reading=True)
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(),
        states[0],
        _solver(kind),
        backend=backend,
        resultsformat=fmt,
        onboard_inputs=_FILTERED,
    ).satellites["sat_000"]
    # At t=0 the gyro measures rate directly, with P=1e-5 I and R=4e-6 I.
    prior = np.array([0.0, 0.0, 0.03])
    expected = prior + (1e-5 / 1.4e-5) * (result.fields["gyroscope_reading"][0] - prior)
    np.testing.assert_allclose(result.fields["estimated_rate"][0], expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.times_s, [0.0, 0.5, 1.0, 1.5])
    assert "estimated_rate_covariance" not in result.fields
    assert not fmt.estimated_rate


@pytest.mark.parametrize("kind", ["rk4", "dop853", "nested", "split"])
def test_fleet_matches_individual_runs_with_models_and_wrapped_seeds(kind):
    """Use the same two members on all backends, including a model override."""
    first, states = _scenario(2)
    second, _ = _scenario(3)
    model, _ = _scenario(3)
    model.adcs.sensors[0].bias = np.array([0.01, -0.02, 0.03])
    env, dyn = Environment(), DynamicsConfig()
    fmt = ResultsFormat(N=2, gyroscope_reading=True, estimated_rate=True, commanded_wheel_torque=True)
    seed = 2**64 - 2
    reference = {}
    for backend in ("Python", "C", "Rust"):
        solver = _solver(kind)
        run = simulate_constellation(
            [first, second], env, dyn, states, solver, backend=backend, resultsformat=fmt,
            seed=np.uint64(seed), model_satellites=[None, model],
            onboard_inputs=_FILTERED,
        )
        assert run.backend == backend and run.N == fmt.N
        assert list(run.satellites) == ["sat_000", "sat_001"]
        for i, sat in enumerate((first, second)):
            expected = simulate(
                sat, env, dyn, states[i], solver, backend=backend, resultsformat=fmt,
                seed=(seed + i * 0x9E3779B97F4A7C15) % 2**64,
                model_satellite=None if i == 0 else model,
                onboard_inputs=_FILTERED,
            ).satellites["sat_000"]
            actual = run.satellites[f"sat_{i:03d}"]
            np.testing.assert_array_equal(actual.times_s, np.arange(4) * 0.5)
            np.testing.assert_array_equal(actual.times_s, expected.times_s)
            assert set(actual.fields) == set(expected.fields)
            if i == 1:
                prior = np.array([0.0, 0.0, 0.03])
                innovation = actual.gyroscope_reading[0] - model.adcs.sensors[0].bias - prior
                np.testing.assert_allclose(
                    actual.estimated_rate[0], prior + (5.0 / 7.0) * innovation, atol=1e-12, rtol=0
                )
            for name, values in actual.fields.items():
                np.testing.assert_allclose(values, expected.fields[name], atol=1e-13, rtol=0)
                if backend == "Python":
                    reference[i, name] = values
                else:
                    np.testing.assert_allclose(
                        values, reference[i, name], atol=1e-11, rtol=1e-12, err_msg=name
                    )


@pytest.mark.parametrize("kind", ["rk4", "dop853", "nested", "split"])
@pytest.mark.parametrize("module,backend", [("python", "Python"), ("cpp", "C"), ("rust", "Rust")])
def test_fleet_checks_shared_estimator_fields_before_any_member(
    kind: str, module: str, backend: str
) -> None:
    from unittest.mock import patch

    first, states = _scenario(2, record=("kalman_gain",))
    second, _ = _scenario(2)
    second.adcs.estimator = None
    # A diagnostic requested on the first estimator enters the common format.
    # Member two cannot supply it, so even member one's initial tick must wait.
    hook = "simulate"
    if kind == "rk4":
        hook = "sample_sensors" if backend == "Python" else "_integrate_rk4"
    with patch(
        f"GenADCS.backends.{module}.simulate_constellation.{hook}",
        side_effect=AssertionError("member started before fleet validation"),
    ) as run_member:
        with pytest.raises(ValueError, match="kalman_gain requires an estimator"):
            simulate_constellation(
                [first, second],
                Environment(),
                DynamicsConfig(),
                states,
                _solver(kind),
                backend=backend,
                onboard_inputs=(_FILTERED, _UNFILTERED),
            )
        run_member.assert_not_called()


@pytest.mark.parametrize("module,backend", [("cpp", "C"), ("rust", "Rust")])
@pytest.mark.parametrize("kind", ["rk4", "dop853", "split"])
def test_later_mode_request_reaches_fleet_preflight(module: str, backend: str, kind: str) -> None:
    from unittest.mock import patch

    first, states = _scenario(2)
    first.adcs.estimator = None
    second, _ = _scenario(2, record=("kalman_gain",))
    second.adcs.state_machine = ADCSStateMachine(
        initial="idle",
        modes=[ADCSMode("idle"), ADCSMode("track", estimator=second.adcs.estimator)],
        timeline=[(0.5, "track")],
    )
    second.adcs.estimator = None
    hook = "_integrate_rk4" if kind == "rk4" else "simulate"
    with patch(f"GenADCS.backends.{module}.simulate_constellation.{hook}") as run_member:
        with pytest.raises(ValueError, match="kalman_gain requires an estimator"):
            simulate_constellation(
                [first, second],
                Environment(),
                DynamicsConfig(),
                states,
                _solver(kind),
                backend=backend,
                onboard_inputs=(_UNFILTERED, _FILTERED),
            )
        run_member.assert_not_called()


@pytest.mark.parametrize("field", ["adcs_mode", "adcs_goal", "obc_mode"])
def test_rk4_rejects_unavailable_trace_before_sampling(field: str) -> None:
    from unittest.mock import patch

    first, states = _scenario(2)
    first.adcs.state_machine = None
    with patch("GenADCS.backends.python.simulate_constellation.sample_sensors") as tick:
        with pytest.raises(ValueError, match=f"{field} requires"):
            simulate_constellation(
                first,
                Environment(),
                DynamicsConfig(),
                states,
                _solver("rk4"),
                resultsformat=ResultsFormat(**{field: True}),
            )
        tick.assert_not_called()


@pytest.mark.parametrize("kind", ["dop853", "nested", "split", "rk4"])
def test_fleet_shares_estimator_requests_from_the_last_member(kind: str) -> None:
    first, states = _scenario(2)
    second, _ = _scenario(2, record=("kalman_gain",))
    result = simulate_constellation(
        [first, second],
        Environment(),
        DynamicsConfig(),
        states,
        _solver(kind),
        onboard_inputs=_FILTERED,
    )
    # The first gyro update has a 1e-5 rate variance and 4e-6 measurement variance.
    expected = np.vstack((np.zeros((3, 3)), np.eye(3) * (5.0 / 7.0)))
    for key in ("sat_000", "sat_001"):
        gain = result.satellites[key].fields["kalman_gain"][0].reshape(6, 3)
        np.testing.assert_allclose(gain, expected, atol=1e-13, rtol=0.0)


@pytest.mark.parametrize("kind", ["dop853", "split", "rk4"])
@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_shared_core_estimate_allows_an_unfiltered_member(kind: str, backend: str) -> None:
    first, states = _scenario(2, record=("kalman_gain",))
    second, _ = _scenario(2)
    second.adcs.estimator = None
    result = simulate_constellation(
        [first, second],
        Environment(),
        DynamicsConfig(),
        states,
        _solver(kind),
        backend=backend,
        resultsformat=ResultsFormat(
            estimated_rate=True, gyroscope_reading=True, commanded_wheel_torque=True
        ),
        onboard_inputs=(_FILTERED, _UNFILTERED),
    )
    # Only the second member uses true rate. The first gets a scalar gyro
    # gain P/(P+R) and a Z torque of -Kd*wz + (Jy-Jx)*wx*wy at zero momentum.
    filtered = result.satellites["sat_000"].fields
    prior = np.array([0.0, 0.0, 0.03])
    x, y, z = prior + (5.0 / 7.0) * (filtered["gyroscope_reading"][0] - prior)
    expected = -0.025 * z + (0.09 - 0.08) * x * y
    assert filtered["commanded_wheel_torque"][0, 0] == pytest.approx(expected, abs=1e-12)
    # A requested core estimate allows missing diagnostic rows on an unfiltered member.
    fields = result.satellites["sat_001"].fields
    assert fields["commanded_wheel_torque"][0, 0] == pytest.approx(-0.025 * 0.03, abs=1e-12)
    for name, width in (("estimated_rate", 3), ("kalman_gain", 18)):
        assert fields[name].shape == (7, width)
        assert np.isnan(fields[name]).all()


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("kind", ["rk4", "dop853", "split"])
def test_shared_attitude_fields_preserve_orbit_only_member(kind: str, backend: str) -> None:
    from GenADCS.backends.python.hardware.ADCS_subsystem import OrbitGNSS
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import GNSS

    first, states = _scenario(1, record=("kalman_gain",))
    second = Satellite(
        SatelliteGeometry(3.0, np.eye(3)),
        adcs=ADCSSubsystem(
            N=1,
            sensors=[GNSS(np.eye(6), np.zeros(6))],
            orbit_estimator=OrbitGNSS(record=("estimated_position",)),
        ),
    )
    states[1] = State(states[1].attitude, states[1].orbit)
    result = simulate_constellation(
        [first, second],
        Environment(),
        DynamicsConfig(),
        states,
        _solver(kind),
        backend=backend,
        onboard_inputs=_FILTERED,
        resultsformat=ResultsFormat(estimated_rate=True, gnss_reading=True),
    )
    fields = result.satellites["sat_001"].fields
    for name, width in (("estimated_rate", 3), ("kalman_gain", 18)):
        assert fields[name].shape == (7, width)
        assert np.isnan(fields[name]).all()
    assert np.isfinite(fields["estimated_position"]).all()
    np.testing.assert_array_equal(fields["estimated_position"], fields["gnss_reading"][:, :3])
    assert "estimated_position" not in result.satellites["sat_000"].fields


def _counting_estimator(ticks):
    from GenADCS import CustomEstimator

    def estimate(inputs, memory, attitude, rate, covariance):
        ticks.append(inputs.time_s)
        memory[0] += 1.0
        rate[2] = 0.001 * memory[0]

    return CustomEstimator.from_python(
        estimate, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.eye(6), state_size=1
    )


@pytest.mark.parametrize("kind", ["rk4", "dop853", "split"])
def test_python_fleet_callback_order_and_independent_memory(kind):
    sat, states = _scenario(2)
    ticks = []
    sat.adcs.estimator = _counting_estimator(ticks)
    result = simulate_constellation(
        sat, Environment(), DynamicsConfig(), states, _solver(kind),
        resultsformat=ResultsFormat(N=2, estimated_rate=True),
        onboard_inputs=_FILTERED,
    )
    one_member = [0.0, 0.5, 1.0, 1.5]
    expected = np.repeat(one_member, 2) if kind == "rk4" else one_member * 2
    np.testing.assert_array_equal(ticks, expected)
    for member in result.satellites.values():
        np.testing.assert_allclose(member.estimated_rate[:, 2], 0.001 * np.arange(1, 5))


@pytest.mark.parametrize("kind", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("invalid", ["mode", "process", "orbit"])
def test_python_fleet_checks_later_estimators_before_initial_tick(kind: str, invalid: str) -> None:
    from GenADCS import OrbitGNSS

    first, states = _scenario(2)
    ticks = []
    first.adcs.estimator = _counting_estimator(ticks)
    second, _ = _scenario(3)
    if invalid == "mode":
        second.adcs.state_machine = ADCSStateMachine(
            initial="bad", modes=[ADCSMode("bad", estimator=second.adcs.estimator)]
        )
        error, message = NotImplementedError, "per-mode estimator"
    elif invalid == "process":
        second.adcs.estimator.control_noise = np.array([0.1, 0.2])
        error, message = ValueError, "control_noise"
    else:
        second.adcs.orbit_estimator = OrbitGNSS()
        error, message = ValueError, "GNSS"
    with pytest.raises(error, match=message):
        simulate_constellation(
            [first, second],
            Environment(),
            DynamicsConfig(),
            states,
            _solver(kind),
            onboard_inputs=_FILTERED,
        )
    assert ticks == []


@pytest.mark.parametrize("kind", ["dop853", "nested", "split"])
def test_python_fallback_preserves_fleet_validation_and_replay(kind):
    sat, states = _scenario(2)
    env, dyn, solver = Environment(), DynamicsConfig(), _solver(kind)
    args = sat, env, dyn, states, solver
    with pytest.raises(ValueError, match="nonempty"):
        simulate_constellation(sat, env, dyn, [], solver)
    with pytest.raises(ValueError, match="seed"):
        simulate_constellation(*args, seed=True)
    with pytest.raises(ValueError, match="seed"):
        simulate_constellation(*args, seed=2**64)
    with pytest.raises(ValueError, match="model satellites"):
        simulate_constellation(*args, model_satellites=[None])
    with pytest.raises(ValueError, match="dynamics configs"):
        simulate_constellation(sat, env, [dyn], states, solver)
    result = simulate_constellation(
        *args,
        seed=15,
        resultsformat=ResultsFormat(gyroscope_reading=True),
        onboard_inputs=_FILTERED,
    )
    replay = result.rerun()
    for key, sat_result in result.satellites.items():
        np.testing.assert_array_equal(sat_result.gyroscope_reading, replay.satellites[key].gyroscope_reading)
    if kind in ("split", "nested"):
        from GenADCS import Solver
        from GenADCS.backends.python.dynamics import ConstantTorqueModel

        assert isinstance(solver, Solver)
        solver.dynamics = DynamicsConfig(torques=[ConstantTorqueModel([0.0, 0.0, 1e-6])])
        with pytest.raises(ValueError, match="Solver.dynamics"):
            simulate_constellation(
                sat,
                env,
                [solver.dynamics, dyn],
                states,
                solver,
                onboard_inputs=_FILTERED,
            )
        solver.dynamics = dyn
    states[1].orbit.julian_date += 1.0
    with pytest.raises(ValueError, match="julian_date"):
        simulate_constellation(*args)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_solver_dynamics_must_match_every_member(backend):
    from GenADCS import Solver
    from GenADCS.backends.python.dynamics import ConstantTorqueModel

    satellite, states = _scenario(2)
    dynamics = DynamicsConfig(torques=[ConstantTorqueModel([0.0, 0.0, 1e-6])])
    solver = Solver(
        dynamics=dynamics,
        coupled=CoupledSolver(CoupledRK4Propagator(0.25), tf=1.0, progress=False),
    )
    with pytest.raises(ValueError, match="Solver.dynamics"):
        simulate_constellation(
            satellite, Environment(), [dynamics, DynamicsConfig()], states, solver,
            backend=backend,
            onboard_inputs=_FILTERED,
        )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_requires_matching_members_and_epoch(backend):
    satellite, states = _scenario(1)
    environment = Environment()
    dynamics = DynamicsConfig()
    solver = CoupledSolver(CoupledRK4Propagator(0.25), tf=1.0, progress=False)
    with pytest.raises(ValueError, match="expected 2 satellites to match states"):
        simulate_constellation([satellite], environment, dynamics, states, solver, backend=backend)
    with pytest.raises(ValueError, match="expected 2 dynamics configs to match states"):
        simulate_constellation(satellite, environment, [dynamics], states, solver, backend=backend)
    states[1].orbit = OrbitalState.from_cartesian(
        [7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2451546.0
    )
    with pytest.raises(ValueError, match="same julian_date .*sat 1 differs"):
        simulate_constellation(satellite, environment, dynamics, states, solver, backend=backend)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("commands", (False, True))
def test_zero_duration_run_records_the_first_row(backend, commands):
    sat, states = _scenario(1)
    fmt = ResultsFormat(N=1, adcs_mode=True, adcs_goal=True, estimated_rate=True, commanded_wheel_torque=commands)
    rk4, dop853 = (
        simulate(
            sat, Environment(), DynamicsConfig(), states[0],
            CoupledSolver(propagator(0.25), tf=0.0, progress=False),
            backend=backend, resultsformat=fmt,
            onboard_inputs=_FILTERED,
        ).satellites["sat_000"]
        for propagator in (CoupledRK4Propagator, CoupledDOP853Propagator)
    )
    np.testing.assert_array_equal(dop853.times_s, [0.0])
    assert dop853.fields.keys() == rk4.fields.keys()
    for name, value in rk4.fields.items():
        np.testing.assert_array_equal(dop853.fields[name], value, err_msg=name)


@pytest.mark.parametrize("propagator", (CoupledRK4Propagator, CoupledDOP853Propagator))
def test_zero_duration_integration_returns_the_start(propagator):
    sat, states = _scenario(1)
    sat = Satellite(sat.geometry, adcs=ADCSSubsystem(reaction_wheels=sat.adcs.reaction_wheels))
    times, vectors = propagator(0.25).integrate(states[0], sat, Environment(), DynamicsConfig(), 0.0)
    np.testing.assert_array_equal(times, [0.0])
    assert vectors.shape[0] == 1
