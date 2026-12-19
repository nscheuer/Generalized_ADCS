"""Monte Carlo input and time-grid contracts shared by all simulation backends."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from importlib import import_module
from inspect import isclass, signature
from multiprocessing import get_context
from threading import Event

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.dynamics import ProjectedAreaDragForceModel
from GenADCS.backends.python.dynamics import SentmanDragForceModel, SentmanDragTorqueModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.shared import montecarlo

_Setup = tuple[g.Satellite, g.Environment, g.DynamicsConfig, g.State, g.CoupledSolver]


@pytest.fixture
def setup_mc() -> _Setup:
    satellite = g.Satellite(
        geometry=g.SatelliteGeometry(mass=10.0, inertia=np.eye(3)),
        adcs=g.ADCSSubsystem(N=1),
    )
    state = g.State(
        attitude=g.AttitudeState(orientation=np.array([1.0, 0.0, 0.0, 0.0]), rates=np.zeros(3)),
        orbit=g.OrbitalState.from_cartesian(
            np.array([7e6, 0.0, 0.0]), np.array([0.0, 7546.0, 0.0]), julian_date=2460000.5,
        ),
    )
    solver = g.CoupledSolver(g.CoupledRK4Propagator(dt=0.5), tf=5.0, progress=True)
    return satellite, g.Environment(planetary_body=g.Earth()), g.DynamicsConfig(), state, solver


@pytest.mark.parametrize(
    "package, override, expected",
    [
        ("GenADCS", None, "Python"),
        ("GenADCS.backends.python", None, "Python"),
        ("GenADCS.backends.shared.montecarlo", None, "Python"),
        ("GenADCS.backends.cpp", None, "C"),
        ("GenADCS.backends.rust", None, "Rust"),
        ("GenADCS.backends.cpp", "Python", "Python"),
        ("GenADCS.backends.rust", "cpp", "C"),
        ("GenADCS.backends.cpp", "rust", "Rust"),
    ],
)
@pytest.mark.parametrize("fleet", [False, True])
def test_package_backend_dispatch(setup_mc, package, override, expected, fleet, monkeypatch):
    # Check the function that actually integrates the run, as well as its recorded backend.
    runner = import_module(package).simulate_mc
    target = {"Python": "python", "C": "cpp", "Rust": "rust"}[expected]
    entry = "simulate_constellation" if fleet else "simulate"
    module = import_module(f"GenADCS.backends.{target}.{entry}")
    simulate = getattr(module, entry)
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs["backend"])
        return simulate(*args, **kwargs)

    monkeypatch.setattr(module, entry, record)
    sat, env, dyn, state, solver = setup_mc
    options = {} if override is None else {"backend": override}
    # Exercise the native thread pool. The Python spy stays in the parent process.
    n_runs = 1 if expected == "Python" else 2
    result = runner(
        sat, env, dyn, [state, state] if fleet else state, solver,
        n_runs=n_runs, max_workers=2, **options,
    )
    assert not result.failures
    assert calls == [expected] * n_runs
    assert all(run.configuration["backend"] == expected for run in result)


@pytest.mark.parametrize("package", ["cpp", "rust"])
def test_native_mc_rejects_unknown_override(setup_mc, package):
    runner = import_module(f"GenADCS.backends.{package}").simulate_mc
    with pytest.raises(ValueError, match="unknown backend"):
        runner(*setup_mc, n_runs=1, backend="unknown")


@pytest.mark.parametrize("short", ["satellite", "dynamics"])
def test_rejects_short_constellation_inputs(setup_mc: _Setup, short: str) -> None:
    sat, env, dyn, state, solver = setup_mc
    satellites = [sat] if short == "satellite" else [sat, sat]
    dynamics = [dyn] if short == "dynamics" else [dyn, dyn]
    with pytest.raises(ValueError, match=short):
        g.simulate_mc(satellites, env, dynamics, [state, state], solver, n_runs=1)


def test_rejects_two_sources_of_orbit_epoch(setup_mc: _Setup) -> None:
    _, _, _, state, _ = setup_mc
    with pytest.raises(ValueError, match="julian_date"):
        g.MCConfig(orbit=state.orbit, julian_date=2460005.5)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_nested_coupled_duration(setup_mc: _Setup, backend: str) -> None:
    sat, env, dyn, state, coupled = setup_mc
    solver = g.Solver(dynamics=dyn, coupled=coupled, tf=coupled.tf)
    res = g.simulate_mc(
        sat, env, dyn, state, solver, g.MCConfig(dt=0.25, tf=1.0),
        n_runs=1, backend=backend,
    )
    assert not res.failures
    np.testing.assert_array_equal(res[0].satellites["sat_000"].times_s, [0, 0.25, 0.5, 0.75, 1])
    assert solver.coupled is coupled
    assert coupled.dt == 0.5 and coupled.tf == 5.0 and coupled.progress


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_timing_is_shared_per_field(setup_mc: _Setup, backend: str) -> None:
    sat, env, dyn, state, solver = setup_mc
    configs = [g.MCConfig(), g.MCConfig(dt=0.25), g.MCConfig(dt=0.125, tf=1.0)]
    res = g.simulate_mc(sat, env, dyn, [state] * 3, solver, configs, n_runs=1, backend=backend)
    assert not res.failures
    assert res.parameters is not None
    assert res.parameters["run_000"] == {"dt": 0.25, "tf": 1.0}
    assert len(res[0].satellites) == 3
    for trajectory in res[0].satellites.values():
        np.testing.assert_array_equal(trajectory.times_s, [0, 0.25, 0.5, 0.75, 1])


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_noise_is_distinct_and_replayable(setup_mc: _Setup, backend: str) -> None:
    sat, env, dyn, state, solver = setup_mc
    q = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = Gyroscope(np.zeros(3), q, q, 1.0, 1e-6 * np.eye(3), np.zeros(3))
    sat = g.Satellite(geometry=sat.geometry, adcs=g.ADCSSubsystem(N=1, sensors=[gyro]))
    base = 2**64 - 1
    states = [state] * 3
    fmt = g.ResultsFormat(gyroscope_reading=True)

    def ensemble(workers: int) -> g.MonteCarloResult:
        return g.simulate_mc(
            sat, env, dyn, states, solver, n_runs=2, seed=np.uint64(base),
            resultsformat=fmt, backend=backend, max_workers=workers,
        )

    serial = ensemble(1)
    assert not serial.failures
    # Identical stationary gyros measure only noise. Previously, (0, 1)
    # and (1, 0) shared a stream, as did (0, 2) and (1, 1).
    readings = np.stack([
        member.fields["gyroscope_reading"]
        for run in serial for member in run.satellites.values()
    ])
    assert np.isfinite(readings).all()
    assert len(np.unique(readings, axis=0)) == 6

    parallel = ensemble(2)
    assert not parallel.failures
    assert serial.seeds is not None
    assert serial.seeds == parallel.seeds == {
        "run_000": base,
        "run_001": (base + 3 * 0x9E3779B97F4A7C15) % 2**64,
    }
    for key, run in serial.runs.items():
        assert run.to_inputs()["seed"] == serial.seeds[key]
        for other in (parallel[key], run.rerun()):
            for name, member in run.satellites.items():
                np.testing.assert_array_equal(
                    other.satellites[name].fields["gyroscope_reading"],
                    member.fields["gyroscope_reading"],
                )


def test_constellation_stride_only_affects_noise_seeds(setup_mc: _Setup) -> None:
    sat, env, dyn, state, solver = setup_mc
    config = g.MCConfig(mass=lambda rng: rng.uniform(9.0, 11.0))
    single = g.simulate_mc(sat, env, dyn, state, solver, config, n_runs=2, seed=7, max_workers=1)
    pair = g.simulate_mc(sat, env, dyn, [state] * 2, solver, config, n_runs=2, seed=7, max_workers=1)
    assert not single.failures and not pair.failures
    assert single.seeds == {"run_000": 7, "run_001": 7 + 0x9E3779B97F4A7C15}
    assert single.parameters is not None and pair.parameters is not None
    for r in range(2):
        key = f"run_{r:03d}"
        rng = np.random.default_rng(np.random.SeedSequence([7, r]))
        assert pair.parameters[key]["sat_000"] == single.parameters[key] == {"mass": rng.uniform(9.0, 11.0)}
        assert pair.parameters[key]["sat_001"] == {"mass": rng.uniform(9.0, 11.0)}


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_parameter_draws_separate_the_seed_from_the_trial(setup_mc: _Setup, backend: str) -> None:
    sat, env, dyn, state, solver = setup_mc
    config = g.MCConfig(mass=lambda rng: rng.uniform(9.0, 11.0))

    def draw(seed: int) -> g.MonteCarloResult:
        return g.simulate_mc(
            sat,
            env,
            dyn,
            [state, state],
            solver,
            config,
            n_runs=2,
            backend=backend,
            seed=seed,
            max_workers=1,
        )

    low = draw(0)
    high = draw(2**32)
    repeat = draw(2**32)
    top = draw(2**64 - 1)
    assert not any(study.failures for study in (low, high, repeat, top))
    assert top.parameters is not None and top.parameters != high.parameters
    assert low.parameters is not None and high.parameters is not None
    assert high.parameters == repeat.parameters
    assert low.parameters["run_001"] != high.parameters["run_000"]
    assert high.seeds == {"run_000": 2**32, "run_001": (2**32 + 2 * 0x9E3779B97F4A7C15) % 2**64}
    # These inputs used to share the two 32-bit entropy words [0, 1].
    # The small seed and trial must still reproduce the original draws.
    rng = np.random.default_rng(np.random.SeedSequence([0, 1]))
    for member in ("sat_000", "sat_001"):
        assert low.parameters["run_001"][member] == {"mass": rng.uniform(9.0, 11.0)}


def test_rejects_noise_seed_exhaustion_before_sampling(setup_mc: _Setup) -> None:
    sat, env, dyn, state, solver = setup_mc
    config = g.MCConfig(mass=lambda rng: pytest.fail("unexpected parameter draw"))
    with pytest.raises(ValueError, match="noise seeds"):
        g.simulate_mc(sat, env, dyn, [state] * 2, solver, config, n_runs=2**63 + 1)


def test_spawned_worker_receives_simulation_inputs(setup_mc: _Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fork can mask a missing initializer by inheriting the parent's inputs.
    monkeypatch.setattr(
        montecarlo, "ProcessPoolExecutor",
        partial(ProcessPoolExecutor, mp_context=get_context("spawn")),
    )
    sat, env, dyn, state, solver = setup_mc
    # Exercise the frozen bindings and the editable command schedule across
    # the process boundary, including the first command handled by the worker.
    from GenADCS.backends.python.hardware import Mode, OBCStateMachine, OBCSubsystem, Telecommand, Transition

    mission = OBCStateMachine(
        "idle", [Mode("idle", bindings={"payload": {"camera": False}}), Mode("active")],
        [Transition("idle", "active", Telecommand("START"))],
    )
    sat.obc = OBCSubsystem(state_machine=mission)
    sat.obc.timeline.append((0.5, "START"))
    # The first run warms up in the parent. Of the two worker runs, only
    # the last gets a momentum for a wheel that the satellite does not have.
    momenta = iter([np.empty(0), np.empty(0), np.array([0.01])])
    res = g.simulate_mc(
        sat, env, dyn, state, solver, g.MCConfig(tf=1.0, h=lambda rng: next(momenta)),
        n_runs=3, backend="Python", max_workers=2, resultsformat=g.ResultsFormat(obc_mode=True),
    )
    assert res.failures is not None
    assert [(f["index"], f["error"]) for f in res.failures] == [(2, "ValueError")]
    assert "wheel momenta" in res.failures[0]["message"]
    assert len(res) == 2
    np.testing.assert_array_equal(res[1].satellites["sat_000"].times_s, [0, 0.5, 1])
    np.testing.assert_array_equal(res[1].satellites["sat_000"].obc_mode[:, 0], [0, 1, 1])


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_sampler_with_defaults_gets_one_draw_per_run(setup_mc: _Setup, backend: str) -> None:
    sat, env, dyn, state, solver = setup_mc
    calls = []

    def draw_mass(rng, nominal=12.0, *, width=0.1):
        calls.append(nominal + rng.uniform(0.0, width))
        return calls[-1]

    res = g.simulate_mc(
        sat, env, dyn, state, solver, g.MCConfig(mass=draw_mass),
        n_runs=2, seed=7, backend=backend, max_workers=1,
    )
    assert not res.failures
    assert len(calls) == 2
    for index, value in enumerate(calls):
        assert 12.0 <= value <= 12.1
        assert res.parameters[f"run_{index:03d}"]["mass"] == value


@pytest.mark.parametrize("module", ["python", "cpp", "rust"])
def test_geometry_models_declare_monte_carlo_dependencies(module: str) -> None:
    dynamics = import_module(f"GenADCS.backends.{module}.dynamics")
    for name in dynamics.__all__:
        model = getattr(dynamics, name)
        if isclass(model) and "geometry" in signature(model).parameters:
            assert montecarlo._GEOMETRY_MODEL_FIELDS.get(name), name


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_sentman_uses_drawn_center_of_mass_and_original_parameters(
    setup_mc: _Setup, backend: str,
) -> None:
    _, _, _, state, solver = setup_mc
    panel = g.SatellitePanel((0.5, 0.0, 0.0), (-np.pi / 2, 0.0, 0.0), (1.0, 1.0))
    geometry = g.SatelliteGeometry(mass=10.0, inertia=np.eye(3), panels=[panel])
    gas = (1200.0, 250.0, 0.8, 24.0)
    dynamics = g.DynamicsConfig(
        forces=[SentmanDragForceModel(geometry, *gas)],
        torques=[SentmanDragTorqueModel(geometry, *gas)],
    )

    def check_draw(_rng, satellite, drawn, initial):
        for model in drawn.forces + drawn.torques:
            assert (
                model.gas_temperature, model.wall_temperature,
                model.accommodation, model.molecular_mass_amu,
            ) == gas
        return satellite, drawn, initial

    config = g.MCConfig(center_of_mass=lambda rng: rng.normal(0.0, 0.01, 3), custom=check_draw)
    res = g.simulate_mc(
        g.Satellite(geometry), g.Environment(atmosphere=g.NRLMSISE00()), dynamics, state,
        solver, config, n_runs=2, seed=7, backend=backend, max_workers=1,
        resultsformat=g.ResultsFormat(aerodynamic_force=True, aerodynamic_torque=True),
    )
    assert not res.failures, res.failures
    assert len(res) == 2
    for index, run in enumerate(res):
        # At the initial identity attitude the inertial force is also the body force.
        sat = run.satellites["sat_000"]
        center = res.parameters[f"run_{index:03d}"]["center_of_mass"]
        arm = np.subtract(panel.position, center)
        expected = np.cross(arm, sat.aerodynamic_force[0])
        assert np.linalg.norm(expected) > 0
        np.testing.assert_allclose(sat.aerodynamic_torque[0], expected, rtol=1e-12, atol=1e-20)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("replace_model", [False, True])
def test_bias_draw_preserves_model_unless_replaced(
    setup_mc: _Setup, backend: str, replace_model: bool,
) -> None:
    sat, env, dyn, state, solver = setup_mc
    q = np.array([1.0, 0.0, 0.0, 0.0])
    initial = np.array([0.01, -0.02, 0.03])
    offset = np.array([0.02, 0.01, -0.01])
    rate = np.array([0.1, -0.2, 0.3])
    drift = np.array([0.002, -0.003, 0.001])
    model = g.Bias(initial, drift_rate=drift, scale_factor_error=0.05)
    gyro = Gyroscope(np.zeros(3), q, q, 1.0, np.eye(3) * 1e-30, model)
    sat = g.Satellite(geometry=sat.geometry, adcs=g.ADCSSubsystem(N=1, sensors=[gyro]))
    draw = g.Bias(offset) if replace_model else offset
    config = g.MCConfig(w=rate, sensor_biases={0: draw}, tf=1.0)
    res = g.simulate_mc(
        sat, env, dyn, state, solver, config, n_runs=1, backend=backend,
        resultsformat=g.ResultsFormat(gyroscope_reading=True),
    )
    assert not res.failures
    trajectory = res[0].satellites["sat_000"]
    # With spherical inertia and no torque the true rate is constant.
    expected = np.tile(rate + offset, (3, 1))
    if not replace_model:
        expected += 0.05 * rate + np.outer([0.0, 0.5, 1.0], drift)
    np.testing.assert_allclose(trajectory.fields["gyroscope_reading"], expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(gyro.bias, initial)
    np.testing.assert_array_equal(gyro.bias_model.bias, initial)


def test_scalar_draw_preserves_random_walk_and_bounds() -> None:
    q = np.array([1.0, 0.0, 0.0, 0.0])
    gyro = Gyroscope(
        np.zeros(3), q, q, 1.0, np.eye(3) * 1e-30,
        g.Bias(0.0, std_bias=[0.01, 0.02, 0.03], bounds=(-0.2, 0.2)),
    )
    drawn = montecarlo._set_drawn_bias(gyro, 0.05)
    np.testing.assert_array_equal(drawn.bias, np.full(3, 0.05))
    np.testing.assert_array_equal(drawn.bias_model.bias, drawn.bias)
    np.testing.assert_array_equal(drawn.bias_model.std_bias, [0.01, 0.02, 0.03])
    np.testing.assert_array_equal(drawn.bias_model.bounds, np.array([[-0.2] * 3, [0.2] * 3]))
    drawn.bias_model.std_bias[0] = 0.0
    assert gyro.bias_model.std_bias[0] == 0.01


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("workers", [1, 2])
def test_overlapping_ensembles_keep_their_inputs(
    setup_mc: _Setup, backend: str, workers: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each orbit is circular only with its own GM. The two calls also request
    # different output intervals to make cross-talk visible in both fields.
    sat, _, dyn, state, solver = setup_mc
    radius = 7e6
    earth, other = g.Earth(), g.Earth()
    other.gravitational_parameter *= 1.01
    started, resume = Event(), Event()
    execute = montecarlo._exec_mc_case

    def paused(*args):
        started.set()
        assert resume.wait(timeout=30)
        return execute(*args)

    def run(body, every, max_workers):
        orbit = g.OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, np.sqrt(body.gravitational_parameter / radius), 0.0],
            julian_date=state.orbit.julian_date,
        )
        return g.simulate_mc(
            sat, g.Environment(planetary_body=body), dyn, g.State(state.attitude, orbit), solver,
            n_runs=2, backend=backend, max_workers=max_workers,
            resultsformat=g.ResultsFormat(N=every, satellite_position=True),
        )

    if backend == "Python":
        run(other, 5, 1)  # Keep cold JIT compilation outside the gate timeout.
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with monkeypatch.context() as gate:
                gate.setattr(montecarlo, "_exec_mc_case", paused)
                outer = pool.submit(run, earth, 1, workers)
                assert started.wait(timeout=30)
            # Restore the picklable worker before Python's warm-up finishes.
            inner = run(other, 5, 1)
        finally:
            resume.set()
        first = outer.result()

    for ensemble, body, every in ((first, earth, 1), (inner, other, 5)):
        assert not ensemble.failures
        assert len(ensemble) == 2
        times = np.arange(0, 11, every) * 0.5
        angle = times[-1] * np.sqrt(body.gravitational_parameter / radius**3)
        expected_x = radius * np.cos(angle)
        for result in ensemble:
            trajectory = result.satellites["sat_000"]
            np.testing.assert_allclose(
                trajectory.fields["satellite_position"][-1, 0], expected_x, atol=1e-6, rtol=0,
            )
            assert result.N == every
            np.testing.assert_array_equal(trajectory.times_s, times)


@pytest.mark.parametrize("backend", ["C", "Rust"])
def test_drag_runs_do_not_depend_on_the_worker_count(setup_mc: _Setup, backend: str) -> None:
    """The NRLMSISE-00 working values must not be shared between threads."""
    satellite, _, _, state, _ = setup_mc
    # The panel faces +y, the direction of flight.
    panel = g.SatellitePanel((0.0, 0.1, 0.0), (-np.pi / 2, 0.0, 0.0), (1.0, 1.0))
    geometry = g.SatelliteGeometry(mass=10.0, inertia=np.eye(3), panels=[panel])
    satellite = g.Satellite(geometry=geometry, adcs=satellite.adcs)
    environment = g.Environment(planetary_body=g.Earth(), atmosphere=g.NRLMSISE00())
    dynamics = g.DynamicsConfig(forces=[ProjectedAreaDragForceModel(geometry)], torques=[])
    # Long enough for the runs to overlap, since the setup holds the GIL.
    solver = g.CoupledSolver(g.CoupledRK4Propagator(dt=0.5), tf=2000.0, progress=False)

    def positions(workers: int) -> list[np.ndarray]:
        radius = iter([6.9e6, 7.0e6] * 8)
        config = g.MCConfig(position=lambda rng: np.array([next(radius), 0.0, 0.0]))
        res = g.simulate_mc(
            satellite, environment, dynamics, state, solver, config,
            n_runs=16, backend=backend, max_workers=workers,
            resultsformat=g.ResultsFormat(N=100, satellite_position=True),
        )
        assert not res.failures
        return [run.satellites["sat_000"].satellite_position for run in res]

    expected = positions(1)
    assert expected[0].shape == (41, 3)
    for alone, together in zip(expected, positions(8), strict=True):
        np.testing.assert_array_equal(together, alone)
