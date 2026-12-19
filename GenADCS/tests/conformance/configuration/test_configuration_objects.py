"""Every environment, dynamics, solver and state object is stored whole, and a new one cannot be forgotten.

Each object is written to an HDF5 file, read back, rebuilt and compared with
the original field by field (``_compare.differences``, independent of the
codec), and by what it computes (density, field, sampled indices).
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult.configuration import (
    NotStoredError,
    codecs,
    run,
    satellite_codec,
)
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat
from GenADCS.backends.shared.simulationresult.simulationresult import RESULT_FIELDS

from ._compare import differences
from .conftest import (
    EPOCH_JD,
    cartesian_state,
    environment,
    full_dynamics,
    geometry,
    keplerian_state,
    load_backend,
    module_of,
    satellite,
)
from .test_satellite_round_trip import through_hdf5

POSITION = np.array([6778137.0, 1000.0, -2000.0])
STORM_START = 2460440.5


def _weather(api):
    return api.env.SpaceWeather.from_arrays(
        STORM_START, [233.2, 223.4], [176.2, 177.1], [105.0, 271.0], estimated=[True, False])


def _models(api: SimpleNamespace) -> dict[str, list[Any]]:
    env, gravity = api.env, api.gravity
    stars = env.StarCatalogue
    edited = env.Earth()
    edited.name = "Test Earth"
    edited.gravitational_parameter *= 1.01
    edited.reference_radius += 1000.0
    return {
        "planetary_body": [
            env.Earth(),
            edited,
            env.PlanetaryBody("Mars", 4.282837e13, 3396200.0),
        ],
        "atmosphere": [
            env.NRLMSISE00(), env.NRLMSISE00(f107=223.4, f107a=177.1, ap=0.0),
            env.NRLMSISE00(space_weather=_weather(api)), env.NRLMSISE00(space_weather=_weather(api), ap=7.0),
            env.SMADAtmosphere(), env.SMADAtmosphere([100.0, 300.0, 900.0], [5e-7, 2e-11, 6e-15]),
        ],
        "magnetic_field": [env.IGRF14(), env.WMM(), env.CHAOS8(True), env.CHAOS8(False)],
        "j_gravity": [gravity.J2(), gravity.J3(), gravity.J4(), gravity.J5(), gravity.J6(),
                      gravity.JGravityModel((2, 4)),
                      gravity.JGravityModel((2, 3), np.array([1.0826e-3, -2.5e-6, -1.6e-6, -2.3e-7, 5.4e-7]))],
        "ephemeris": [env.DE421()],
        "star_catalogue": [stars.default(), stars.bright_star(4.0),
                           stars(np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]]), np.array([2.0, 3.5]), ids=[7, 9])],
    }


@pytest.mark.parametrize("target", ("python", "cpp", "rust"))
def test_every_environment_model_round_trips(api, target, tmp_path) -> None:
    other = load_backend(target)
    for role, models in _models(api).items():
        for model in models:
            entry = through_hdf5(codecs.encode_model(model, role), tmp_path)
            rebuilt = codecs.decode_model(entry, role, other.backend)
            assert type(rebuilt).__name__ == type(model).__name__
            if target == api.name:
                assert type(rebuilt) is type(model)
                assert differences(model, rebuilt, f"{role} {type(model).__name__}") == []
            if role == "atmosphere":
                for jd in (STORM_START + 0.5, STORM_START + 1.0):
                    assert rebuilt.density(POSITION, jd) == pytest.approx(model.density(POSITION, jd), rel=1e-11)
                if hasattr(model, "indices"):
                    assert tuple(rebuilt.indices(STORM_START + 1.0)) == tuple(model.indices(STORM_START + 1.0))
            if role == "j_gravity":
                assert bool(rebuilt.uses_default_coefficients) is bool(model.uses_default_coefficients)
                np.testing.assert_array_equal(rebuilt.zonal_coefficients, model.zonal_coefficients)
            if role == "star_catalogue":
                # Each backend builds a bundled catalogue from its source; a user's arrays are stored.
                compare = (np.testing.assert_array_equal if target == api.name or model.source is None
                           else lambda a, b: np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-15))
                compare(rebuilt.directions, model.directions)
                compare(rebuilt.vmag, model.vmag)


def test_storm_indices_are_not_replaced_by_the_defaults(api, tmp_path) -> None:
    """NRLMSISE-00 defaults are F10.7 = F10.7A = 150 and Ap = 4; the storm day has 223.4, 177.1 and 271."""
    model = api.env.NRLMSISE00(space_weather=_weather(api))
    entry = through_hdf5(codecs.encode_model(model, "atmosphere"), tmp_path)
    record = entry["config"]["space_weather"]
    assert record["start_jd"] == STORM_START and record["f107"].tolist() == [233.2, 223.4]
    assert record["ap"].tolist() == [105.0, 271.0] and record["estimated"].tolist() == [True, False]
    rebuilt = codecs.decode_model(entry, "atmosphere", api.backend)
    assert tuple(rebuilt.indices(STORM_START + 1.0)) == (223.4, 177.1, 271.0)
    assert tuple(rebuilt.indices(STORM_START + 0.5)) == (233.2, 176.2, 105.0)
    np.testing.assert_array_equal(rebuilt.space_weather.estimated, [True, False])


@pytest.mark.parametrize("edited", (False, True))
def test_earth_replay(api: SimpleNamespace, tmp_path: Path, edited: bool) -> None:
    from GenADCS.backends.shared.simulationresult import SimulationResult

    from .conftest import assert_identical

    earth = api.env.Earth()
    if edited:
        earth.gravitational_parameter *= 1.01
        earth.reference_radius += 1000.0
    env = api.env.Environment(planetary_body=earth, magnetic_field=api.env.IGRF14())
    solver = api.solver.Solver(
        orbital=api.solver.OrbitalSolver(api.propagation.KeplerianOrbitalPropagator(0.5)),
        attitude=api.solver.AttitudeSolver(api.propagation.RK4AttitudePropagator(0.5)),
        tf=3.0,
        progress=False,
    )
    run = api.simulate(
        satellite(api, sensors=False),
        env,
        api.config.DynamicsConfig(forces=[], torques=[]),
        cartesian_state(api),
        solver,
        backend=api.backend,
        resultsformat=api.ResultsFormat(satellite_position=True, satellite_velocity=True),
    )
    loaded = SimulationResult.load(run.save(tmp_path / "earth.h5"))
    if not edited and api.name == "python":
        # Existing files store an unmodified Earth with no constructor arguments.
        assert loaded.configuration is not None
        assert loaded.configuration["environment"]["planetary_body"]["config"] == {}
    for result in (run, loaded):
        body = result.to_inputs()["environment"].planetary_body
        assert body.gravitational_parameter == earth.gravitational_parameter
        assert body.reference_radius == earth.reference_radius
        assert_identical(run, result.rerun())


def test_whole_environment_round_trips(api, tmp_path) -> None:
    env = api.env.Environment(
        planetary_body=api.env.Earth(), atmosphere=api.env.NRLMSISE00(space_weather=_weather(api)),
        magnetic_field=api.env.CHAOS8(False), j_gravity=api.gravity.JGravityModel((2, 3)),
        ephemeris=api.env.DE421(), star_catalogue=api.env.StarCatalogue.bright_star(4.5))
    block = through_hdf5(codecs.encode_environment(env), tmp_path)
    assert {role: (entry or {}).get("name") for role, entry in block.items()} == {
        "planetary_body": type(env.planetary_body).__name__, "atmosphere": "NRLMSISE00", "magnetic_field": "CHAOS8",
        "j_gravity": "JGravityModel", "ephemeris": "DE421", "star_catalogue": "StarCatalogue"}
    assert block["ephemeris"]["config"] == {"filepath": None}  # the packaged kernel
    assert block["j_gravity"]["config"]["uses_default_coefficients"] is True
    rebuilt = codecs.decode_environment(block, api.backend)
    assert differences(env, rebuilt, "environment") == []
    empty = codecs.decode_environment(through_hdf5(codecs.encode_environment(api.env.Environment()), tmp_path),
                                      api.backend)
    assert differences(api.env.Environment(), empty, "environment") == []


def _all_dynamics(api, env):
    d, geom = api.dynamics, geometry(api)
    noise = module_of(api, "noise")
    # The C++ backend has no GaussianWhiteNoise class of its own and takes Python's.
    white = getattr(noise, "GaussianWhiteNoise", module_of(load_backend("python"), "noise").GaussianWhiteNoise)
    base = full_dynamics(api, env)
    forces = [*base.forces, d.SentmanDragForceModel(geom, 950.0, 310.0, 0.9, 17.0),
              d.BodyFixedForceModel([1e-4, 0.0, -2e-4], [0.01, 0.0, 0.02], white(1e-6)),
              d.BodyFixedForceModel([0.0, 3e-5, 0.0])]
    torques = [*base.torques, d.SentmanDragTorqueModel(geom),
               d.ConstantTorqueModel([1e-7, -2e-7, 3e-7], noise.Noise(np.diag([1e-16, 4e-16, 9e-16]))),
               d.ConstantTorqueModel([0.0, 0.0, 1e-8])]
    return api.config.DynamicsConfig(forces=forces, torques=torques)


@pytest.mark.parametrize("target", ("python", "cpp", "rust"))
def test_every_dynamics_model_round_trips(api, target, tmp_path) -> None:
    other = load_backend(target)
    env = environment(api)
    dynamics = _all_dynamics(api, env)
    block = through_hdf5(codecs.encode_dynamics(dynamics, env), tmp_path)
    assert block["forces"][1]["config"]["areas"].tobytes() == np.asarray(dynamics.forces[1].areas).tobytes()
    other_env = codecs.decode_environment(through_hdf5(codecs.encode_environment(env), tmp_path), other.backend)
    rebuilt = codecs.decode_dynamics(block, other_env, other.backend)
    names = [type(m).__name__ for m in (*dynamics.forces, *dynamics.torques)]
    assert [type(m).__name__ for m in (*rebuilt.forces, *rebuilt.torques)] == names
    assert len(set(names)) == 12
    if target == api.name:
        for original, model in zip((*dynamics.forces, *dynamics.torques), (*rebuilt.forces, *rebuilt.torques)):
            if type(original).__name__ == "LunisolarForceModel":
                assert model.ephemeris is other_env.ephemeris  # shared, as in the original
                continue
            assert differences(original, model, type(original).__name__) == []


def _solvers(api, dynamics):
    p, s = api.propagation, api.solver
    return [
        s.CoupledSolver(p.CoupledRK4Propagator(0.25), tf=12.5, progress=False, progress_chunk_steps=7),
        s.Solver(dynamics=dynamics, coupled=s.CoupledSolver(
            p.CoupledDOP853Propagator(60.0, rtol=1e-11, atol=np.linspace(1e-12, 1e-9, 16), max_step=np.inf,
                                      min_step=1e-5), tf=120.0, progress=False)),
        s.Solver(dynamics=dynamics, coupled=s.CoupledSolver(
            p.CoupledDOP853Propagator(60.0, rtol=1e-9, atol=1e-10), tf=60.0)),
        s.Solver(dynamics=dynamics, orbital=s.OrbitalSolver(p.KeplerianOrbitalPropagator(0.5)),
                 attitude=s.AttitudeSolver(p.RK4AttitudePropagator(0.5)), tf=3.0, progress=False,
                 ignore_thruster_force=True),
        s.Solver(dynamics=dynamics, orbital=s.OrbitalSolver(p.KeplerianOrbitalPropagator(1.0)),
                 attitude=s.AttitudeSolver(p.ReferenceAttitudePropagator(1.0, "sun")), tf=3.0),
    ]


def test_split_solver_rejects_rk45_placeholder() -> None:
    from .conftest import split_run

    api = load_backend("python")
    sat, env, dyn, state, solver, results = split_run(api)
    solver.attitude.propagator = api.propagation.AdaptiveRK45AttitudePropagator(0.5)
    with pytest.raises(TypeError, match="RK4 or reference attitude propagator"):
        api.simulate(sat, env, dyn, state, solver, backend=api.backend, resultsformat=results)


def test_every_solver_round_trips(api, tmp_path) -> None:
    env = environment(api)
    dynamics = api.config.DynamicsConfig(torques=[api.dynamics.StaticGravityGradientModel(geometry(api))])
    for solver in _solvers(api, dynamics):
        entry = through_hdf5(codecs.encode_solver(solver, env), tmp_path)
        rebuilt = codecs.decode_solver(entry, env, api.backend)
        assert type(rebuilt) is type(solver)
        assert differences(solver, rebuilt, "solver") == []


def test_python_only_propagators_round_trip_and_are_refused_elsewhere(tmp_path) -> None:
    api = load_backend("python")
    p = api.propagation
    tle = ("1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927",
           "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537")
    for propagator in (p.AdaptiveRK45AttitudePropagator(0.5, 1e-9, 1e-11), p.SGP4OrbitalPropagator(1.0, tle),
                       p.SGP4OrbitalPropagator(1.0, bstar=2e-4, fit_iterations=12, fit_tol_m=5.0)):
        entry = through_hdf5(codecs.encode_propagator(propagator), tmp_path)
        rebuilt = codecs.decode_propagator(entry, "Python")
        assert type(rebuilt) is type(propagator)
        assert codecs.canonical(codecs.encode_propagator(rebuilt)) == codecs.canonical(entry)
        for name in ("dt", "tle", "fit_iterations", "fit_tol_m", "rtol", "atol"):
            assert getattr(rebuilt, name, None) == getattr(propagator, name, None), name
    entry = codecs.encode_propagator(p.AdaptiveRK45AttitudePropagator(0.5, 1e-9, 1e-11))
    for target in ("C", "Rust"):
        with pytest.raises(TypeError, match="exists only in the Python backend"):
            codecs.decode_propagator(entry, target)


@pytest.mark.parametrize("target", ("python", "cpp", "rust"))
def test_initial_states_round_trip(api: SimpleNamespace, target: str, tmp_path: Path) -> None:
    other = load_backend(target)
    env = environment(api)
    other_env = codecs.decode_environment(codecs.encode_environment(env), other.backend)
    # Two 15 μs steps straddling a save advance the rounded JD by one tick.
    dt = 15e-6
    first = api.propagation.KeplerianOrbitalPropagator(dt)
    stepped = first.step(cartesian_state(api), env, api.config.DynamicsConfig())
    # The C++ Kepler wrapper returns a Python State. Restore the native
    # representation before the test's same-backend field comparisons.
    if not isinstance(stepped, api.state.State):
        stepped = api.state.State.from_python(stepped)
    for state in (cartesian_state(api), keplerian_state(api), stepped):
        block = through_hdf5(codecs.encode_state(state, env), tmp_path)
        rebuilt = codecs.decode_state(block, other_env, other.backend)
        assert rebuilt.orbit.julian_date == EPOCH_JD
        if state is stepped:
            second = other.propagation.KeplerianOrbitalPropagator(dt)
            continued = second.step(rebuilt, other_env, other.config.DynamicsConfig())
            assert continued.orbit.julian_date == EPOCH_JD + 2 * dt / 86400.0
        for name in ("position", "velocity"):
            ours = np.asarray(getattr(state.orbit, name), dtype=float)
            theirs = np.asarray(getattr(rebuilt.orbit, name), dtype=float)
            if target == api.name or block["orbit"]["keplerian_elements"] is None:
                assert theirs.tobytes() == ours.tobytes(), name
            else:
                # The elements are stored as given; each backend converts them with its own arithmetic.
                np.testing.assert_allclose(theirs, ours, rtol=1e-14, atol=0.0, err_msg=name)
        assert np.asarray(rebuilt.attitude.rates).tobytes() == np.asarray(state.attitude.rates).tobytes()
        assert (np.asarray(rebuilt.internal.wheel_momentum).tobytes()
                == np.asarray(state.internal.wheel_momentum).tobytes())
        if target == api.name:
            assert differences(state, rebuilt, "state") == []


def test_results_format_round_trips(tmp_path) -> None:
    chosen = ResultsFormat(N=3, satellite_position=True, estimated_covariance=True, obc_mode=True)
    block = through_hdf5(codecs.encode_resultsformat(chosen), tmp_path)
    assert codecs.decode_resultsformat(block) == chosen
    assert codecs.encode_resultsformat(None) is None and codecs.decode_resultsformat(None) is None
    with pytest.raises(codecs.CodecError, match="unknown ResultsFormat fields"):
        codecs.decode_resultsformat({**block, "warp_factor": True})


# --------------------------------------------------------------------------
# Guards: a new class, field or simulate() argument must get a save entry
# --------------------------------------------------------------------------

NOT_MODELS = {"Environment", "EphemerisModel", "MagneticFieldModel", "Propagator", "SeparateSolver", "UncoupledSolver",
              "SpaceWeather", "PlanetaryBody", "Earth", "StarCatalogue", "AtmosphericModel", "JGravityModel"}


def test_every_exported_model_class_has_a_codec(api) -> None:
    """A new environment, dynamics or propagator class must get a codec entry."""
    known = set(codecs._ENV_MODELS) | set(codecs._DYNAMICS_FIELDS) | set(codecs._PROPAGATORS)
    seen = set()
    for module_name in ("environment", "environment.gravity", "environment.atmosphere",
                        "environment.magnetic_field_model", "environment.ephemeris", "dynamics", "propagation"):
        module = importlib.import_module(f"GenADCS.backends.{api.name}.{module_name}")
        names = getattr(module, "__all__", None) or dir(module)
        for name in names:
            cls = getattr(module, name, None)
            if isinstance(cls, type) and not name.startswith("_") and cls.__name__ not in NOT_MODELS - known:
                seen.add(cls.__name__)
                assert cls.__name__ in known, f"{api.name}.{module_name}.{name} has no configuration codec"
    assert {"IGRF14", "NRLMSISE00", "SMADAtmosphere", "DE421", "ZonalForceModel", "SentmanDragForceModel",
            "ConstantTorqueModel", "CoupledRK4Propagator"} <= seen
    for name in known - codecs.PYTHON_ONLY if api.name != "python" else known:
        role = (codecs._ENV_MODELS[name][0] if name in codecs._ENV_MODELS
                else "dynamics" if name in codecs._DYNAMICS_FIELDS else "propagator")
        assert codecs.resolve_class(api.backend, role, name).__name__ == name


def test_every_environment_field_is_saved() -> None:
    api = load_backend("python")
    assert tuple(f.name for f in fields(api.env.Environment)) == codecs.ENVIRONMENT_ROLES


def test_every_simulate_argument_is_saved_or_blocks_replay(api) -> None:
    """Account for every argument, including models the v1 run codec cannot store."""
    saved = {
        "satellite",
        "environment",
        "dynamics",
        "state",
        "solver",
        "backend",
        "resultsformat",
        "seed",
        "onboard_inputs",
    }
    assert set(inspect.signature(api.simulate).parameters) == saved | {"model_satellite", "estimator_models"}
    assert set(inspect.signature(api.simulate_constellation).parameters) == (
        saved - {"satellite", "state"}
        | {"satellites", "states", "model_satellites", "estimator_models"}
    )
    sat, env = satellite(api), environment(api)
    block = run.encode_run(env, api.config.DynamicsConfig(), cartesian_state(api),
                           api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=1.0),
                           api.backend, None, 9)
    assert {"environment", "dynamics", "states", "solver", "backend", "resultsformat", "seed"} <= set(block)
    assert "geometry" in satellite_codec.encode_satellite(sat)


@pytest.mark.parametrize("argument", ["model_satellite", "estimator_models", "model_satellites"])
def test_unstored_models_block_replay_without_consuming_overrides(
    api: SimpleNamespace, argument: str
) -> None:
    """A model must not be silently replaced by the plant when a run is replayed."""
    fleet = argument == "model_satellites"
    from GenADCS.backends.python.hardware.state_machine import StateMachine

    class CustomModeTable(StateMachine):
        pass

    plant, model = satellite(api), satellite(api)
    model.state_machine = CustomModeTable("science")
    overrides = iter([(object(), model)])
    inputs = {
        "satellites" if fleet else "satellite": [plant] if fleet else plant,
        "states" if fleet else "state": [cartesian_state(api)] if fleet else cartesian_state(api),
        "environment": environment(api),
        "dynamics": api.config.DynamicsConfig(),
        "solver": api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=1.0),
        "backend": api.backend,
        "resultsformat": None,
        "seed": 9,
        argument: [model] if fleet else overrides if argument == "estimator_models" else model,
    }
    header, blocks = run._snapshot(inputs, constellation=fleet)
    assert header["rerunnable"] is False
    assert "model satellite" in header["reason"]
    assert "states" not in header
    assert "geometry" in blocks[0]
    if argument == "estimator_models":
        assert next(overrides)[1] is model


def test_solver_and_container_constructor_arguments_are_saved() -> None:
    """The entries below are written by hand in the codec, so a new constructor argument must be added there."""
    api = load_backend("python")

    def parameters(cls):
        return {name for name in inspect.signature(cls.__init__).parameters if name != "self"}

    assert parameters(api.solver.Solver) == {"dynamics", "orbital", "attitude", "coupled", "tf", "progress",
                                             "progress_chunk_steps", "ignore_thruster_force"}
    assert parameters(api.solver.CoupledSolver) == {"propagator", "tf", "progress", "progress_chunk_steps"}
    assert parameters(api.solver.OrbitalSolver) == {"propagator"}
    assert parameters(api.solver.AttitudeSolver) == {"propagator"}
    assert parameters(api.config.DynamicsConfig) == {"forces", "torques"}
    assert parameters(api.state.State) == {"attitude", "orbit", "internal"}
    assert parameters(api.state.AttitudeState) == {"orientation", "rates"}
    assert parameters(api.hardware.Satellite) == {"geometry", "adcs", "obc", "state_machine"}
    assert parameters(api.hardware.SatelliteGeometry) == {"mass", "inertia", "panels", "center_of_mass"}
    assert parameters(api.hardware.SatellitePanel) == {"position", "orientation", "dimensions", "eta_s", "eta_d",
                                                       "eta_a", "cd"}


def test_results_format_codec_covers_every_field() -> None:
    assert {f.name for f in fields(ResultsFormat)} == set(RESULT_FIELDS) | {"N"}
    assert set(codecs.encode_resultsformat(ResultsFormat())) == set(RESULT_FIELDS) | {"N"}


def test_a_new_attribute_without_a_save_entry_is_reported(api) -> None:
    """What a future field would look like to the codec: an attribute it does not know. Nothing is dropped silently."""
    env = environment(api)
    model = api.dynamics.StaticResidualDipoleModel(np.array([1e-3, 0.0, 0.0]))
    model.new_option = 2.0
    with pytest.raises(NotStoredError, match="new_option"):
        codecs.encode_dynamics_model(model, env)
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=1.0)
    try:
        solver.propagator.new_option = 2.0
    except AttributeError:
        pass  # a native class takes no new attribute from Python
    else:
        with pytest.raises(NotStoredError, match="new_option"):
            codecs.encode_solver(solver, env)

    python = load_backend("python")
    for cls_name, role in (("IGRF14", "magnetic_field"), ("SMADAtmosphere", "atmosphere"),
                           ("NRLMSISE00", "atmosphere"), ("DE421", "ephemeris"), ("CHAOS8", "magnetic_field"),
                           ("WMM", "magnetic_field")):
        model = getattr(python.env, cls_name)()
        model.new_option = 2.0
        with pytest.raises(NotStoredError, match="new_option"):
            codecs.encode_model(model, role)


def _entry_names(entry) -> set[str]:
    """Every key used anywhere in an entry."""
    if isinstance(entry, dict):
        return set(entry) | {name for value in entry.values() for name in _entry_names(value)}
    if isinstance(entry, list):
        return {name for value in entry for name in _entry_names(value)}
    return set()


@pytest.mark.parametrize("case", ("coupled_rk4_sensors", "coupled_dop853_disturbances", "split_keplerian"))
def test_caches_filled_by_a_run_are_not_saved_and_do_not_stop_a_rerun(api, case) -> None:
    """A run fills caches on the propagator (``_runtime``, ``_stages``, ...). They are named in RUNTIME_STATE:
    the second run of the same objects is recorded like the first and reruns bit for bit."""
    from .conftest import RUNS, assert_identical

    sat, env, dynamics, state, solver, results = RUNS[case](api)
    before = codecs.canonical(codecs.encode_solver(solver, env))
    first = api.simulate(sat, env, dynamics, state, solver, backend=api.backend, resultsformat=results, seed=2)
    assert codecs.canonical(codecs.encode_solver(solver, env)) == before
    fresh = RUNS[case](api)
    second = api.simulate(fresh[0], env, dynamics, fresh[3], solver, backend=api.backend, resultsformat=results,
                          seed=2)
    assert first.rerunnable and second.rerunnable, second.configuration.get("reason")
    assert codecs.canonical(second.configuration) == codecs.canonical(first.configuration)
    runtime_names = set().union(*codecs.RUNTIME_STATE.values()) - {"times", "data", "segments"}
    assert not runtime_names & _entry_names(second.configuration)
    assert_identical(first, second)
    assert_identical(first, second.rerun())


def test_every_attribute_after_a_run_is_saved_or_named_runtime_state() -> None:
    """After a run, each Python object holds only attributes its entry saves or RUNTIME_STATE names.

    This is where a new cache or a new setting shows up: the attribute must be given a save entry or be
    added to RUNTIME_STATE, and the reruns above then check that it is made again."""
    from .conftest import RUNS

    api = load_backend("python")
    seen = set()
    for case in RUNS:
        sat, env, dynamics, state, solver, results = RUNS[case](api)
        api.simulate(sat, env, dynamics, state, solver, backend="Python", resultsformat=results)
        coupled = getattr(solver, "coupled", solver)
        propagators = ([coupled.propagator] if coupled is not None
                       else [solver.orbital.propagator, solver.attitude.propagator])
        models = [getattr(env, role) for role in codecs.ENVIRONMENT_ROLES[1:5] if getattr(env, role) is not None]
        for obj in (*propagators, *models, *dynamics.forces, *dynamics.torques):
            name = type(obj).__name__
            saved = (codecs._PROPAGATORS[name][2] if name in codecs._PROPAGATORS
                     else codecs._ENV_KNOWN[name] if name in codecs._ENV_KNOWN
                     else set(codecs._DYNAMICS_FIELDS[name]) | {"ephemeris"})
            unknown = set(vars(obj)) - set(saved) - codecs.RUNTIME_STATE.get(name, frozenset())
            assert not unknown, f"{name} holds {sorted(unknown)}: save them or name them in RUNTIME_STATE"
            # Nothing is listed that the class does not have (a stale entry would hide a later attribute).
            stale = codecs.RUNTIME_STATE.get(name, frozenset()) - set(vars(obj))
            assert not stale - {"_native"}, (name, stale)  # _native exists on the C++ and Rust wrappers only
            seen.add(name)
    assert {"CoupledRK4Propagator", "CoupledDOP853Propagator", "KeplerianOrbitalPropagator", "IGRF14", "DE421",
            "NRLMSISE00", "LunisolarForceModel", "ZonalForceModel"} <= seen


def test_an_unlisted_private_attribute_is_not_taken_for_a_cache() -> None:
    """Runtime state is named class by class; a leading underscore alone does not exempt an attribute."""
    api = load_backend("python")
    propagator = api.propagation.CoupledRK4Propagator(0.5)
    codecs.encode_propagator(propagator)
    propagator._step_limit = 3
    with pytest.raises(NotStoredError, match="_step_limit"):
        codecs.encode_propagator(propagator)
    solver = api.solver.CoupledSolver(propagator, tf=1.0, progress=False)
    sat, env = satellite(api, sensors=False), api.env.Environment(magnetic_field=api.env.IGRF14())
    result = api.simulate(sat, env, api.config.DynamicsConfig(), cartesian_state(api), solver, backend="Python")
    assert not result.rerunnable and "_step_limit" in result.configuration["reason"]


def test_every_environment_model_lists_its_attributes() -> None:
    assert {name for name, spec in codecs._ENV_MODELS.items()
            if name not in ("Earth", "PlanetaryBody", "AtmosphericModel")} == set(codecs._ENV_KNOWN)


def test_hardware_fields_follow_the_class_definition() -> None:
    """A new dataclass field of a hardware class is saved without a codec change: the fields are read from the class."""
    python = load_backend("python")
    hw = python.hardware
    for cls in (hw.ReactionWheel, hw.Magnetorquer, hw.ADCSMode, hw.ADCSStateMachine, hw.QuaternionPD,
                python.sensors.Gyroscope, python.sensors.AutonomousStarTracker):
        expected = (tuple(f.name for f in fields(cls) if f.init) if hasattr(cls, "__dataclass_fields__")
                    else tuple(name for name in inspect.signature(cls.__init__).parameters if name != "self"))
        assert satellite_codec._reference_fields(cls.__name__) == expected, cls.__name__


def test_every_python_hardware_class_resolves_to_its_constructor_fields() -> None:
    """The satellite codec reads a class's fields from its constructor; every exported class must resolve."""
    python = load_backend("python")
    missing = []
    for name in dir(python.hardware):
        cls = getattr(python.hardware, name)
        if (not isinstance(cls, type) or name.startswith("_") or not cls.__module__.startswith("GenADCS.")
                or name in ("Satellite", "SatelliteGeometry", "SatellitePanel", "ADCSSubsystem")):
            continue
        if satellite_codec.resolve("Python", name) is None:
            missing.append(name)
    assert missing == []
