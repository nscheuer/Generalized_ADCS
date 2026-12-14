"""Every environment, dynamics, solver and state object is stored whole, and a new one cannot be forgotten.

Each object is written to an HDF5 file, read back, rebuilt and compared with
the original field by field (``_compare.differences``, independent of the
codec), and by what it computes (density, field, sampled indices).
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import fields

import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult.configuration import NotStoredError, codecs, run, satellite_codec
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
    rich_satellite,
    satellite,
)
from .test_satellite_round_trip import through_hdf5

POSITION = np.array([6778137.0, 1000.0, -2000.0])
STORM_START = 2460440.5


def _weather(api):
    return api.env.SpaceWeather.from_arrays(
        STORM_START, [233.2, 223.4], [176.2, 177.1], [105.0, 271.0], estimated=[True, False])


def _models(api) -> dict[str, list]:
    env, gravity = api.env, api.gravity
    stars = env.StarCatalogue
    return {
        "planetary_body": [env.Earth(), env.PlanetaryBody("Mars", 4.282837e13, 3396200.0)],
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
def test_initial_states_round_trip(api, target, tmp_path) -> None:
    other = load_backend(target)
    env = environment(api)
    other_env = codecs.decode_environment(codecs.encode_environment(env), other.backend)
    for state in (cartesian_state(api), keplerian_state(api)):
        block = through_hdf5(codecs.encode_state(state, env), tmp_path)
        rebuilt = codecs.decode_state(block, other_env, other.backend)
        assert rebuilt.orbit.julian_date == EPOCH_JD
        for name in ("position", "velocity"):
            assert (np.asarray(getattr(rebuilt.orbit, name), dtype=float).tobytes()
                    == np.asarray(getattr(state.orbit, name), dtype=float).tobytes()), name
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


def test_every_simulate_argument_is_saved(api) -> None:
    """A new argument of simulate() or simulate_constellation() must be added to the saved configuration."""
    saved = {"satellite", "environment", "dynamics", "state", "solver", "backend", "resultsformat", "seed"}
    assert set(inspect.signature(api.simulate).parameters) == saved
    assert set(inspect.signature(api.simulate_constellation).parameters) == (
        saved - {"satellite", "state"} | {"satellites", "states"})
    sat, env = satellite(api), environment(api)
    block = run.encode_run(env, api.config.DynamicsConfig(), cartesian_state(api),
                           api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=1.0),
                           api.backend, None, 9)
    assert {"environment", "dynamics", "states", "solver", "backend", "resultsformat", "seed"} <= set(block)
    assert "geometry" in satellite_codec.encode_satellite(sat)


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
