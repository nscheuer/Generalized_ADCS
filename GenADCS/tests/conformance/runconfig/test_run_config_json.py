"""The run-config JSON on every backend, against hand-written documents.

The expected documents below are written out by hand from the constructor
arguments (and, for panel models, from the panel geometry by hand), so they
do not come from the codec under test or from another backend.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import fields

import numpy as np
import pytest

from GenADCS.backends.shared.runconfig import RunConfig, codecs, run_config
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat
from GenADCS.backends.shared.simulationresult.simulationresult import RESULT_FIELDS

from .conftest import EPOCH_JD, X0, cartesian_state, keplerian_state, load_backend, satellite

MU, RADIUS, J2 = 3.986004418e14, 6378137.0, 0.00108262668


def builtin(_type, **config):
    return {"kind": "builtin", "name": _type, "config": config}


def _environment(api):
    return api.env.Environment(planetary_body=api.env.PlanetaryBody("Earth", MU, RADIUS),
                               atmosphere=api.env.NRLMSISE00(), magnetic_field=api.env.CHAOS8(False),
                               j_gravity=api.gravity.JGravityModel((2, 3), np.array([1e-3, -2e-6, 7.0, 8.0, 9.0])),
                               ephemeris=api.env.DE421())


ENVIRONMENT = {
    "planetary_body": builtin("PlanetaryBody", name="Earth", gravitational_parameter=MU, reference_radius=RADIUS),
    "atmosphere": builtin("NRLMSISE00"),
    "magnetic_field": builtin("CHAOS8", include_static=False),
    "j_gravity": builtin("JGravityModel", degrees=[2, 3], zonal_coefficients=[1e-3, -2e-6, 0.0, 0.0, 0.0]),
    "ephemeris": builtin("DE421", filepath=None),
}


def _one_panel_geometry(api):
    # One 0.1 m x 0.2 m panel with roll = pitch = yaw = 0, so its normal is +Z,
    # centred at (0.05, 0, 0.1) with the centre of mass at (0.01, 0, 0).
    panel = api.hardware.SatellitePanel((0.05, 0.0, 0.1), (0.0, 0.0, 0.0), (0.1, 0.2), 0.25, 0.25, 0.5, 2.1)
    return api.hardware.SatelliteGeometry(4.0, np.diag([0.031, 0.029, 0.011]), [panel], [0.01, 0.0, 0.0])


# Normal +Z; arm = panel centre - centre of mass; area = width * height.
PANEL = {"normals_b": [[0.0, 0.0, 1.0]], "arms_b": [[0.05 - 0.01, 0.0, 0.1]], "areas": [0.1 * 0.2]}
DYNAMICS = {
    "forces": [
        builtin("ZonalForceModel", mass=4.0, gravitational_parameter=MU, reference_radius=RADIUS, degrees=[3],
                zonal_coefficients=[0.0, -2e-6, 0.0, 0.0, 0.0]),
        builtin("ProjectedAreaDragForceModel", **PANEL, drag_coefficients=[2.1]),
        builtin("LunisolarForceModel", mass=4.0, ephemeris="environment"),
    ],
    "torques": [
        builtin("StaticGravityGradientModel", inertia_b=[[0.031, 0.0, 0.0], [0.0, 0.029, 0.0], [0.0, 0.0, 0.011]]),
        builtin("ProjectedAreaSRPTorqueModel", **PANEL, optical_coefficients=[[0.25, 0.25, 0.5]]),
        builtin("StaticResidualDipoleModel", dipole_b=[0.001, -0.002, -0.0]),
    ],
}


def _dynamics(api, env):
    geom, d = _one_panel_geometry(api), api.dynamics
    return api.config.DynamicsConfig(
        forces=[d.ZonalForceModel(geom, env, degrees=(3,)), d.ProjectedAreaDragForceModel(geom),
                d.LunisolarForceModel(geom, env.ephemeris)],
        torques=[d.StaticGravityGradientModel(geom), d.ProjectedAreaSRPTorqueModel(geom),
                 d.StaticResidualDipoleModel(np.array([1e-3, -2e-3, -0.0]))],
    )


def _solvers(api, dynamics):
    p, s = api.propagation, api.solver
    return {
        "rk4": (s.Solver(dynamics=dynamics, coupled=s.CoupledSolver(p.CoupledRK4Propagator(0.25), tf=2.0)),
                builtin("Solver", dynamics=DYNAMICS, coupled={
                    "propagator": builtin("CoupledRK4Propagator", dt=0.25), "tf": 2.0, "progress": True,
                    "progress_chunk_steps": 500}, orbital=None, attitude=None, tf=None,
                    ignore_thruster_force=False, progress=True, progress_chunk_steps=500)),
        "dop853_scalar_atol": (
            s.CoupledSolver(p.CoupledDOP853Propagator(1.0, rtol=1e-10, atol=1e-11, max_step=0.75), tf=3.0,
                            progress=False, progress_chunk_steps=7),
            builtin("CoupledSolver", propagator=builtin("CoupledDOP853Propagator", dt=1.0, rtol=1e-10, atol=1e-11,
                                                         max_step=0.75, min_step=1e-6),
                    tf=3.0, progress=False, progress_chunk_steps=7)),
        "dop853_vector_atol": (
            s.CoupledSolver(p.CoupledDOP853Propagator(0.5, atol=np.arange(1.0, 14.0) * 1e-12), tf=1.0),
            builtin("CoupledSolver", propagator=builtin(
                "CoupledDOP853Propagator", dt=0.5, rtol=1e-9, atol=[k * 1e-12 for k in range(1, 14)],
                max_step=float("inf"), min_step=1e-6), tf=1.0, progress=True, progress_chunk_steps=500)),
        "split_keplerian_rk4": (
            s.Solver(dynamics=dynamics, orbital=s.OrbitalSolver(p.KeplerianOrbitalPropagator(0.5)),
                     attitude=s.AttitudeSolver(p.RK4AttitudePropagator(0.5)), tf=4.0),
            builtin("Solver", dynamics=DYNAMICS, coupled=None,
                    orbital=builtin("KeplerianOrbitalPropagator", dt=0.5),
                    attitude=builtin("RK4AttitudePropagator", dt=0.5), tf=4.0,
                    ignore_thruster_force=False, progress=True, progress_chunk_steps=500)),
        "split_ignore_thruster_force": (
            s.Solver(dynamics=dynamics, orbital=s.OrbitalSolver(p.KeplerianOrbitalPropagator(0.5)),
                     attitude=s.AttitudeSolver(p.RK4AttitudePropagator(0.5)), tf=4.0,
                     ignore_thruster_force=True),
            builtin("Solver", dynamics=DYNAMICS, coupled=None,
                    orbital=builtin("KeplerianOrbitalPropagator", dt=0.5),
                    attitude=builtin("RK4AttitudePropagator", dt=0.5), tf=4.0,
                    ignore_thruster_force=True, progress=True, progress_chunk_steps=500)),
        "reference_sun": (
            s.Solver(dynamics=dynamics, orbital=s.OrbitalSolver(p.KeplerianOrbitalPropagator(2.0)),
                     attitude=s.AttitudeSolver(p.ReferenceAttitudePropagator(2.0, "sun")), tf=8.0),
            builtin("Solver", dynamics=DYNAMICS, coupled=None,
                    orbital=builtin("KeplerianOrbitalPropagator", dt=2.0),
                    attitude=builtin("ReferenceAttitudePropagator", dt=2.0, mode="sun"), tf=8.0,
                    ignore_thruster_force=False, progress=True, progress_chunk_steps=500)),
    }


CARTESIAN_STATE = {
    "attitude": {"orientation": [0.96, 0.1, -0.2, 0.15], "rates": [0.01, -0.02, 0.03]},
    "orbit": {"position": [X0, 0.0, 0.0], "velocity": [0.0, 5000.0, 5612.6], "julian_date": EPOCH_JD,
              "keplerian_elements": None, "ephemeris": None},
    "internal": {"type": "InternalState", "wheel_momentum": [1e-4, 0.0, -2e-4]},
}
KEPLERIAN_STATE = {
    "attitude": {"orientation": [0.5, 0.5, 0.5, 0.5], "rates": [0.0, 0.001, -0.002]},
    "orbit": {"position": None, "velocity": None, "julian_date": EPOCH_JD,
              "keplerian_elements": [X0, 0.001, 0.9, 0.1, 0.2, 0.3], "ephemeris": None},
    "internal": {"type": "InternalState", "wheel_momentum": [0.0, 0.0, 0.0]},
}


def test_default_earth_keeps_its_compact_entry(api) -> None:
    default = api.env.Earth()
    assert codecs.encode_model(default, "planetary_body") == builtin("Earth")
    body = codecs.decode_model(builtin("Earth"), "planetary_body", api.backend)
    assert isinstance(body, api.env.Earth)
    assert body.name == default.name
    assert body.gravitational_parameter == default.gravitational_parameter
    assert body.reference_radius == default.reference_radius


@pytest.mark.parametrize("change", [
    {"name": "Test Earth"},
    {"gravitational_parameter": MU + 1.0},
    {"reference_radius": RADIUS + 1000.0},
])
def test_modified_earth_preserves_planetary_body_parameters(api, change) -> None:
    earth = api.env.Earth()
    # Check the codec independently of changes to the default Earth model.
    expected = {"name": earth.name, "gravitational_parameter": earth.gravitational_parameter,
                "reference_radius": earth.reference_radius, **change}
    for field, value in change.items():
        setattr(earth, field, value)
    document = api.env.Environment(planetary_body=earth).to_json()
    assert json.loads(document)["planetary_body"] == builtin("PlanetaryBody", **expected)
    restored = api.env.Environment.from_json(document).planetary_body
    for field, value in expected.items():
        assert getattr(restored, field) == value


def test_environment_document_matches_hand_written(api) -> None:
    document = json.loads(_environment(api).to_json())
    assert document == {"schema": "GenADCS.Environment", "version": 1, **ENVIRONMENT}


def test_environment_keeps_zonal_coefficient_source(api) -> None:
    body = api.env.PlanetaryBody("Test", MU, RADIUS + 1000.0)
    geometry = _one_panel_geometry(api)
    default = api.gravity.JGravityModel((2,))
    # An explicit copy has identical numbers even after degree filtering.
    supplied = api.gravity.JGravityModel((2,), default.zonal_coefficients)
    for field in (default, supplied, api.gravity.J2()):
        env = api.env.Environment(planetary_body=body, j_gravity=field)
        document = env.to_json()
        config = json.loads(document)["j_gravity"]["config"]
        uses_default = getattr(field, "uses_default_coefficients", False)
        assert config.get("uses_default_coefficients", False) is uses_default
        restored = api.env.Environment.from_json(document)
        assert getattr(restored.j_gravity, "uses_default_coefficients", False) is uses_default
        before = api.dynamics.ZonalForceModel(geometry, env, (2,))
        after = api.dynamics.ZonalForceModel(geometry, restored, (2,))
        assert after.reference_radius == before.reference_radius
        np.testing.assert_array_equal(after.zonal_coefficients, before.zonal_coefficients)


def test_dynamics_and_solver_documents_match_hand_written(api) -> None:
    env = _environment(api)
    dynamics = _dynamics(api, env)
    assert codecs.encode_dynamics(dynamics, env) == DYNAMICS
    for name, (solver, expected) in _solvers(api, dynamics).items():
        assert codecs.encode_solver(solver, env) == expected, name


def test_state_and_resultsformat_documents_match_hand_written(api) -> None:
    env = _environment(api)
    assert codecs.encode_state(cartesian_state(api), env) == CARTESIAN_STATE
    assert codecs.encode_state(keplerian_state(api), env) == KEPLERIAN_STATE
    fmt = api.ResultsFormat(N=5, satellite_position=True)
    expected = {name: name in ("satellite_attitude", "satellite_rate", "satellite_wheel_momenta",
                               "satellite_position") for name in RESULT_FIELDS}
    assert codecs.encode_resultsformat(fmt) == {"N": 5, **expected}
    assert codecs.encode_resultsformat(None) is None


def test_run_document_top_level(api) -> None:
    env = _environment(api)
    dynamics = _dynamics(api, env)
    solver, solver_entry = _solvers(api, dynamics)["split_keplerian_rk4"]
    config = RunConfig.from_objects(satellite(api, sensors=False), env, dynamics, cartesian_state(api), solver,
                                    api.backend, api.ResultsFormat(N=2), seed=2**63 + 5)
    document = json.loads(config.to_json())
    assert set(document) == {"schema", "version", "genadcs_version", "backend", "object_backend", "constellation",
                             "satellites",
                             "environment", "dynamics", "states", "solver", "resultsformat", "seed"}
    assert (document["schema"], document["version"], document["backend"]) == ("GenADCS.RunConfig", 1, api.backend)
    assert document["object_backend"] == api.backend
    assert document["constellation"] is False and document["seed"] == 2**63 + 5
    assert document["environment"] == ENVIRONMENT and document["dynamics"] == [DYNAMICS]
    assert document["states"] == [CARTESIAN_STATE] and document["solver"] == solver_entry
    assert document["resultsformat"]["N"] == 2
    assert document["satellites"][0]["geometry"]["mass"] == 4.0


def _array_bytes(value):
    return np.ascontiguousarray(np.asarray(value, dtype=np.float64)).tobytes()


@pytest.mark.parametrize("target", ("python", "cpp", "rust"))
def test_every_config_object_round_trips_exactly(api, target) -> None:
    """from_json(to_json(x)) has equal attributes, for this and every other backend."""
    env = _environment(api)
    dynamics = _dynamics(api, env)
    other = load_backend(target)
    for name, (solver, _) in _solvers(api, dynamics).items():
        for state in (cartesian_state(api), keplerian_state(api)):
            config = RunConfig.from_objects(satellite(api, sensors=False), env, dynamics, state, solver,
                                            api.backend, api.ResultsFormat(N=3, magnetic_field=True), 11)
            text = config.to_json()
            rebuilt = RunConfig.from_json(text, backend=other.backend, allow_pickle=True)
            assert rebuilt.backend == other.backend
            # Fixed point: the rebuilt objects write the same document.
            again = json.loads(rebuilt.to_json())
            original = json.loads(text)
            for key in ("environment", "dynamics", "states", "solver", "resultsformat", "seed"):
                assert again[key] == original[key], (name, key)
            # Attributes, compared as bytes.
            for role in codecs.ENVIRONMENT_ROLES[1:]:
                assert type(getattr(rebuilt.environment, role)).__name__ == type(getattr(env, role)).__name__
            for before, after in zip(dynamics.forces + dynamics.torques,
                                     rebuilt.dynamics[0].forces + rebuilt.dynamics[0].torques):
                assert type(after).__name__ == type(before).__name__
                assert type(after).__module__.startswith(f"GenADCS.backends.{target}.")
                for attr in codecs._DYNAMICS_FIELDS[type(before).__name__]:
                    assert _array_bytes(getattr(after, attr)) == _array_bytes(getattr(before, attr)), attr
            st, st0 = rebuilt.states[0], state
            assert _array_bytes(st.attitude.orientation) == _array_bytes(st0.attitude.orientation)
            assert _array_bytes(st.attitude.rates) == _array_bytes(st0.attitude.rates)
            assert _array_bytes(st.internal.wheel_momentum) == _array_bytes(st0.internal.wheel_momentum)
            assert st.orbit.julian_date == st0.orbit.julian_date
            assert rebuilt.resultsformat == ResultsFormat(N=3, magnetic_field=True)
            assert rebuilt.seed == 11


def _document(api):
    env = _environment(api)
    dynamics = _dynamics(api, env)
    solver, _ = _solvers(api, dynamics)["rk4"]
    return json.loads(RunConfig.from_objects(satellite(api, sensors=False), env, dynamics, cartesian_state(api),
                                             solver, api.backend).to_json())


def test_versions_and_schema_are_checked(api) -> None:
    document = _document(api)
    for version in (2, 0, None):
        bad = dict(document, version=version)
        with pytest.raises(ValueError, match=rf"Unsupported GenADCS.RunConfig JSON version {version!r}; "
                                             "this GenADCS reads version 1"):
            RunConfig.from_json(json.dumps(bad), allow_pickle=True)
    missing = {k: v for k, v in document.items() if k != "version"}
    with pytest.raises(ValueError, match="Unsupported GenADCS.RunConfig JSON version None"):
        RunConfig.from_json(json.dumps(missing), allow_pickle=True)
    with pytest.raises(ValueError, match="not a GenADCS.RunConfig JSON document"):
        RunConfig.from_json(json.dumps(dict(document, schema="GenADCS.Other")), allow_pickle=True)
    env_text = json.dumps({"schema": "GenADCS.Environment", "version": 2, **ENVIRONMENT})
    with pytest.raises(ValueError, match="Unsupported Environment JSON version 2"):
        api.env.Environment.from_json(env_text)


def test_unknown_types_and_pickles_are_refused(api) -> None:
    document = _document(api)
    document["dynamics"][0]["torques"][0]["name"] = "WarpDriveTorqueModel"
    with pytest.raises(ValueError, match=f"unknown dynamics type 'WarpDriveTorqueModel' for the {api.backend}"):
        RunConfig.from_json(json.dumps(document), allow_pickle=True)
    plain = _document(api)
    if any(run_config._has_pickles(s) for s in plain["satellites"]):
        with pytest.raises(ValueError, match="allow_pickle=True"):
            RunConfig.from_json(json.dumps(plain))
    else:  # the Rust satellite block is plain JSON already
        assert RunConfig.from_json(json.dumps(plain)).backend == api.backend
    env_doc = {"schema": "GenADCS.Environment", "version": 1, **ENVIRONMENT,
               "magnetic_field": builtin("IGRF13")}
    with pytest.raises(ValueError, match="unknown magnetic_field type 'IGRF13'"):
        api.env.Environment.from_json(json.dumps(env_doc))


@pytest.mark.parametrize("target", ("C", "Rust"))
def test_python_only_types_raise_type_error_for_native_backends(target) -> None:
    py = load_backend("python")
    solvers = [
        py.solver.Solver(orbital=py.solver.OrbitalSolver(py.propagation.KeplerianOrbitalPropagator(1.0)),
                         attitude=py.solver.AttitudeSolver(py.propagation.AdaptiveRK45AttitudePropagator(1.0)),
                         tf=2.0),
    ]
    native = load_backend("cpp" if target == "C" else "rust")
    sgp4 = py.solver.Solver(
        orbital=py.solver.OrbitalSolver(py.propagation.SGP4OrbitalPropagator(1.0)),
        attitude=py.solver.AttitudeSolver(py.propagation.RK4AttitudePropagator(1.0)), tf=2.0,
    )
    if hasattr(native.propagation, "SGP4OrbitalPropagator"):
        env = py.env.Environment()
        entry = codecs.encode_solver(sgp4, env)
        assert codecs.decode_solver(entry, env, target) is not None
    else:
        solvers.append(sgp4)
    for solver in solvers:
        env = py.env.Environment()
        entry = codecs.encode_solver(solver, env)
        assert codecs.decode_solver(entry, env, "Python") is not None
        with pytest.raises(TypeError, match=f"exists only in the Python backend and cannot be loaded for the {target}"):
            codecs.decode_solver(entry, env, target)


def test_sgp4_fit_replays_constructor_options_and_legacy_documents(api) -> None:
    cls = getattr(api.propagation, "SGP4OrbitalPropagator", None)
    if cls is None:
        with pytest.raises(TypeError, match="exists only in the Python backend"):
            codecs.decode_propagator(builtin("SGP4OrbitalPropagator", dt=1.0, tle=None), api.backend)
        return
    legacy = builtin("SGP4OrbitalPropagator", dt=1.0, tle=None)
    original = codecs.decode_propagator(legacy, api.backend)
    assert codecs.encode_propagator(original) == legacy
    if not hasattr(original, "fit_iterations"):
        return  # The original Python placeholder accepts only dt and tle.
    for bstar in (None, 0.0, 1e-4):
        model = cls(1.0, bstar=bstar, fit_iterations=15, fit_tol_m=25.0)
        expected = builtin("SGP4OrbitalPropagator", dt=1.0, tle=None, fit_iterations=15, fit_tol_m=25.0)
        if bstar is not None:
            expected["config"]["bstar"] = bstar
        model.bind(cartesian_state(api).orbit, 1e-3)
        assert model.tle is not None
        assert codecs.encode_propagator(model) == expected
        restored = codecs.decode_propagator(expected, api.backend)
        assert restored.tle is None and restored.bstar == bstar


def test_sgp4_state_retains_sub_tick_time(api) -> None:
    state = cartesian_state(api)
    env = api.env.Environment()
    previous = codecs.encode_state(state, env)
    assert "sgp4_remainder_s" not in previous["orbit"]
    if not hasattr(state.orbit, "_sgp4_epoch"):
        previous["orbit"]["sgp4_remainder_s"] = 1e-5
        with pytest.raises(ValueError, match="cannot retain the SGP4 epoch remainder"):
            codecs.decode_state(previous, env, api.backend)
        return
    orbit = state.orbit
    orbit._sgp4_epoch = (orbit.julian_date, 1e-5)
    state = api.state.State(state.attitude, orbit, state.internal)
    doc = codecs.encode_state(state, env)
    assert doc["orbit"]["sgp4_remainder_s"] == 1e-5
    restored = codecs.decode_state(json.loads(json.dumps(doc)), env, api.backend)
    assert restored.orbit._sgp4_epoch == (orbit.julian_date, 1e-5)
    doc["orbit"]["sgp4_remainder_s"] = 1.0
    with pytest.raises(ValueError, match="SGP4 epoch remainder"):
        codecs.decode_state(doc, env, api.backend)


class _Exponential:
    """A custom atmosphere that describes itself, as in 0.2.2."""

    def __init__(self, scale_height):
        self.scale_height = scale_height

    def to_json_config(self):
        return {"scale_height": self.scale_height}

    @classmethod
    def from_json_config(cls, config):
        return cls(config["scale_height"])


def test_custom_models_need_explicit_opt_in() -> None:
    py = load_backend("python")
    text = py.env.Environment(atmosphere=_Exponential(8500.0)).to_json()
    entry = json.loads(text)["atmosphere"]
    assert entry == {"kind": "custom", "class": f"{__name__}:_Exponential", "config": {"scale_height": 8500.0}}
    with pytest.raises(ValueError, match="allow_custom=True"):
        py.env.Environment.from_json(text)
    assert py.env.Environment.from_json(text, allow_custom=True).atmosphere.scale_height == 8500.0
    for name in ("cpp", "rust"):
        with pytest.raises(TypeError, match="only be loaded for the Python backend"):
            load_backend(name).env.Environment.from_json(text, allow_custom=True)
    with pytest.raises(TypeError, match="has no run-config codec"):
        py.env.Environment(atmosphere=object()).to_json()


NOT_MODELS = {"Environment", "EphemerisModel", "MagneticFieldModel", "Propagator", "SeparateSolver",
              "UncoupledSolver"}


def test_every_exported_model_class_has_a_codec(api) -> None:
    """A new environment, dynamics or propagator class must get a codec entry."""
    known = set(codecs._ENV_MODELS) | set(codecs._DYNAMICS_FIELDS) | set(codecs._PROPAGATORS)
    for module_name in ("environment", "environment.gravity", "environment.atmosphere", "dynamics", "propagation"):
        module = importlib.import_module(f"GenADCS.backends.{api.name}.{module_name}")
        names = getattr(module, "__all__", None) or dir(module)
        for name in names:
            cls = getattr(module, name, None)
            if isinstance(cls, type) and not name.startswith("_") and cls.__name__ not in NOT_MODELS:
                assert cls.__name__ in known, f"{api.name}.{module_name}.{name} has no run-config codec"
    for name in known - codecs.PYTHON_ONLY if api.name != "python" else known:
        role = (codecs._ENV_MODELS[name][0] if name in codecs._ENV_MODELS
                else "dynamics" if name in codecs._DYNAMICS_FIELDS else "propagator")
        assert codecs.resolve_class(api.backend, role, name).__name__ == name


def test_results_format_codec_covers_every_field() -> None:
    assert {f.name for f in fields(ResultsFormat)} == set(RESULT_FIELDS) | {"N"}
