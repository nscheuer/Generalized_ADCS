"""JSON codecs for the objects that configure one ``simulate()`` call.

Every model is written as ``{"kind": "builtin", "name": <class name>,
"config": {...}}``, the entry format of GenADCS 0.2.2's
``Environment.to_json``. The class name and its readable attributes are the
same in the Python, C++ and Rust backends, so one document describes the
objects of any backend and :func:`decode` rebuilds them for the one asked.

Floats are written by :mod:`json` with ``repr``, which reads back to the same
IEEE-754 double (``-0.0`` included). Nonfinite limits use a tagged binary64
value so that standard JSON readers can parse them. After decoding, every object is
encoded again and must give the same entry, so a model that cannot be rebuilt
exactly raises instead of drifting silently.
"""

from __future__ import annotations

import importlib
import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.split_solver import ignore_thruster_force

__all__ = ["environment_from_json", "environment_to_json"]

ENVIRONMENT_SCHEMA = "GenADCS.Environment"
ENVIRONMENT_VERSION = 1

_PACKAGES = {"Python": "python", "C": "cpp", "Rust": "rust"}

# Modules searched, in order, for a class name of each role.
_ROLE_MODULES = {
    "planetary_body": ("environment", "environment.planetary_body"),
    "atmosphere": ("environment", "environment.atmosphere"),
    "magnetic_field": ("environment", "environment.magnetic_field_model"),
    "j_gravity": ("environment", "environment.gravity"),
    "ephemeris": ("environment", "environment.ephemeris"),
    "dynamics": ("dynamics",),
    "propagator": ("propagation",),
    "solver": ("solver",),
    "state": ("state",),
    "config": ("config",),
    "environment": ("environment",),
}

# Types that may only be installed on Python. resolve_class checks the target first.
PYTHON_ONLY = frozenset({"AdaptiveRK45AttitudePropagator", "SGP4OrbitalPropagator"})

_REFERENCE_MODES = {0: "nadir", 1: "along-track", 2: "sun"}


class CodecError(ValueError):
    """A document entry that this GenADCS cannot read."""


# --------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------

def _json_float(value: float) -> float | dict[str, str]:
    """Store nonfinite numbers by IEEE-754 bits, including the NaN payload."""
    if math.isfinite(value):
        return value
    return {"float64": struct.pack(">d", value).hex()}


def _read_float(value) -> float:
    """Read a numeric field including older files with bare Infinity."""
    if not isinstance(value, dict):
        return float(value)
    try:
        if set(value) == {"float64"}:
            number, = struct.unpack(">d", bytes.fromhex(value["float64"]))
            if not math.isfinite(number):
                return number
    except (ValueError, TypeError, struct.error):
        pass
    raise CodecError("invalid nonfinite float64 tag")


def _float(value) -> float:
    return float(value)


def _floats(value) -> list:
    return np.asarray(value, dtype=np.float64).tolist()


def _array(value, columns: int | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if columns is not None and array.size == 0:
        array = array.reshape(0, columns)
    return np.ascontiguousarray(array)


def canonical(document) -> str:
    """Return the JSON text used to compare two entries exactly."""
    return json.dumps(document, sort_keys=True)


def resolve_class(backend: str, role: str, name: str):
    """Return the backend class ``name`` for ``role`` or raise a clear error."""
    backend = normalize_backend(backend)
    for module_name in _ROLE_MODULES[role]:
        module = importlib.import_module(f"GenADCS.backends.{_PACKAGES[backend]}.{module_name}")
        try:
            cls = getattr(module, name)
        except AttributeError:
            continue
        if isinstance(cls, type):
            return cls
    if name in PYTHON_ONLY and backend != "Python":
        raise TypeError(f"{name} exists only in the Python backend and cannot be loaded for the {backend} backend")
    raise CodecError(f"unknown {role} type {name!r} for the {backend} backend")


def _attributes(obj) -> set[str]:
    try:
        return set(vars(obj))
    except TypeError:
        return set()


def _check_known(obj, known: set[str]) -> None:
    unknown = sorted(_attributes(obj) - known)
    if unknown:
        raise TypeError(
            f"{type(obj).__name__} has attributes {unknown} that the run-config codec does not save; "
            "add them to GenADCS.backends.shared.runconfig.codecs"
        )


def _entry(name: str, config: dict) -> dict:
    return {"kind": "builtin", "name": name, "config": config}


def _custom_entry(obj, role: str) -> dict:
    cls = type(obj)
    to_config = getattr(obj, "to_json_config", None)
    from_config = getattr(cls, "from_json_config", None)
    if not callable(to_config) or not callable(from_config) or "<locals>" in cls.__qualname__:
        raise TypeError(
            f"{role} model {cls.__module__}.{cls.__qualname__} has no run-config codec; a custom model must "
            "implement to_json_config() and an importable classmethod from_json_config(config)"
        )
    config = to_config()
    try:
        json.dumps(config, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{role} to_json_config() must return JSON-serializable data") from exc
    return {"kind": "custom", "class": f"{cls.__module__}:{cls.__qualname__}", "config": config}


def _custom_object(entry: dict, backend: str, allow_custom: bool):
    if not allow_custom:
        raise CodecError(
            f"custom model {entry.get('class')!r}: loading it imports and runs that class; "
            "pass allow_custom=True only for files you trust"
        )
    if backend != "Python":
        raise TypeError("custom models can only be loaded for the Python backend")
    module_name, qualname = entry["class"].split(":", 1)
    target = importlib.import_module(module_name)
    for part in qualname.split("."):
        target = getattr(target, part)
    factory = getattr(target, "from_json_config", None)
    if not callable(factory):
        raise TypeError(f"custom model {entry['class']} must implement from_json_config(config)")
    return factory(entry["config"])


# --------------------------------------------------------------------------
# Environment models
# --------------------------------------------------------------------------

def _packaged_de421() -> Path:
    return Path(__file__).resolve().parents[3] / "kernels/environment/ephemeris/de421/de421.bsp"


_DE421_FINGERPRINTS: dict[type, tuple] = {}


def _de421_fingerprint(model) -> tuple:
    data = np.ascontiguousarray(model._data, dtype=np.float64)
    return (np.asarray(model._segments).tolist(), np.asarray(model._times).tolist(),
            data.size, zlib.crc32(data.tobytes()))


def _encode_de421(model) -> dict:
    filepath = getattr(model, "filepath", None)
    if filepath is not None:
        path = Path(filepath).expanduser().resolve()
        return {"filepath": None if path == _packaged_de421() else str(path)}
    cls = type(model)
    if cls not in _DE421_FINGERPRINTS:
        _DE421_FINGERPRINTS[cls] = _de421_fingerprint(cls())
    if _de421_fingerprint(model) != _DE421_FINGERPRINTS[cls]:
        raise TypeError(
            "this DE421 was loaded from a custom file and this backend does not keep its path; "
            "only the packaged DE421 kernel can be saved in a run config here"
        )
    return {"filepath": None}


def _decode_de421(cls, config):
    return cls() if config.get("filepath") is None else cls(config["filepath"])


def _encode_j(model) -> dict:
    config = {"degrees": [int(d) for d in model.degrees],
              "zonal_coefficients": _floats(model.zonal_coefficients)}
    # An explicit array can have the same values but a different reference
    # radius. Keep the numbers too so decode_model can verify the defaults.
    if getattr(model, "uses_default_coefficients", False):
        config["uses_default_coefficients"] = True
    return config


def _decode_j(cls, config, backend):
    if cls.__name__ == "JGravityModel" or backend == "Python":
        degrees = tuple(config["degrees"])
        if config.get("uses_default_coefficients") is True:
            return cls(degrees)
        return cls(degrees, _array(config["zonal_coefficients"]))
    return cls()


def _encode_nrlmsise00(model) -> dict:
    """Keep pinned indices and the complete record, including estimated days."""
    config = {}
    for name in ("f107", "f107a", "ap"):
        value = getattr(model, name, None)
        if value is not None:
            config[name] = float(value)
    record = getattr(model, "space_weather", None)
    if record is not None:
        config["space_weather"] = {
            "start_jd": float(record.start_jd),
            "f107": _floats(record.f107),
            "f107a": _floats(record.f107a),
            "ap": _floats(record.ap),
            "estimated": np.asarray(record.estimated, dtype=bool).tolist(),
        }
    return config


def _decode_nrlmsise00(cls, config, backend):
    kwargs = {key: config[key] for key in ("f107", "f107a", "ap") if key in config}
    if "space_weather" in config:
        record = config["space_weather"]
        weather = resolve_class(backend, "atmosphere", "SpaceWeather")
        kwargs["space_weather"] = weather.from_arrays(
            record["start_jd"], _array(record["f107"]), _array(record["f107a"]),
            _array(record["ap"]), np.asarray(record["estimated"], dtype=bool),
        )
    return cls(**kwargs)


_ENV_MODELS: dict[str, tuple[str, Any, Any]] = {
    "Earth": ("planetary_body", lambda m: {}, lambda cls, c, b: cls()),
    "PlanetaryBody": (
        "planetary_body",
        lambda m: {"name": str(m.name), "gravitational_parameter": _float(m.gravitational_parameter),
                   "reference_radius": _float(m.reference_radius)},
        lambda cls, c, b: cls(c["name"], c["gravitational_parameter"], c["reference_radius"]),
    ),
    "AtmosphericModel": ("atmosphere", lambda m: {}, lambda cls, c, b: cls()),
    "NRLMSISE00": ("atmosphere", _encode_nrlmsise00, _decode_nrlmsise00),
    "IGRF14": ("magnetic_field", lambda m: {}, lambda cls, c, b: cls()),
    "WMM": ("magnetic_field", lambda m: {}, lambda cls, c, b: cls()),
    "CHAOS8": ("magnetic_field", lambda m: {"include_static": bool(m.include_static)},
               lambda cls, c, b: cls(bool(c["include_static"]))),
    "DE421": ("ephemeris", _encode_de421, lambda cls, c, b: _decode_de421(cls, c)),
    **{name: ("j_gravity", _encode_j, _decode_j)
       for name in ("J2", "J3", "J4", "J5", "J6", "JGravityModel")},
}

ENVIRONMENT_ROLES = ("planetary_body", "atmosphere", "magnetic_field", "j_gravity", "ephemeris")


def encode_model(model, role: str) -> dict | None:
    """Return the entry of one environment model, or ``None``."""
    if model is None:
        return None
    name = type(model).__name__
    spec = _ENV_MODELS.get(name)
    if spec is None or spec[0] != role:
        return _custom_entry(model, role)
    return _entry(name, spec[1](model))


def decode_model(entry: dict | None, role: str, backend: str, allow_custom: bool = False):
    """Rebuild one environment model of ``role`` for ``backend``."""
    if entry is None:
        return None
    kind = entry.get("kind")
    if kind == "custom":
        return _custom_object(entry, backend, allow_custom)
    if kind != "builtin":
        raise CodecError(f"unknown {role} entry kind {kind!r}")
    name = entry.get("name")
    spec = _ENV_MODELS.get(name)
    if spec is None or spec[0] != role:
        raise CodecError(f"unknown {role} type {name!r} for the {backend} backend")
    model = spec[2](resolve_class(backend, role, name), entry.get("config", {}), backend)
    _verify(encode_model(model, role), entry, f"{role} {name}")
    return model


def _verify(rebuilt: dict, entry: dict, what: str) -> None:
    if canonical(rebuilt) != canonical(entry):
        raise CodecError(f"{what} cannot be rebuilt exactly on this backend: wrote {entry}, rebuilt {rebuilt}")


def encode_environment(environment) -> dict:
    """Return the environment block (all five model roles)."""
    return {role: encode_model(getattr(environment, role), role) for role in ENVIRONMENT_ROLES}


def decode_environment(block: dict, backend: str, allow_custom: bool = False):
    """Rebuild the environment block for ``backend``."""
    unknown = sorted(set(block) - set(ENVIRONMENT_ROLES))
    if unknown:
        raise CodecError(f"unknown environment roles {unknown}")
    cls = resolve_class(backend, "environment", "Environment")
    models = {role: decode_model(block.get(role), role, backend, allow_custom) for role in ENVIRONMENT_ROLES}
    if models["planetary_body"] is None:
        models.pop("planetary_body")
    return cls(**models)


def environment_to_json(environment) -> str:
    r"""
    Write an environment as standard JSON.

    :param environment: Environment models used by the run.
    :type environment: Environment
    :return: Versioned environment document.
    :rtype: str

    """
    return json.dumps({"schema": ENVIRONMENT_SCHEMA, "version": ENVIRONMENT_VERSION,
                       **encode_environment(environment)}, allow_nan=False)


def environment_from_json(text: str, backend: str, allow_custom: bool = False):
    r"""
    Read a saved environment.

    :param text: JSON environment document.
    :type text: str
    :param backend: Backend that provides the environment models.
    :type backend: str
    :param allow_custom: Import and run Python model classes named in the file.
        Enable only for files you trust.
    :type allow_custom: bool
    :return: Rebuilt environment.
    :rtype: Environment

    """
    payload = json.loads(text)
    if not isinstance(payload, dict) or payload.get("schema", ENVIRONMENT_SCHEMA) != ENVIRONMENT_SCHEMA:
        raise ValueError(f"not a {ENVIRONMENT_SCHEMA} JSON document")
    if payload.get("version") != ENVIRONMENT_VERSION:
        raise ValueError(
            f"Unsupported Environment JSON version {payload.get('version')!r}; "
            f"this GenADCS reads version {ENVIRONMENT_VERSION}"
        )
    block = {key: value for key, value in payload.items() if key not in ("schema", "version")}
    return decode_environment(block, backend, allow_custom)


# --------------------------------------------------------------------------
# Dynamics models
# --------------------------------------------------------------------------

# Field kinds: "f" float, "a" 1D array, ("a2", columns) 2D array, "ti" int tuple.
_PANEL = {"normals_b": ("a2", 3), "arms_b": ("a2", 3), "areas": "a"}
_DYNAMICS_FIELDS: dict[str, dict] = {
    "ProjectedAreaDragForceModel": {**_PANEL, "drag_coefficients": "a"},
    "ProjectedAreaDragTorqueModel": {**_PANEL, "drag_coefficients": "a"},
    "ProjectedAreaSRPForceModel": {**_PANEL, "optical_coefficients": ("a2", 3)},
    "ProjectedAreaSRPTorqueModel": {**_PANEL, "optical_coefficients": ("a2", 3)},
    "StaticGravityGradientModel": {"inertia_b": ("a2", 3)},
    "StaticResidualDipoleModel": {"dipole_b": "a"},
    "ZonalForceModel": {"mass": "f", "gravitational_parameter": "f", "reference_radius": "f",
                        "degrees": "ti", "zonal_coefficients": "a"},
    "LunisolarForceModel": {"mass": "f"},
}
_EPHEMERIS_ARRAYS = ("segments", "times", "data")


def _encode_field(value, kind):
    if kind == "f":
        return _float(value)
    if kind == "ti":
        return [int(v) for v in value]
    return _floats(value)


def _decode_field(value, kind):
    if kind == "f":
        return float(value)
    if kind == "ti":
        return tuple(int(v) for v in value)
    return _array(value, kind[1] if isinstance(kind, tuple) else None)


def _ephemeris_reference(ephemeris, environment):
    """``"environment"`` when ``ephemeris`` is the environment's, else its entry."""
    if ephemeris is None:
        return None
    env_ephemeris = getattr(environment, "ephemeris", None)
    if ephemeris is env_ephemeris:
        return "environment"
    entry = encode_model(ephemeris, "ephemeris")
    if env_ephemeris is not None and canonical(entry) == canonical(encode_model(env_ephemeris, "ephemeris")):
        return "environment"
    return entry


def _ephemeris_from_reference(reference, environment, backend, allow_custom):
    if reference is None:
        return None
    if reference == "environment":
        if environment.ephemeris is None:
            raise CodecError("the entry refers to the environment ephemeris, but the environment has none")
        return environment.ephemeris
    return decode_model(reference, "ephemeris", backend, allow_custom)


def encode_dynamics_model(model, environment) -> dict:
    """Return the entry of one force or torque model."""
    name = type(model).__name__
    fields = _DYNAMICS_FIELDS.get(name)
    if fields is None:
        return _custom_entry(model, "dynamics")
    config = {key: _encode_field(getattr(model, key), kind) for key, kind in fields.items()}
    known = set(fields)
    if name == "LunisolarForceModel":
        if hasattr(model, "ephemeris"):
            config["ephemeris"] = _ephemeris_reference(model.ephemeris, environment)
            known.add("ephemeris")
        else:
            config["ephemeris"] = _lunisolar_arrays_reference(model, environment)
            known.update(_EPHEMERIS_ARRAYS)
    _check_known(model, known)
    return _entry(name, config)


def _lunisolar_arrays_reference(model, environment):
    ephemeris = getattr(environment, "ephemeris", None)
    if ephemeris is not None and all(
        np.array_equal(np.asarray(getattr(model, key)), np.asarray(getattr(ephemeris, key)))
        for key in _EPHEMERIS_ARRAYS
    ):
        return "environment"
    raise TypeError("LunisolarForceModel must use the environment's ephemeris to be saved in a run config")


def decode_dynamics_model(entry: dict, environment, backend: str, allow_custom: bool = False):
    """Rebuild one force or torque model for ``backend``."""
    if entry.get("kind") == "custom":
        return _custom_object(entry, backend, allow_custom)
    name = entry.get("name")
    fields = _DYNAMICS_FIELDS.get(name)
    if entry.get("kind") != "builtin" or fields is None:
        raise CodecError(f"unknown dynamics type {name!r} for the {backend} backend")
    cls = resolve_class(backend, "dynamics", name)
    config = entry["config"]
    model = cls.__new__(cls)
    for key, kind in fields.items():
        setattr(model, key, _decode_field(config[key], kind))
    if name == "LunisolarForceModel":
        ephemeris = _ephemeris_from_reference(config["ephemeris"], environment, backend, allow_custom)
        if backend == "Python":
            for key in _EPHEMERIS_ARRAYS:
                setattr(model, key, getattr(ephemeris, key))
        else:
            model.ephemeris = ephemeris
    _verify(encode_dynamics_model(model, environment), entry, f"dynamics {name}")
    return model


def encode_dynamics(dynamics, environment) -> dict:
    """Return the ``DynamicsConfig`` block."""
    return {"forces": [encode_dynamics_model(m, environment) for m in dynamics.forces],
            "torques": [encode_dynamics_model(m, environment) for m in dynamics.torques]}


def decode_dynamics(block: dict, environment, backend: str, allow_custom: bool = False):
    """Rebuild a ``DynamicsConfig`` for ``backend``."""
    cls = resolve_class(backend, "config", "DynamicsConfig")
    return cls(
        forces=[decode_dynamics_model(e, environment, backend, allow_custom) for e in block["forces"]],
        torques=[decode_dynamics_model(e, environment, backend, allow_custom) for e in block["torques"]],
    )


# --------------------------------------------------------------------------
# Propagators and solvers
# --------------------------------------------------------------------------

def _encode_dop853(p) -> dict:
    atol = np.asarray(p.atol, dtype=np.float64)
    scalar = bool(getattr(p, "_scalar_atol", False)) and bool(np.all(atol == atol[0]))
    return {"dt": _float(p.dt), "rtol": _float(p.rtol), "atol": float(atol[0]) if scalar else atol.tolist(),
            "max_step": _json_float(float(p.max_step)), "min_step": _float(p.min_step)}


def _encode_reference(p) -> dict:
    mode = p.mode if isinstance(p.mode, str) else _REFERENCE_MODES[int(p.mode)]
    return {"dt": _float(p.dt), "mode": mode}


def _encode_sgp4(p) -> dict:
    # A fit caches its last TLE. Replay must refit from the new initial state
    # with the original settings, including an automatic drag-derived B*.
    fitted = getattr(p, "_fitted", False)
    tle = None if fitted or p.tle is None else list(p.tle)
    config = {"dt": _float(p.dt), "tle": tle}
    if fitted and p._bstar_argument is not None:
        config["bstar"] = _float(p._bstar_argument)
    if getattr(p, "fit_iterations", 20) != 20:
        config["fit_iterations"] = p.fit_iterations
    if getattr(p, "fit_tol_m", 20.0) != 20.0:
        config["fit_tol_m"] = _float(p.fit_tol_m)
    return config


def _decode_sgp4(cls, config):
    options = {k: config[k] for k in ("bstar", "fit_iterations", "fit_tol_m") if k in config}
    tle = config["tle"]
    return cls(config["dt"], None if tle is None else tuple(tle), **options)


# name -> (encode, decode, attributes that are caches or derived)
_PROPAGATORS: dict[str, tuple[Any, Any, set[str]]] = {
    "CoupledRK4Propagator": (lambda p: {"dt": _float(p.dt)}, lambda cls, c: cls(c["dt"]),
                             {"dt", "_configuration", "_runtime"}),
    "CoupledDOP853Propagator": (
        _encode_dop853,
        lambda cls, c: cls(c["dt"], c["rtol"], c["atol"] if isinstance(c["atol"], float) else _array(c["atol"]),
                           _read_float(c["max_step"]), c["min_step"]),
        {"dt", "rtol", "atol", "max_step", "min_step", "_scalar_atol", "_configuration", "_runtime"},
    ),
    "KeplerianOrbitalPropagator": (lambda p: {"dt": _float(p.dt)}, lambda cls, c: cls(c["dt"]), {"dt", "_native"}),
    "RK4AttitudePropagator": (lambda p: {"dt": _float(p.dt)}, lambda cls, c: cls(c["dt"]), {"dt", "mode"}),
    "ReferenceAttitudePropagator": (_encode_reference, lambda cls, c: cls(c["dt"], c["mode"]),
                                    {"dt", "mode", "_native"}),
    "AdaptiveRK45AttitudePropagator": (
        lambda p: {"dt": _float(p.dt), "rtol": _float(p.rtol), "atol": _float(p.atol)},
        lambda cls, c: cls(c["dt"], c["rtol"], c["atol"]), {"dt", "rtol", "atol"},
    ),
    "SGP4OrbitalPropagator": (
        _encode_sgp4, _decode_sgp4,
        {"dt", "tle", "bstar", "fit_iterations", "fit_tol_m", "fit_residual_m", "fit_passes",
         "_bstar_argument", "_fitted", "_record", "_native"},
    ),
}


def encode_propagator(propagator) -> dict:
    """Return the entry of one propagator."""
    name = type(propagator).__name__
    spec = _PROPAGATORS.get(name)
    if spec is None:
        raise TypeError(f"propagator {name} has no run-config codec")
    _check_known(propagator, spec[2])
    return _entry(name, spec[0](propagator))


def decode_propagator(entry: dict, backend: str):
    """Rebuild one propagator for ``backend``."""
    name = entry.get("name")
    spec = _PROPAGATORS.get(name)
    if entry.get("kind") != "builtin" or spec is None:
        raise CodecError(f"unknown propagator type {name!r} for the {backend} backend")
    propagator = spec[1](resolve_class(backend, "propagator", name), entry["config"])
    if name == "CoupledDOP853Propagator" and entry["config"]["max_step"] == math.inf:
        # Old run files used Python's nonstandard Infinity token.
        entry = {**entry, "config": {**entry["config"], "max_step": _json_float(math.inf)}}
    _verify(encode_propagator(propagator), entry, f"propagator {name}")
    return propagator


def _progress(solver) -> dict:
    return {"progress": bool(solver.progress), "progress_chunk_steps": int(solver.progress_chunk_steps)}


def _encode_coupled(coupled) -> dict:
    return {"propagator": encode_propagator(coupled.propagator), "tf": _float(coupled.tf), **_progress(coupled)}


def encode_solver(solver, environment) -> dict:
    """Return the solver entry (``Solver`` or a bare ``CoupledSolver``)."""
    name = type(solver).__name__
    if name == "CoupledSolver":
        return _entry(name, _encode_coupled(solver))
    if name != "Solver":
        raise TypeError(f"solver {name} has no run-config codec")
    split = solver.coupled is None
    return _entry(name, {
        "dynamics": encode_dynamics(solver.dynamics, environment),
        "coupled": None if split else _encode_coupled(solver.coupled),
        "orbital": encode_propagator(solver.orbital.propagator) if split else None,
        "attitude": encode_propagator(solver.attitude.propagator) if split else None,
        "tf": _float(solver.tf) if split else None,
        "ignore_thruster_force": ignore_thruster_force(solver),
        **_progress(solver),
    })


def decode_solver(entry: dict, environment, backend: str, dynamics_cache=None, allow_custom: bool = False):
    """Rebuild the solver for ``backend``.

    ``dynamics_cache`` maps the canonical text of a dynamics block to an
    already rebuilt ``DynamicsConfig``, so a solver that shared the run's
    dynamics object shares the rebuilt one too.
    """
    name, config = entry.get("name"), entry.get("config", {})
    if entry.get("kind") != "builtin" or name not in ("Solver", "CoupledSolver"):
        raise CodecError(f"unknown solver type {name!r} for the {backend} backend")

    def coupled(block):
        return resolve_class(backend, "solver", "CoupledSolver")(
            decode_propagator(block["propagator"], backend), tf=block["tf"],
            progress=block["progress"], progress_chunk_steps=block["progress_chunk_steps"])

    if name == "CoupledSolver":
        return coupled(config)
    key = canonical(config["dynamics"])
    dynamics = (dynamics_cache or {}).get(key)
    if dynamics is None:
        dynamics = decode_dynamics(config["dynamics"], environment, backend, allow_custom)
    cls = resolve_class(backend, "solver", "Solver")
    if config["coupled"] is not None:
        return cls(dynamics=dynamics, coupled=coupled(config["coupled"]),
                   progress=config["progress"], progress_chunk_steps=config["progress_chunk_steps"])
    return cls(
        dynamics=dynamics,
        orbital=resolve_class(backend, "solver", "OrbitalSolver")(decode_propagator(config["orbital"], backend)),
        attitude=resolve_class(backend, "solver", "AttitudeSolver")(decode_propagator(config["attitude"], backend)),
        tf=config["tf"], progress=config["progress"], progress_chunk_steps=config["progress_chunk_steps"],
        ignore_thruster_force=bool(config.get("ignore_thruster_force", False)),
    )


# --------------------------------------------------------------------------
# State, results format
# --------------------------------------------------------------------------

def _orientation(attitude) -> list:
    orientation = attitude.orientation
    if hasattr(orientation, "hamilton_components"):
        orientation = orientation.hamilton_components
    return _floats(orientation)


def encode_state(state, environment) -> dict:
    """Return the initial-state block."""
    orbit = state.orbit
    elements = getattr(orbit, "_keplerian_elements", None)
    internal = state.internal
    block = {
        "attitude": {"orientation": _orientation(state.attitude), "rates": _floats(state.attitude.rates)},
        "orbit": {
            "position": None if elements is not None else _floats(orbit._position),
            "velocity": None if elements is not None else _floats(orbit._velocity),
            "julian_date": _float(orbit.julian_date),
            "keplerian_elements": None if elements is None else _floats(elements),
            "ephemeris": _ephemeris_reference(getattr(orbit, "ephemeris", None), environment),
        },
        "internal": {"type": type(internal).__name__ if type(internal).__name__ == "WheelMomentumState"
                     else "InternalState",
                     "wheel_momentum": _floats(internal.wheel_momentum)},
    }
    epoch = getattr(orbit, "_sgp4_epoch", None)
    if epoch is not None and epoch[0] == orbit.julian_date and epoch[1] != 0.0:
        block["orbit"]["sgp4_remainder_s"] = _float(epoch[1])
    return block


def decode_state(block: dict, environment, backend: str, allow_custom: bool = False):
    """Rebuild the initial state for ``backend``."""
    def cls(name):
        return resolve_class(backend, "state", name)

    orbit = block["orbit"]
    ephemeris = _ephemeris_from_reference(orbit["ephemeris"], environment, backend, allow_custom)
    if orbit["keplerian_elements"] is not None:
        orbital = cls("OrbitalState").from_keplerian(*orbit["keplerian_elements"], orbit["julian_date"], ephemeris)
    else:
        orbital = cls("OrbitalState").from_cartesian(
            _array(orbit["position"]), _array(orbit["velocity"]), orbit["julian_date"], ephemeris)
    if "sgp4_remainder_s" in orbit:
        jd = orbital.julian_date
        remainder = _float(orbit["sgp4_remainder_s"])
        if (orbit["keplerian_elements"] is not None or not np.isfinite(remainder)
                or abs(remainder) > abs(np.spacing(jd)) * 86400.0):
            raise CodecError("invalid SGP4 epoch remainder")
        if not hasattr(orbital, "_sgp4_epoch"):
            raise CodecError("this backend cannot retain the SGP4 epoch remainder")
        orbital._sgp4_epoch = (jd, remainder)
    internal_block = block["internal"]
    if internal_block["type"] not in ("InternalState", "WheelMomentumState"):
        raise CodecError(f"unknown internal state type {internal_block['type']!r}")
    internal = cls(internal_block["type"])(wheel_momentum=_array(internal_block["wheel_momentum"]))
    attitude = cls("AttitudeState")(_array(block["attitude"]["orientation"]), _array(block["attitude"]["rates"]))
    state = cls("State")(attitude, orbital, internal)
    _verify(encode_state(state, environment), block, "state")
    return state


def encode_resultsformat(resultsformat) -> dict | None:
    """Return every ``ResultsFormat`` field, or ``None`` for the default."""
    if resultsformat is None:
        return None
    from dataclasses import fields

    return {f.name: (int(getattr(resultsformat, f.name)) if f.name == "N" else bool(getattr(resultsformat, f.name)))
            for f in fields(resultsformat)}


def decode_resultsformat(block: dict | None):
    """Rebuild a ``ResultsFormat`` (shared by all backends)."""
    if block is None:
        return None
    from dataclasses import fields

    from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat

    unknown = sorted(set(block) - {f.name for f in fields(ResultsFormat)})
    if unknown:
        raise CodecError(f"unknown ResultsFormat fields {unknown}")
    return ResultsFormat(**block)
