"""Codecs for the objects that configure one ``simulate()`` call.

Every model is written as an entry ``{"kind": "builtin", "name": <class name>,
"config": {...}}``. The class name and its readable attributes are the same in
the Python, C++ and Rust backends, so one entry describes the object of any
backend and the ``decode_*`` functions rebuild it for the one asked.

Entries are configuration trees (:mod:`.tree`): numbers stay binary and arrays
stay NumPy arrays, so a value is stored with the bits it had. After decoding,
every object is encoded again and must give the same entry, so a model that
cannot be rebuilt exactly raises instead of drifting silently.

Only GenADCS's own classes are written and created. A user-defined model
raises :class:`NotStoredError`; the run is then saved as not rerunnable.
"""

from __future__ import annotations

import importlib
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.split_solver import ignore_thruster_force

from . import tree

__all__ = ["CodecError", "NotStoredError"]

_PACKAGES = {"Python": "python", "C": "cpp", "Rust": "rust"}

# Modules searched, in order, for a class name of each role.
_ROLE_MODULES = {
    "planetary_body": ("environment", "environment.planetary_body"),
    "atmosphere": ("environment", "environment.atmosphere"),
    "magnetic_field": ("environment", "environment.magnetic_field_model"),
    "j_gravity": ("environment", "environment.gravity"),
    "ephemeris": ("environment", "environment.ephemeris"),
    "star_catalogue": ("environment", "environment.star_catalogue"),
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
    """A saved entry that this GenADCS cannot read."""


class NotStoredError(TypeError):
    r"""The run holds something that cannot be stored exactly.

    ``simulate()`` still returns its result. The saved configuration is then
    marked as not rerunnable and carries this message.
    """


# --------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------

def _float(value) -> float:
    return float(value)


def _floats(value) -> np.ndarray:
    return np.array(value, dtype=np.float64)


def _array(value, columns: int | None = None) -> np.ndarray:
    # Always a fresh copy: decoded inputs must not share a buffer with the
    # stored configuration or with another call's inputs.
    array = np.array(value, dtype=np.float64)
    if columns is not None and array.size == 0:
        array = array.reshape(0, columns)
    return np.ascontiguousarray(array)


canonical = tree.canonical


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


#: Attributes that are not configuration, per class: tables that the constructor loads, values it
#: derives from the saved fields, and caches that a run fills. They are not saved and do not stop a
#: result from being rerunnable; the constructor and the next run make them again. Every other
#: attribute must have a save entry: one that is neither saved nor listed here makes the run not
#: rerunnable (and fails the guard tests), so a new setting cannot be dropped silently and a new
#: cache has to be named here.
RUNTIME_STATE: dict[str, frozenset[str]] = {name: frozenset(names) for name, names in {
    "CoupledRK4Propagator": {"_configuration", "_runtime", "_stages"},
    # ``_native`` is the handle of the compiled propagator that the C++ and Rust wrappers hold.
    "KeplerianOrbitalPropagator": {"_native"},
    "ReferenceAttitudePropagator": {"_native"},
    "SGP4OrbitalPropagator": {"fit_residual_m", "fit_passes", "_record", "_native"},
    "IGRF14": {"_epochs", "_g", "_h"},
    "WMM": {"_epochs", "_g", "_h"},
    "CHAOS8": {"_g", "_h", "_static_g", "_static_h", "_times"},
    "SMADAtmosphere": {"_log_rho"},
    "DE421": {"_data", "_segments", "_times"},
    **{name: {"gravitational_parameter_m3_s2", "reference_radius_m"}
       for name in ("J2", "J3", "J4", "J5", "J6", "JGravityModel")},
    "ConstantTorqueModel": {"noise_factor"},
    "BodyFixedForceModel": {"noise_factor"},
    "LunisolarForceModel": {"segments", "times", "data"},
}.items()}


def _check_known(obj, known: set[str]) -> None:
    unknown = sorted(_attributes(obj) - set(known) - RUNTIME_STATE.get(type(obj).__name__, frozenset()))
    if unknown:
        raise NotStoredError(
            f"{type(obj).__name__} has attributes {unknown} that the configuration codec does not save; "
            "add them to GenADCS.backends.shared.simulationresult.configuration.codecs"
        )


def _encode_object(value, what: str):
    """Entry of a GenADCS object held by a model (a noise model, a star catalogue), or ``None``."""
    if value is None:
        return None
    from . import satellite_codec

    backend = satellite_codec._builtin_backend(value)
    if backend is None:
        _custom_entry(value, what)
    try:
        return satellite_codec.encode_value(value, satellite_codec._Context(backend))
    except (AttributeError, ValueError) as exc:
        raise NotStoredError(f"{what} {type(value).__name__} cannot be stored: {exc}") from None


def _decode_object(entry, backend: str):
    if entry is None:
        return None
    from . import satellite_codec

    name = entry.get("name") if isinstance(entry, dict) else None
    if name is not None and satellite_codec.resolve(backend, name) is None:
        # The C++ dynamics models take the Python noise classes it has no class of its own for.
        backend = "Python"
    return satellite_codec.decode_value(entry, satellite_codec._Context(backend))


def _own(obj) -> bool:
    """Whether ``obj`` is an instance of a class that GenADCS defines (PyO3 classes report ``builtins``)."""
    module = type(obj).__module__ or ""
    return module.startswith("GenADCS.") or module == "builtins"


def _entry(name: str, config: dict) -> dict:
    return {"kind": "builtin", "name": name, "config": config}


def _custom_entry(obj, role: str) -> dict:
    """Refuse an object that is not one of GenADCS's own classes."""
    cls = type(obj)
    raise NotStoredError(
        f"the {role} model {cls.__module__}.{cls.__qualname__} is not a GenADCS class; "
        "user-defined classes are Python code, which a result file does not store"
    )


# --------------------------------------------------------------------------
# Environment models
# --------------------------------------------------------------------------

def _packaged_de421() -> Path:
    return Path(__file__).resolve().parents[4] / "kernels/environment/ephemeris/de421/de421.bsp"


_DE421_FINGERPRINTS: dict[type, tuple] = {}


def _de421_fingerprint(model) -> tuple:
    data = np.ascontiguousarray(model._data, dtype=np.float64)
    return (np.asarray(model._segments).tolist(), np.asarray(model._times).tolist(),
            data.size, zlib.crc32(data.tobytes()))


def _encode_de421(model) -> dict:
    filepath = getattr(model, "filepath", None) or getattr(model, "_path", None)
    if filepath is not None:
        path = Path(filepath).expanduser().resolve()
        packaged = {_packaged_de421()}
        own = getattr(model, "_packaged_ephemeris_path", None)
        if callable(own):
            packaged.add(Path(own()).expanduser().resolve())
        return {"filepath": None if path in packaged else str(path)}
    cls = type(model)
    if cls not in _DE421_FINGERPRINTS:
        _DE421_FINGERPRINTS[cls] = _de421_fingerprint(cls())
    if _de421_fingerprint(model) != _DE421_FINGERPRINTS[cls]:
        raise NotStoredError(
            "this DE421 was loaded from a custom file and this backend does not keep its path; "
            "only the packaged DE421 kernel can be saved in a result file here"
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
            "estimated": np.array(record.estimated, dtype=bool),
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


def _encode_body(body: Any) -> dict[str, str | float]:
    return {
        "name": str(body.name),
        "gravitational_parameter": float(body.gravitational_parameter),
        "reference_radius": float(body.reference_radius),
    }


def _encode_earth(body: Any) -> dict[str, str | float]:
    # Keep the original empty entry for an unmodified Earth.
    fields = _encode_body(body)
    return {} if fields == _encode_body(type(body)()) else fields


def _decode_earth(cls: Any, config: dict[str, Any], backend: str) -> Any:
    body = cls()
    if config:
        body.name = config["name"]
        body.gravitational_parameter = config["gravitational_parameter"]
        body.reference_radius = config["reference_radius"]
    return body


_ENV_MODELS: dict[str, tuple[str, Any, Any]] = {
    "Earth": ("planetary_body", _encode_earth, _decode_earth),
    "PlanetaryBody": (
        "planetary_body",
        _encode_body,
        lambda cls, c, b: cls(c["name"], c["gravitational_parameter"], c["reference_radius"]),
    ),
    "AtmosphericModel": ("atmosphere", lambda m: {}, lambda cls, c, b: cls()),
    "NRLMSISE00": ("atmosphere", _encode_nrlmsise00, _decode_nrlmsise00),
    "SMADAtmosphere": (
        "atmosphere",
        lambda m: {"altitude_range": _floats(m.altitude_range), "rho_range": _floats(m.rho_range)},
        lambda cls, c, b: cls(_array(c["altitude_range"]), _array(c["rho_range"])),
    ),
    "IGRF14": ("magnetic_field", lambda m: {}, lambda cls, c, b: cls()),
    "WMM": ("magnetic_field", lambda m: {}, lambda cls, c, b: cls()),
    "CHAOS8": ("magnetic_field", lambda m: {"include_static": bool(m.include_static)},
               lambda cls, c, b: cls(bool(c["include_static"]))),
    "DE421": ("ephemeris", _encode_de421, lambda cls, c, b: _decode_de421(cls, c)),
    **{name: ("j_gravity", _encode_j, _decode_j)
       for name in ("J2", "J3", "J4", "J5", "J6", "JGravityModel")},
}

# Instance attributes of the Python environment models that their entries save.
_ZONAL = {"_uses_default_coefficients", "degrees", "zonal_coefficients"}
_ENV_KNOWN: dict[str, set[str]] = {
    "IGRF14": set(),
    "WMM": set(),
    "CHAOS8": {"include_static"},
    "NRLMSISE00": {"ap", "f107", "f107a", "space_weather"},
    "SMADAtmosphere": {"altitude_range", "rho_range"},
    "DE421": {"_path"},
    **{name: _ZONAL for name in ("J2", "J3", "J4", "J5", "J6", "JGravityModel")},
}

ENVIRONMENT_ROLES = ("planetary_body", "atmosphere", "magnetic_field", "j_gravity", "ephemeris", "star_catalogue")


def encode_model(model, role: str) -> dict | None:
    """Return the entry of one environment model, or ``None``."""
    if model is None:
        return None
    if role == "star_catalogue":
        return _encode_object(model, "star catalogue")
    name = type(model).__name__
    spec = _ENV_MODELS.get(name)
    if spec is None or spec[0] != role or not _own(model):
        return _custom_entry(model, role)
    if name in _ENV_KNOWN:
        _check_known(model, _ENV_KNOWN[name])
    return _entry(name, spec[1](model))


def decode_model(entry: dict | None, role: str, backend: str):
    """Rebuild one environment model of ``role`` for ``backend``."""
    if entry is None:
        return None
    kind = entry.get("kind")
    if kind != "builtin":
        raise CodecError(f"unknown {role} entry kind {kind!r}")
    if role == "star_catalogue":
        if entry.get("name") != "StarCatalogue":
            raise CodecError(f"unknown star catalogue type {entry.get('name')!r}")
        model = _decode_object(entry, backend)
        _verify(encode_model(model, role), entry, "star catalogue")
        return model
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


def decode_environment(block: dict, backend: str):
    """Rebuild the environment block for ``backend``."""
    unknown = sorted(set(block) - set(ENVIRONMENT_ROLES))
    if unknown:
        raise CodecError(f"unknown environment roles {unknown}")
    cls = resolve_class(backend, "environment", "Environment")
    models = {role: decode_model(block.get(role), role, backend) for role in ENVIRONMENT_ROLES}
    if models["planetary_body"] is None:
        models.pop("planetary_body")
    return cls(**models)


# --------------------------------------------------------------------------
# Dynamics models
# --------------------------------------------------------------------------

# Field kinds: "f" float, "a" 1D array, ("a2", columns) 2D array, "ti" int tuple,
# "oa" 1D array or None, "o" a GenADCS object (a noise model) or None.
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
    **{name: {**_PANEL, "gas_temperature": "f", "wall_temperature": "f", "accommodation": "f",
              "molecular_mass_amu": "f"}
       for name in ("SentmanDragForceModel", "SentmanDragTorqueModel")},
    "ConstantTorqueModel": {"torque_b": "a", "noise": "o"},
    "BodyFixedForceModel": {"force_b": "a", "point_b": "oa", "noise": "o"},
}
# Models rebuilt through their constructor, which derives ``noise_factor`` (see RUNTIME_STATE).
_DYNAMICS_DERIVED = frozenset({"ConstantTorqueModel", "BodyFixedForceModel"})
_EPHEMERIS_ARRAYS = ("segments", "times", "data")


def _encode_field(value, kind):
    if kind == "f":
        return _float(value)
    if kind == "ti":
        return [int(v) for v in value]
    if kind == "o":
        return _encode_object(value, "noise model")
    if kind == "oa" and value is None:
        return None
    return _floats(value)


def _decode_field(value, kind, backend="Python"):
    if kind == "f":
        return float(value)
    if kind == "ti":
        return tuple(int(v) for v in value)
    if kind == "o":
        return _decode_object(value, backend)
    if kind == "oa" and value is None:
        return None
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


def _ephemeris_from_reference(reference, environment, backend):
    if reference is None:
        return None
    if reference == "environment":
        if environment.ephemeris is None:
            raise CodecError("the entry refers to the environment ephemeris, but the environment has none")
        return environment.ephemeris
    return decode_model(reference, "ephemeris", backend)


def encode_dynamics_model(model, environment) -> dict:
    """Return the entry of one force or torque model."""
    name = type(model).__name__
    fields = _DYNAMICS_FIELDS.get(name)
    if fields is None or not _own(model):
        return _custom_entry(model, "dynamics")
    config = {key: _encode_field(getattr(model, key), kind) for key, kind in fields.items()}
    known = set(fields)
    if name == "LunisolarForceModel":
        if hasattr(model, "ephemeris"):
            config["ephemeris"] = _ephemeris_reference(model.ephemeris, environment)
        else:
            config["ephemeris"] = _lunisolar_arrays_reference(model, environment)
        known.add("ephemeris")
    _check_known(model, known)
    return _entry(name, config)


def _lunisolar_arrays_reference(model, environment):
    ephemeris = getattr(environment, "ephemeris", None)
    if ephemeris is not None and all(
        np.array_equal(np.asarray(getattr(model, key)), np.asarray(getattr(ephemeris, key)))
        for key in _EPHEMERIS_ARRAYS
    ):
        return "environment"
    raise NotStoredError("LunisolarForceModel must use the environment's ephemeris to be saved in a result file")


def decode_dynamics_model(entry: dict, environment, backend: str):
    """Rebuild one force or torque model for ``backend``."""
    name = entry.get("name")
    fields = _DYNAMICS_FIELDS.get(name)
    if entry.get("kind") != "builtin" or fields is None:
        raise CodecError(f"unknown dynamics type {name!r} for the {backend} backend")
    cls = resolve_class(backend, "dynamics", name)
    config = entry["config"]
    if name in _DYNAMICS_DERIVED:
        model = cls(**{key: _decode_field(config[key], kind, backend) for key, kind in fields.items()})
    else:
        model = cls.__new__(cls)
        for key, kind in fields.items():
            setattr(model, key, _decode_field(config[key], kind, backend))
    if name == "LunisolarForceModel":
        ephemeris = _ephemeris_from_reference(config["ephemeris"], environment, backend)
        model.ephemeris = ephemeris
        if backend == "Python":
            for key in _EPHEMERIS_ARRAYS:
                setattr(model, key, getattr(ephemeris, key))
    _verify(encode_dynamics_model(model, environment), entry, f"dynamics {name}")
    return model


def encode_dynamics(dynamics, environment) -> dict:
    """Return the ``DynamicsConfig`` block."""
    return {"forces": [encode_dynamics_model(m, environment) for m in dynamics.forces],
            "torques": [encode_dynamics_model(m, environment) for m in dynamics.torques]}


def decode_dynamics(block: dict, environment, backend: str):
    """Rebuild a ``DynamicsConfig`` for ``backend``."""
    cls = resolve_class(backend, "config", "DynamicsConfig")
    return cls(
        forces=[decode_dynamics_model(e, environment, backend) for e in block["forces"]],
        torques=[decode_dynamics_model(e, environment, backend) for e in block["torques"]],
    )


# --------------------------------------------------------------------------
# Propagators and solvers
# --------------------------------------------------------------------------

def _encode_dop853(p) -> dict:
    atol = np.asarray(p.atol, dtype=np.float64)
    scalar = bool(getattr(p, "_scalar_atol", False)) and bool(np.all(atol == atol[0]))
    return {"dt": _float(p.dt), "rtol": _float(p.rtol), "atol": float(atol[0]) if scalar else atol.copy(),
            "max_step": float(p.max_step), "min_step": _float(p.min_step)}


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


# name -> (encode, decode, attributes that the entry saves); caches are in RUNTIME_STATE
_PROPAGATORS: dict[str, tuple[Any, Any, set[str]]] = {
    "CoupledRK4Propagator": (lambda p: {"dt": _float(p.dt)}, lambda cls, c: cls(c["dt"]),
                             {"dt"}),
    "CoupledDOP853Propagator": (
        _encode_dop853,
        lambda cls, c: cls(c["dt"], c["rtol"], c["atol"] if isinstance(c["atol"], float) else _array(c["atol"]),
                           float(c["max_step"]), c["min_step"]),
        {"dt", "rtol", "atol", "max_step", "min_step", "_scalar_atol"},
    ),
    "KeplerianOrbitalPropagator": (lambda p: {"dt": _float(p.dt)}, lambda cls, c: cls(c["dt"]), {"dt"}),
    "RK4AttitudePropagator": (lambda p: {"dt": _float(p.dt)}, lambda cls, c: cls(c["dt"]), {"dt", "mode"}),
    "ReferenceAttitudePropagator": (_encode_reference, lambda cls, c: cls(c["dt"], c["mode"]),
                                    {"dt", "mode"}),
    "AdaptiveRK45AttitudePropagator": (
        lambda p: {"dt": _float(p.dt), "rtol": _float(p.rtol), "atol": _float(p.atol)},
        lambda cls, c: cls(c["dt"], c["rtol"], c["atol"]), {"dt", "rtol", "atol"},
    ),
    "SGP4OrbitalPropagator": (
        _encode_sgp4, _decode_sgp4,
        {"dt", "tle", "bstar", "fit_iterations", "fit_tol_m", "_bstar_argument", "_fitted"},
    ),
}


def encode_propagator(propagator) -> dict:
    """Return the entry of one propagator."""
    name = type(propagator).__name__
    spec = _PROPAGATORS.get(name)
    if spec is None or not _own(propagator):
        raise NotStoredError(f"propagator {name} has no configuration codec")
    _check_known(propagator, spec[2])
    return _entry(name, spec[0](propagator))


def decode_propagator(entry: dict, backend: str):
    """Rebuild one propagator for ``backend``."""
    name = entry.get("name")
    spec = _PROPAGATORS.get(name)
    if entry.get("kind") != "builtin" or spec is None:
        raise CodecError(f"unknown propagator type {name!r} for the {backend} backend")
    propagator = spec[1](resolve_class(backend, "propagator", name), entry["config"])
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
    if name != "Solver" or not _own(solver):
        raise NotStoredError(f"solver {name} has no configuration codec")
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


def decode_solver(entry: dict, environment, backend: str, dynamics_cache=None):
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
        dynamics = decode_dynamics(config["dynamics"], environment, backend)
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


def decode_state(block: dict, environment, backend: str):
    """Rebuild the initial state for ``backend``."""
    def cls(name):
        return resolve_class(backend, "state", name)

    orbit = block["orbit"]
    ephemeris = _ephemeris_from_reference(orbit["ephemeris"], environment, backend)
    if orbit["keplerian_elements"] is not None:
        orbital = cls("OrbitalState").from_keplerian(*(float(x) for x in orbit["keplerian_elements"]), orbit["julian_date"], ephemeris)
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
    rebuilt = encode_state(state, environment)
    # C++ State stores InternalState by value. WheelMomentumState only
    # converts speeds to momenta, so it adds no fields to preserve.
    if (
        normalize_backend(backend) == "C"
        and internal_block["type"] == "WheelMomentumState"
        and rebuilt["internal"]["type"] == "InternalState"
    ):
        rebuilt["internal"]["type"] = "WheelMomentumState"
    _verify(rebuilt, block, "state")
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
