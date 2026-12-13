"""JSON codec for the satellite hardware of a run.

The satellite block holds the geometry and every ADCS and OBC part: wheels,
magnetorquers and thrusters (names and ``enabled`` flags included), sensors
with their bias models, the estimator, the controller, the ADCS state machine,
the OBC with its state machine and FDIR, and the satellite-level state
machine. :func:`decode_satellite` rebuilds it on the Python, C++ or Rust backend.

Every hardware object is written as a run-config entry (see
:mod:`GenADCS.backends.shared.runconfig.codecs`)::

    {"kind": "builtin", "name": <class name>, "config": {<field>: <value>}}

The fields of a class are the constructor parameters of its Python class
(dataclass fields, or ``__init__`` parameters), read from the attribute of the
same name, plus the attributes listed in :data:`_OVERRIDES`. The three backends
use the same field names for shared models. Python callbacks require the Python backend.
Values that plain JSON cannot hold are tagged: ``{"ndarray": ..., "dtype":
..., "shape": ...}``, ``{"tuple": [...]}``, ``{"dict": [[key, value], ...]}``,
``{"set": [...]}``, ``{"type": <class name>}`` and ``{"device": [<list>,
<index>]}`` for a mode table that names a sensor or actuator by the object
itself. When several modes share an attitude estimator, the first occurrence
has an ``estimator_id`` and later ones use ``{"estimator_ref": <id>}``. Equal
settings alone do not imply shared filter history.
A custom controller or estimator stores its constructor settings
except for the kernel. Its entry sets ``requires_reattachment`` so the user
must supply the callback again before replay.

Nothing is unpickled. A class is only created when it is a GenADCS hardware
class of the backend asked for; custom classes need ``allow_custom=True`` and
the ``to_json_config``/``from_json_config`` pair of the run-config codec.

Exactness: after encoding, :func:`encode_satellite` rebuilds the satellite on
its own backend and compares saved attributes (bytes for floats and arrays). A
part that would not come back exactly raises :class:`NotSavedYetError` naming
the attribute, so a new field that the codec does not know yet is reported
instead of being dropped.
"""

from __future__ import annotations

import builtins
import dataclasses
import importlib
import inspect
import json
import struct
from functools import lru_cache
from typing import Any

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend

from . import codecs

__all__ = [
    "NotSavedYetError", "decode_satellite", "encode_satellite",
    "satellite_from_json", "satellite_to_json",
]

SATELLITE_SCHEMA = "GenADCS.Satellite"
SATELLITE_VERSION = 1

CodecError = codecs.CodecError
_PACKAGES = codecs._PACKAGES
_BACKENDS = {package: name for name, package in _PACKAGES.items()}

# Modules searched, in order, for a hardware class name.
# ``StateMachine`` is the OBC's: the OBC modules come before ``hardware``,
# whose Python ``StateMachine`` is the satellite-level one.
_HARDWARE_MODULES = (
    "hardware.ADCS_subsystem",
    "environment.star_catalogue",
    "hardware.ADCS_subsystem.actuators",
    "hardware.ADCS_subsystem.sensors",
    "hardware.ADCS_subsystem.estimator.attitude_estimator",
    "hardware.ADCS_subsystem.estimator.orbit_estimator",
    "hardware.ADCS_subsystem.goals",
    "hardware.ADCS_subsystem.controllers",
    "hardware.ADCS_subsystem.state_machine",
    "hardware.OBC_subsystem",
    "hardware.OBC_subsystem.state_machine",
    "hardware.OBC_subsystem.fdir",
    "bias",
    "noise",
    "hardware",
)

# The satellite-level state machine is the Python class on every backend.
_SATELLITE_STATE_MACHINE = "GenADCS.backends.python.hardware.state_machine"

_DEVICE_LISTS = ("reaction_wheels", "magnetorquers", "thrusters", "sensors")

#: Per-class differences from the default field list (Python constructor
#: parameters read from same-named attributes):
#:
#: ``rename``: {field: attribute or getter} for a parameter stored elsewhere;
#: ``extra``: attributes set after construction (state that is not a
#: constructor parameter); ``skip``: parameters that are not saved;
#: ``ignore``: attributes the exactness check leaves out (caches, derived
#: values that the constructor recomputes from the saved fields).
_OVERRIDES: dict[str, dict[str, Any]] = {
    # The geometry is written as plain numbers (plots read it from the block)
    # and compared through the block it writes.
    "Satellite": {"ignore": ["geometry", "_geometry"]},
}


# A saved callback retains its numeric configuration but never executable code.
_CALLBACKS = frozenset({"CustomController", "CustomEstimator"})
for _name in _CALLBACKS:
    _OVERRIDES[_name] = {"skip": ["kernel"], "ignore": ["kernel"]}


for _name in (
    "NadirGoal", "ZenithGoal", "AlongTrackGoal", "CrossTrackGoal", "VelocityGoal", "SunGoal",
    "BFieldGoal", "AntiBFieldGoal", "PerpBFieldGoal",
):
    _OVERRIDES[_name] = {"rename": {"boresight": "_boresight"}}

_COORDINATE = {"lat": "lat_deg", "lon": "lon_deg", "alt": "alt_km"}
_OVERRIDES["CoordinateGoal"] = {"rename": dict(_COORDINATE)}
_OVERRIDES["CoordinateFMCGoal"] = {"rename": dict(_COORDINATE)}
_OVERRIDES["TwoVectorGoal"] = {
    "rename": {"inertial_vectors": lambda goal: np.array([goal.inertial_first, goal.inertial_second]),
               "body_vectors": lambda goal: np.array([goal.body_first, goal.body_second])},
    "extra": ["inertial_first", "inertial_second", "body_first", "body_second"],
}


def _sensor_bias(sensor):
    """The bias model when the sensor has one, else its constant bias."""
    model = getattr(sensor, "bias_model", None)
    return sensor.bias if model is None else model


# A sensor is built from its bias model; ``bias`` (the current value, which a
# Monte Carlo run may have changed), ``enabled`` and the C++ ``seed`` are set
# afterwards.
for _name in ("Gyroscope", "Magnetometer", "Accelerometer", "CoarseSunSensor",
              "CoarseSunSensorPair", "FineSunSensor", "FineEarthSensor", "GNSS", "AutonomousStarTracker"):
    _OVERRIDES[_name] = {"rename": {"bias": _sensor_bias},
                         "extra": [("current_bias", "bias"), "enabled", "seed"]}


class NotSavedYetError(TypeError):
    r"""The satellite holds a part that the satellite codec cannot save exactly.

    ``simulate()`` records such a run silently: ``run_config`` is ``None`` and
    ``run_config_skipped`` says which parts were not saved.
    """


# --------------------------------------------------------------------------
# Classes
# --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _package_of(cls) -> str | None:
    module = getattr(cls, "__module__", "") or ""
    for package in _BACKENDS:
        if module.startswith(f"GenADCS.backends.{package}."):
            return package
    # PyO3 classes report the module ``builtins``: find them by identity.
    if module == "builtins":
        for package in ("rust", "cpp"):
            try:
                if resolve(_BACKENDS[package], cls.__name__) is cls:
                    return package
            except Exception:  # noqa: BLE001 - backend not built
                continue
    return None


def _module_names(package: str) -> tuple[str, ...]:
    return tuple(f"GenADCS.backends.{package}.{name}" for name in _HARDWARE_MODULES)


def _defined_by_genadcs(cls) -> bool:
    """Only GenADCS's own classes are ever created from a file.

    PyO3 classes report the module ``builtins``; a real builtin type (``dict``,
    ``type``, ...) never is a hardware class.
    """
    module = cls.__module__ or ""
    return module.startswith("GenADCS.") or (module == "builtins" and getattr(builtins, cls.__name__, None) is not cls)


@lru_cache(maxsize=None)
def resolve(backend: str, name: str):
    """Return the hardware class ``name`` of ``backend``, or ``None``."""
    package = _PACKAGES[normalize_backend(backend)]
    for module_name in _module_names(package):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, name, None)
        if isinstance(cls, type) and not name.startswith("_") and _defined_by_genadcs(cls):
            return cls
    return None


def _builtin_backend(obj) -> str | None:
    """The backend whose builtin hardware class ``obj`` is, or ``None`` (custom)."""
    cls = type(obj)
    package = _package_of(cls)
    if package is None:
        return None
    if package == "python" and cls.__module__.startswith(_SATELLITE_STATE_MACHINE):
        return "Python"
    backend = _BACKENDS[package]
    return backend if resolve(backend, cls.__name__) is cls else None


@lru_cache(maxsize=None)
def _reference_fields(name: str) -> tuple[str, ...]:
    """Constructor parameters of the Python class ``name``."""
    cls = resolve("Python", name)
    if cls is None:
        if name == "StateMachine":
            return ("initial_mode",)
        raise CodecError(f"no Python hardware class named {name!r}")
    if dataclasses.is_dataclass(cls):
        return tuple(f.name for f in dataclasses.fields(cls) if f.init)
    try:
        parameters = inspect.signature(cls.__init__).parameters.values()
    except (TypeError, ValueError):
        return ()
    return tuple(p.name for p in parameters
                 if p.name != "self" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))


def _spec(name: str) -> tuple[list[tuple[str, Any]], list[str]]:
    """``(constructor fields, extra attributes)`` of class ``name``."""
    override = _OVERRIDES.get(name, {})
    rename = override.get("rename", {})
    skip = set(override.get("skip", ()))
    fields = [(key, rename.get(key, key)) for key in _reference_fields(name) if key not in skip]
    extra = [(item, item) if isinstance(item, str) else tuple(item) for item in override.get("extra", ())]
    return fields, extra


# --------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------

class _Context:
    """Device and estimator references scoped to one satellite."""

    def __init__(self, backend: str, allow_custom: bool = False, keep_backends: bool = True) -> None:
        self.backend = backend
        self.allow_custom = allow_custom
        self.keep_backends = keep_backends
        self.devices: dict[int, list] = {}
        self.objects: dict[tuple[str, int], Any] = {}
        self.encoded_estimators: list[tuple[Any, dict]] = []
        self.decoded_estimators: dict[int, tuple[dict, Any]] = {}

    def add_devices(self, group: str, devices) -> None:
        for index, device in enumerate(devices or ()):
            self.devices[id(device)] = [group, index]
            self.objects[(group, index)] = device


# Fields that hold an unordered set of names. Each backend keeps it in its own
# container, so it is written as a sorted list and compared as a set.
_NAME_SETS = frozenset({"record"})
_NAME_SET_TYPES = {"Python": frozenset, "C": set, "Rust": list}


def _get(obj, attribute):
    if callable(attribute):
        return attribute(obj)
    return getattr(obj, attribute)


_DTYPES = frozenset({"float64", "float32", "int64", "int32", "int16", "int8", "uint64", "uint32",
                     "uint16", "uint8", "bool"})


def _is_attitude_estimator(name: str) -> bool:
    # The native bindings use the same class names as their Python models.
    cls = resolve("Python", name)
    base = resolve("Python", "AttitudeEstimator")
    return cls is not None and base is not None and issubclass(cls, base)


def encode_value(value, ctx: _Context):
    """Return the JSON form of one attribute value."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.bool_):
        return {"numpy": "bool", "value": bool(value)}
    if isinstance(value, (int, np.integer)):
        return int(value) if isinstance(value, int) else {"numpy": value.dtype.name, "value": int(value)}
    if isinstance(value, (float, np.floating)):
        number = codecs._json_float(float(value))
        return number if type(value) is float else {"numpy": value.dtype.name, "value": number}
    if isinstance(value, np.ndarray):
        if value.dtype.name not in _DTYPES:
            raise NotSavedYetError(f"an array of dtype {value.dtype}")
        items = value.tolist()
        if value.dtype.kind == "f" and not np.isfinite(value).all():
            items = encode_value(items, ctx)
        return {"ndarray": items, "dtype": value.dtype.name, "shape": list(value.shape)}
    if isinstance(value, list):
        return [encode_value(item, ctx) for item in value]
    if isinstance(value, tuple):
        return {"tuple": [encode_value(item, ctx) for item in value]}
    if isinstance(value, (set, frozenset)):
        items = [encode_value(item, ctx) for item in value]
        return {"set": sorted(items, key=codecs.canonical)}
    if isinstance(value, dict):
        return {"dict": [[encode_value(k, ctx), encode_value(v, ctx)] for k, v in value.items()]}
    if isinstance(value, type):
        if _package_of(value) is None or resolve(_BACKENDS[_package_of(value)], value.__name__) is not value:
            raise NotSavedYetError(f"the class {value.__module__}.{value.__qualname__} used as a key")
        return {"type": value.__name__}
    if id(value) in ctx.devices:
        return {"device": list(ctx.devices[id(value)])}
    if _is_attitude_estimator(type(value).__name__) and _builtin_backend(value) is not None:
        for index, (original, first) in enumerate(ctx.encoded_estimators):
            if value is original:
                first["estimator_id"] = index
                return {"estimator_ref": index}
        entry = encode_object(value, ctx)
        ctx.encoded_estimators.append((value, entry))
        return entry
    return encode_object(value, ctx)


def _numeric_values(value):
    """Read NumPy data without interpreting object entries inside an array."""
    if isinstance(value, list):
        return [_numeric_values(item) for item in value]
    return codecs._read_float(value) if isinstance(value, dict) else value


def decode_value(value, ctx: _Context):
    """Rebuild one attribute value from :func:`encode_value`."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [decode_value(item, ctx) for item in value]
    if not isinstance(value, dict):
        raise CodecError(f"unexpected value {value!r}")
    if "estimator_ref" in value:
        ref = value["estimator_ref"]
        if len(value) != 1 or type(ref) is not int or ref not in ctx.decoded_estimators:
            raise CodecError(f"invalid estimator reference {ref!r}")
        return ctx.decoded_estimators[ref][1]
    if "estimator_id" in value:
        index = value["estimator_id"]
        if (type(index) is not int or index < 0 or value.get("kind") != "builtin"
                or not isinstance(value.get("name"), str) or not _is_attitude_estimator(value["name"])):
            raise CodecError(f"invalid estimator id {index!r}")
        if index in ctx.decoded_estimators:
            # decode_object reads the same entry for construction and attribute restoration.
            first, estimator = ctx.decoded_estimators[index]
            if value is not first:
                raise CodecError(f"duplicate estimator id {index}")
            return estimator
        estimator = decode_object(value, ctx)
        ctx.decoded_estimators[index] = (value, estimator)
        return estimator
    if "float64" in value:
        return codecs._read_float(value)
    if "kind" in value:
        return decode_object(value, ctx)
    (tag,) = [key for key in value if key in ("ndarray", "tuple", "set", "dict", "type", "device", "numpy")] or [None]
    if tag == "ndarray":
        if value["dtype"] not in _DTYPES:
            raise CodecError(f"unknown array dtype {value['dtype']!r}")
        return np.array(_numeric_values(value["ndarray"]), dtype=value["dtype"]).reshape(value["shape"])
    if tag == "numpy":
        if value["numpy"] not in _DTYPES:
            raise CodecError(f"unknown numpy scalar type {value['numpy']!r}")
        return np.dtype(value["numpy"]).type(_numeric_values(value["value"]))
    if tag == "tuple":
        return tuple(decode_value(item, ctx) for item in value["tuple"])
    if tag == "set":
        return {decode_value(item, ctx) for item in value["set"]}
    if tag == "dict":
        return {_hashable(decode_value(k, ctx)): decode_value(v, ctx) for k, v in value["dict"]}
    if tag == "type":
        cls = resolve(ctx.backend, value["type"])
        if cls is None:
            raise CodecError(f"unknown hardware class {value['type']!r} for the {ctx.backend} backend")
        return cls
    if tag == "device":
        group, index = value["device"]
        try:
            return ctx.objects[(group, int(index))]
        except KeyError:
            raise CodecError(f"the entry names {group}[{index}], which the satellite does not have") from None
    raise CodecError(f"unexpected value {value!r}")


def _hashable(key):
    return tuple(key) if isinstance(key, list) else key


# --------------------------------------------------------------------------
# Objects
# --------------------------------------------------------------------------

def encode_object(obj, ctx: _Context) -> dict:
    """Return the entry of one hardware object."""
    backend = _builtin_backend(obj)
    if backend is None:
        try:
            return codecs._custom_entry(obj, "hardware")
        except TypeError as exc:
            raise NotSavedYetError(str(exc)) from None
    name = type(obj).__name__
    if name == "StarCatalogue" and obj.source is not None:
        # A bundled catalogue is identified by its source and magnitude limit.
        # User catalogues (including files) store their actual arrays below.
        entry = codecs._entry(name, {"source": encode_value(obj.source, ctx)})
    elif backend == "Python" and type(obj).__module__.startswith(_SATELLITE_STATE_MACHINE):
        entry = codecs._entry(name, {"initial_mode": encode_value(obj.mode, ctx)})
        entry["role"] = "satellite"
    else:
        fields, extra = _spec(name)
        config = {}
        for key, attribute in fields:
            try:
                value = _get(obj, attribute)
                config[key] = sorted(value) if key in _NAME_SETS else encode_value(value, ctx)
            except AttributeError:
                raise NotSavedYetError(
                    f"{name}.{key} (the {backend} {name} has no attribute "
                    f"{attribute if isinstance(attribute, str) else key!r})") from None
        for key, attribute in extra:
            if hasattr(obj, attribute):
                config[key] = encode_value(getattr(obj, attribute), ctx)
        entry = codecs._entry(name, config)
        if name in _CALLBACKS:
            entry["requires_reattachment"] = True
    if backend != ctx.backend:
        entry["backend"] = backend
    return entry


def _set(obj, attribute: str, value) -> None:
    try:
        object.__setattr__(obj, attribute, value)
    except (AttributeError, TypeError):
        try:
            setattr(obj, attribute, value)
        except (AttributeError, TypeError):
            pass


def decode_object(entry: dict, ctx: _Context):
    """Rebuild one hardware object for ``ctx.backend``."""
    kind = entry.get("kind")
    if kind == "custom":
        return codecs._custom_object(entry, ctx.backend, ctx.allow_custom)
    if kind != "builtin":
        raise CodecError(f"unknown hardware entry kind {kind!r}")
    name = entry.get("name")
    backend = normalize_backend(entry.get("backend", ctx.backend)) if ctx.keep_backends else ctx.backend
    config = entry.get("config", {})
    if entry.get("role") == "satellite":
        cls = importlib.import_module(_SATELLITE_STATE_MACHINE).StateMachine
        if name != "StateMachine":
            raise CodecError(f"unknown satellite state machine type {name!r}")
        return cls(decode_value(config["initial_mode"], ctx))
    cls = resolve(backend, name)
    if cls is None or resolve("Python", name) is None:
        raise CodecError(f"unknown hardware type {name!r} for the {backend} backend")
    if name == "StarCatalogue" and "source" in config:
        source = decode_value(config["source"], ctx)
        if set(config) == {"source"} and isinstance(source, dict):
            if source == {"kind": "default"}:
                return cls.default()
            if set(source) == {"kind", "max_vmag"} and source["kind"] == "bright_star":
                return cls.bright_star(source["max_vmag"])
        raise CodecError("unknown StarCatalogue source")
    fields, extra = _spec(name)
    known = {key for key, _ in fields} | {key for key, _ in extra}
    unknown = sorted(set(config) - known)
    if unknown:
        raise CodecError(f"unknown {name} fields {unknown}")
    if name in _CALLBACKS and entry.get("requires_reattachment") is not True:
        raise CodecError(f"{name} must be marked for reattachment")
    inner = ctx if backend == ctx.backend else _Sub(ctx, backend)
    kwargs = {key: (_NAME_SET_TYPES[backend](config[key]) if key in _NAME_SETS else decode_value(config[key], inner))
              for key, _ in fields if key in config}
    if not ctx.keep_backends:
        # Another backend may write ``None`` where this one wants its default.
        kwargs = {key: value for key, value in kwargs.items() if value is not None}
    if name in _CALLBACKS:
        kwargs["kernel"] = cls._detached_kernel
    try:
        obj = cls(**kwargs)
    except TypeError:
        # Some native constructors take positional arguments only.
        obj = cls(*kwargs.values())
    # Put back the saved attribute values: constructors may normalise or
    # convert them, and the saved values are the ones the run used. Values
    # written by another backend only feed the constructor (its containers,
    # such as a ``None`` timeline, need not suit this one); the attributes
    # that are not constructor arguments (``enabled``, ...) are set either way.
    if ctx.keep_backends:
        for key, attribute in fields:
            if isinstance(attribute, str) and key in config and key not in _NAME_SETS:
                _set(obj, attribute, decode_value(config[key], inner))
    for key, attribute in extra:
        if key in config and (ctx.keep_backends or config[key] is not None):
            _set(obj, attribute, decode_value(config[key], inner))
    return obj


class _Sub(_Context):
    """The context of an object of another backend inside a satellite."""

    def __init__(self, parent: _Context, backend: str) -> None:  # noqa: D107
        self.__dict__.update(parent.__dict__)
        self.backend = backend


# --------------------------------------------------------------------------
# Satellite
# --------------------------------------------------------------------------

def _floats(value) -> list:
    return np.asarray(value, dtype=float).tolist()


def _encode_geometry(geometry) -> dict:
    return {
        "mass": float(geometry.mass),
        "inertia": _floats(geometry.inertia),
        "center_of_mass": _floats(geometry.center_of_mass),
        "panels": [
            {name: _floats(getattr(panel, name)) if name in ("position", "orientation", "dimensions")
             else float(getattr(panel, name))
             for name in ("position", "orientation", "dimensions", "eta_s", "eta_d", "eta_a", "cd")}
            for panel in geometry.panels
        ],
    }


def objects_backend(satellite, default: str | None = None) -> str:
    """The backend whose classes built ``satellite``."""
    for part in (satellite, getattr(satellite, "adcs", None), getattr(satellite, "geometry", None)):
        package = _package_of(type(part)) if part is not None else None
        if package is not None:
            return _BACKENDS[package]
    return normalize_backend(default or "Python")


def _encode_parts(satellite, backend: str, unsaved: list | None = None) -> dict:
    """Encode every part; with ``unsaved`` a list, a part that fails is ``None`` and noted there."""
    ctx = _Context(backend)
    adcs = satellite.adcs

    def part(label, encode):
        if unsaved is None:
            return encode()
        try:
            return encode()
        except (NotSavedYetError, CodecError, TypeError, ValueError, AttributeError) as exc:
            unsaved.append(f"{label} ({exc})")
            return None

    block = {
        "schema": SATELLITE_SCHEMA,
        "version": SATELLITE_VERSION,
        "object_backend": backend,
        "geometry": _encode_geometry(satellite.geometry),
    }
    for group in _DEVICE_LISTS:
        devices = list(getattr(adcs, group, None) or ())
        block[group] = [part(f"adcs.{group}[{i}]", lambda d=d: encode_object(d, ctx)) for i, d in enumerate(devices)]
        ctx.add_devices(group, devices)
    block["adcs_N"] = int(getattr(adcs, "N", 1))
    if hasattr(adcs, "use_estimated_orbit"):
        block["use_estimated_orbit"] = bool(adcs.use_estimated_orbit)
        if adcs.orbit_estimator is not None:
            block["orbit_estimator"] = part(
                "adcs.orbit_estimator", lambda: encode_value(adcs.orbit_estimator, ctx))
    for key in ("estimator", "controller", "state_machine"):
        value = getattr(adcs, key, None)
        block["adcs_state_machine" if key == "state_machine" else key] = (
            None if value is None else part(f"adcs.{key}", lambda v=value: encode_value(v, ctx)))
    obc = getattr(satellite, "obc", None)
    block["obc"] = None if obc is None else part("obc", lambda: encode_value(obc, ctx))
    state_machine = getattr(satellite, "state_machine", None)
    block["state_machine"] = (None if state_machine is None
                              else part("state_machine", lambda: encode_value(state_machine, ctx)))
    json.dumps(block, allow_nan=False)
    return block


def snapshot(satellite, backend: str | None = None) -> dict:
    """The satellite block, or a partial block with ``"unsaved"`` when it cannot be saved exactly."""
    try:
        return encode_satellite(satellite, backend)
    except NotSavedYetError as exc:
        unsaved: list[str] = []
        block = _encode_parts(satellite, objects_backend(satellite, backend), unsaved)
        # Name the parts that could not be written; when every part was written
        # but one does not come back exactly, the check names the attribute.
        block["unsaved"] = "; ".join(unsaved) if unsaved else str(exc)
        return block


def encode_satellite(satellite, backend: str | None = None, check: bool = True) -> dict:
    r"""
    Encode satellite settings, excluding callback code. A failed round trip raises
    ``NotSavedYetError``.

    :param satellite: Satellite to record.
    :type satellite: Satellite
    :param backend: Fallback backend for objects whose classes do not identify the backend.
    :type backend: str or None
    :param check: Rebuild the block and compare every saved attribute.
    :type check: bool
    :return: Versioned satellite block.
    :rtype: dict

    """
    objects = objects_backend(satellite, backend)
    unsaved: list[str] = []
    block = _encode_parts(satellite, objects, unsaved)
    if unsaved:
        raise NotSavedYetError("the satellite codec cannot save " + "; ".join(unsaved))
    if check:
        try:
            rebuilt = decode_satellite(block, objects, allow_custom=True)
        except CodecError as exc:
            raise NotSavedYetError(f"the satellite cannot be rebuilt from its JSON: {exc}") from None
        difference = _difference(satellite, rebuilt, "satellite")
        if difference is not None:
            raise NotSavedYetError(f"{difference} does not round-trip through JSON")
        again = _encode_parts(rebuilt, objects)
        if codecs.canonical(again) != codecs.canonical(block):
            raise NotSavedYetError("the rebuilt satellite writes a different JSON block")
    return block


_PICKLED_KEYS = ("sensors", "estimator", "state_machine", "adcs_state_machine", "obc")


def check_block(block, partial: bool = False) -> dict:
    """Validate the schema tag and version of a satellite block."""
    if not isinstance(block, dict):
        raise ValueError(f"not a {SATELLITE_SCHEMA} block")
    if "schema" not in block:
        pickled = any(isinstance(block.get(key), str) for key in _PICKLED_KEYS) or any(
            "legacy_rw" in wheel for wheel in block.get("reaction_wheels", ()) if isinstance(wheel, dict))
        raise ValueError(
            "this satellite configuration was written by a GenADCS 3.0 pre-release "
            + ("and holds pickled Python objects, which GenADCS no longer loads because unpickling runs "
               "code from the file" if pickled else "without a schema version")
            + "; rerun the simulation to save it again"
        )
    if block.get("schema") != SATELLITE_SCHEMA:
        raise ValueError(f"not a {SATELLITE_SCHEMA} block")
    if block.get("version") != SATELLITE_VERSION:
        raise ValueError(
            f"Unsupported {SATELLITE_SCHEMA} JSON version {block.get('version')!r}; "
            f"this GenADCS reads version {SATELLITE_VERSION}"
        )
    if "unsaved" in block and not partial:
        raise NotSavedYetError(f"the run saved no satellite because {block['unsaved']}")
    return block


def decode_satellite(block: dict, backend: str | None = None, allow_custom: bool = False,
                     partial: bool = False, default_backend: str | None = None):
    r"""
    Rebuild the satellite. Reattach any custom callbacks before simulation.

    :param block: Versioned satellite block.
    :type block: dict
    :param backend: Requested backend. The default preserves the original classes.
    :type backend: str or None
    :param allow_custom: Import and run Python model classes named in the file.
        Enable only for files you trust.
    :type allow_custom: bool
    :param partial: Allow missing components listed in ``unsaved``.
    :type partial: bool
    :param default_backend: Backend to use if the block omits one.
    :type default_backend: str or None
    :return: Satellite with the recorded hardware and mode assignments.
    :rtype: Satellite

    """
    block = check_block(block, partial)
    saved = normalize_backend(block.get("object_backend") or default_backend or "Python")
    target = saved if backend is None else normalize_backend(backend)
    ctx = _Context(target, allow_custom, keep_backends=target == saved)
    hardware = importlib.import_module(f"GenADCS.backends.{_PACKAGES[target]}.hardware")
    geometry_data = block["geometry"]
    panels = [hardware.SatellitePanel(**panel) for panel in geometry_data["panels"]]
    geometry = hardware.SatelliteGeometry(
        geometry_data["mass"], np.asarray(geometry_data["inertia"], dtype=float),
        panels, geometry_data["center_of_mass"])
    devices = {}
    for group in _DEVICE_LISTS:
        devices[group] = [decode_object(entry, ctx) for entry in block.get(group, ()) if entry is not None]
        ctx.add_devices(group, devices[group])
    adcs = hardware.ADCSSubsystem(devices["reaction_wheels"], devices["magnetorquers"], devices["thrusters"])
    adcs.sensors = devices["sensors"]
    adcs.N = int(block.get("adcs_N", 1))
    if "use_estimated_orbit" in block:
        if not hasattr(adcs, "use_estimated_orbit"):
            raise CodecError("this backend does not support the saved orbit estimator settings")
        if not isinstance(block["use_estimated_orbit"], bool):
            raise CodecError("use_estimated_orbit must be a bool")
        adcs.use_estimated_orbit = block["use_estimated_orbit"]
    for key, slot in (("estimator", "estimator"), ("orbit_estimator", "orbit_estimator"),
                      ("controller", "controller"),
                      ("adcs_state_machine", "state_machine")):
        if block.get(key) is not None:
            setattr(adcs, slot, decode_value(block[key], ctx))
    obc = None if block.get("obc") is None else decode_value(block["obc"], ctx)
    state_machine = None if block.get("state_machine") is None else decode_value(block["state_machine"], ctx)
    # By keyword: Python's Satellite takes (geometry, adcs, obc, state_machine),
    # C++ and Rust take (geometry, adcs, state_machine, obc).
    return hardware.Satellite(geometry=geometry, adcs=adcs, obc=obc, state_machine=state_machine)


def satellite_to_json(satellite, backend: str | None = None) -> str:
    r"""
    Write satellite settings as standard JSON.

    :param satellite: Satellite to record.
    :type satellite: Satellite
    :param backend: Fallback backend for objects whose classes do not identify the backend.
    :type backend: str or None
    :return: Versioned satellite document.
    :rtype: str

    """
    return json.dumps(encode_satellite(satellite, backend), allow_nan=False)


def satellite_from_json(text: str, backend: str | None = None, allow_custom: bool = False):
    r"""
    Read satellite settings. Restored callbacks require explicit reattachment.

    :param text: JSON satellite document.
    :type text: str
    :param backend: Requested backend. The default preserves the original classes.
    :type backend: str or None
    :param allow_custom: Import and run Python model classes named in the file.
        Enable only for files you trust.
    :type allow_custom: bool
    :return: Rebuilt satellite.
    :rtype: Satellite

    """
    return decode_satellite(json.loads(text), backend, allow_custom)


# --------------------------------------------------------------------------
# Exactness check
# --------------------------------------------------------------------------

_SKIP_STATE = frozenset({"__weakref__", "__dict__"})
_MAX_DEPTH = 24


def _state_names(obj) -> list[str]:
    names: set[str] = set()
    for klass in type(obj).__mro__:
        if klass is object:
            continue
        for key, value in vars(klass).items():
            if key.startswith("__"):
                continue
            if isinstance(value, property) or type(value).__name__ in ("getset_descriptor", "member_descriptor"):
                names.add(key)
    names.update(getattr(obj, "__dict__", {}) or {})
    override = _OVERRIDES.get(type(obj).__name__, {})
    return sorted(names - _SKIP_STATE - set(override.get("ignore", ())))


def _is_hardware(value) -> bool:
    return _package_of(type(value)) is not None or hasattr(value, "to_json_config")


def _float_bits(value) -> bytes:
    return struct.pack("<d", float(value))


def _difference(a, b, path: str) -> str | None:
    """Return the first path where ``a`` and ``b`` differ, or ``None``."""
    found = _differences(a, b, path, first=True)
    return found[0] if found else None


def _differences(a, b, path: str, first: bool = False) -> list[str]:
    """Return the paths where ``a`` and ``b`` differ (only the first with ``first``)."""
    out: list[str] = []
    _walk(a, b, path, 0, out, first)
    return out


def _walk(a, b, path: str, depth: int, out: list, first: bool) -> None:
    if depth > _MAX_DEPTH or (first and out):
        return
    name = path.rsplit(".", 1)[-1]
    if name in _NAME_SETS:
        if set(a or ()) != set(b or ()):
            out.append(path)
        return
    if a is None or b is None:
        if a is not b:
            out.append(path)
        return
    if isinstance(a, (bool, np.bool_, str)) or isinstance(b, (bool, str)):
        if type(a) is not type(b) or a != b:
            out.append(path)
        return
    if isinstance(a, (int, float, np.integer, np.floating)):
        if type(a) is not type(b):
            out.append(f"{path} ({type(a).__name__} became {type(b).__name__})")
        elif isinstance(a, (float, np.floating)):
            if _float_bits(a) != _float_bits(b):
                out.append(path)
        elif a != b:
            out.append(path)
        return
    if isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray) or a.dtype != b.dtype or a.shape != b.shape:
            out.append(f"{path} (array type or shape)")
        elif np.ascontiguousarray(a).tobytes() != np.ascontiguousarray(b).tobytes():
            out.append(path)
        return
    if isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            out.append(f"{path} ({type(a).__name__} of {len(a)} became {type(b).__name__})")
            return
        for index, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f"{path}[{index}]", depth + 1, out, first)
        return
    if isinstance(a, (set, frozenset)):
        if type(a) is not type(b) or a != b:
            out.append(path)
        return
    if isinstance(a, dict):
        if not isinstance(b, dict) or len(a) != len(b):
            out.append(path)
            return
        for index, ((ka, va), (kb, vb)) in enumerate(zip(a.items(), b.items())):
            _walk(ka, kb, f"{path}<key {index}>", depth + 1, out, first)
            _walk(va, vb, f"{path}[{ka!r}]", depth + 1, out, first)
        return
    if isinstance(a, type):
        if not isinstance(b, type) or a.__name__ != b.__name__:
            out.append(path)
        return
    if callable(a) and not _is_hardware(a):
        return
    if type(a) is not type(b):
        out.append(f"{path} ({type(a).__name__} became {type(b).__name__})")
        return
    if not _is_hardware(a):
        try:
            same = bool(a == b)
        except Exception:  # noqa: BLE001 - not comparable: not saved either
            same = False
        if not same:
            out.append(f"{path} ({type(a).__name__})")
        return
    for name in _state_names(a):
        try:
            x = getattr(a, name)
        except Exception:  # noqa: BLE001 - a property that needs a running simulation
            continue
        if callable(x) and not _is_hardware(x) and not isinstance(x, type):
            continue
        try:
            y = getattr(b, name)
        except Exception:  # noqa: BLE001
            out.append(f"{path}.{name}")
            continue
        _walk(x, y, f"{path}.{name}", depth + 1, out, first)
