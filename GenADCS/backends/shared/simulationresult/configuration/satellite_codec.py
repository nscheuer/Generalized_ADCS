"""Codec for the satellite hardware of a run.

The satellite block holds the geometry and every ADCS and OBC part: wheels,
magnetorquers and thrusters (names and ``enabled`` flags included), sensors
with their bias models, the estimators, the controller, the ADCS state machine,
the OBC with its state machine and FDIR, and the satellite-level state
machine. :func:`decode_satellite` rebuilds it on the Python, C++ or Rust backend.

Every hardware object is written as an entry (see :mod:`.codecs`)::

    {"kind": "builtin", "name": <class name>, "config": {<field>: <value>}}

The fields of a class are the constructor parameters of its Python class
(dataclass fields, or ``__init__`` parameters), read from the attribute of the
same name, plus the attributes listed in :data:`_OVERRIDES`. The three backends
use the same field names for shared models. Numbers, text and NumPy arrays are
stored as they are. Other values are tagged: ``{"tuple": [...]}``,
``{"dict": [[key, value], ...]}``, ``{"set": [...]}``, ``{"numpy": <dtype>,
"value": ...}`` for a NumPy scalar, ``{"type": <class name>}`` and
``{"device": [<list>, <index>]}`` for a mode table that names a sensor or
actuator by the object itself. The same object listed twice (one gyro
listed twice in ``adcs.sensors``) is one object again after rebuilding: its
second place holds ``{"device": [<list>, <first index>]}``. When several modes share an attitude estimator,
the first occurrence has an ``estimator_id`` and later ones use
``{"estimator_ref": <id>}``. Equal settings alone do not imply shared filter
history. A custom controller or estimator stores its constructor settings
except for the kernel. Its entry sets ``requires_reattachment`` so the user
must supply the callback again before a rerun.

Nothing is unpickled and no class named in a file is imported: a class is only
created when it is a GenADCS hardware class. The native solvers accept
Python mission containers for device masks their bindings cannot represent.

Exactness: after encoding, :func:`encode_satellite` rebuilds the satellite on
its own backend and compares saved attributes (bytes for floats and arrays). A
part that would not come back exactly raises :class:`NotStoredError` naming
the attribute, so a new field that the codec does not know yet is reported
instead of being dropped.
"""

from __future__ import annotations

import builtins
import dataclasses
import importlib
import inspect
import struct
import warnings
from functools import lru_cache
from typing import Any

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.wheel_speed import WheelSpeedSensor

from . import codecs, tree

__all__ = ["NotStoredError", "decode_satellite", "encode_satellite"]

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
    # The geometry has its own entry in the block.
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

_COORDINATE = {"lat": "lat_deg", "lon": "lon_deg"}
_ALT_KM = frozenset({"CoordinateGoal", "CoordinateFMCGoal", "InFOV", "GroundStationElevationAbove"})
_OVERRIDES["CoordinateGoal"] = {"rename": {**_COORDINATE, "boresight": "_boresight"}}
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


# Wheel encoders store the current offset separately from the bias law.
_OVERRIDES["WheelSpeedSensor"] = {
    "rename": {"bias": _sensor_bias},
    "extra": [("current_bias", "bias")],
}


def _own_catalogue(sensor):
    """The tracker's own catalogue; ``None`` when it uses the environment's (the attribute is then a stand-in)."""
    return None if getattr(sensor, "use_environment_catalogue", False) else sensor.star_catalogue


_OVERRIDES["AutonomousStarTracker"]["rename"]["star_catalogue"] = _own_catalogue


NotStoredError = codecs.NotStoredError


# --------------------------------------------------------------------------
# Classes
# --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _package_of(cls) -> str | None:
    if cls is WheelSpeedSensor:
        # The same configuration class is exported by all three hardware packages.
        return "python"
    module = getattr(cls, "__module__", "") or ""
    for package in _BACKENDS:
        if module.startswith(f"GenADCS.backends.{package}."):
            return package
    # PyO3 classes report the module ``builtins``: find them by identity.
    if module == "builtins":
        for package in ("rust", "cpp"):
            if resolve(_BACKENDS[package], cls.__name__) is cls:
                return package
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

    def __init__(self, backend: str, keep_backends: bool = True) -> None:
        self.backend = backend
        self.keep_backends = keep_backends
        self.devices: dict[int, list] = {}
        self.objects: dict[tuple[str, int], Any] = {}
        self.encoded_estimators: list[tuple[Any, dict]] = []
        self.decoded_estimators: dict[int, tuple[dict, Any]] = {}

    def add_device(self, group: str, index: int, device) -> None:
        # A device listed twice keeps the place where it first appears.
        self.devices.setdefault(id(device), [group, index])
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
    """Return the tree form of one attribute value."""
    # The tree stores plain text. str(member) can produce the enum name
    # instead of the string used to look up a mode or monitor.
    if isinstance(value, str):
        return str.__str__(value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, np.bool_):
        return {"numpy": "bool", "value": bool(value)}
    if isinstance(value, (int, np.integer)):
        return int(value) if isinstance(value, int) else {"numpy": value.dtype.name, "value": int(value)}
    if isinstance(value, (float, np.floating)):
        return float(value) if type(value) is float else {"numpy": value.dtype.name, "value": float(value)}
    if isinstance(value, np.ndarray):
        if value.dtype.name not in _DTYPES:
            raise NotStoredError(f"an array of dtype {value.dtype}")
        return np.array(value)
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
            raise NotStoredError(f"the class {value.__module__}.{value.__qualname__} used as a key")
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


def decode_value(value, ctx: _Context):
    """Rebuild one attribute value from :func:`encode_value`."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [decode_value(item, ctx) for item in value]
    if isinstance(value, np.ndarray):
        return np.array(value)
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
            # Only the same in-memory entry can reuse this ID.
            first, estimator = ctx.decoded_estimators[index]
            if value is not first:
                raise CodecError(f"duplicate estimator id {index}")
            return estimator
        estimator = decode_object(value, ctx)
        ctx.decoded_estimators[index] = (value, estimator)
        return estimator
    if "kind" in value:
        return decode_object(value, ctx)
    (tag,) = [key for key in value if key in ("tuple", "set", "dict", "type", "device", "numpy")] or [None]
    if tag == "numpy":
        if value["numpy"] not in _DTYPES:
            raise CodecError(f"unknown numpy scalar type {value['numpy']!r}")
        return np.dtype(value["numpy"]).type(value["value"])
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

def _is_bundled_catalogue(obj) -> bool:
    """Whether ``obj`` still holds exactly the bundled catalogue its ``source`` names."""
    source = obj.source
    if isinstance(source, dict) and source.get("kind") == "default":
        reference = _PythonStarCatalogue().default()
    elif isinstance(source, dict) and source.get("kind") == "bright_star" and set(source) == {"kind", "max_vmag"}:
        reference = _PythonStarCatalogue().bright_star(source["max_vmag"])
    else:
        return False
    for key in ("directions", "vmag", "ids"):
        ours = np.asarray(getattr(obj, key))
        theirs = np.asarray(getattr(reference, key))
        if ours.shape != theirs.shape or not np.array_equal(ours, theirs):
            return False
    names = getattr(obj, "names", None)
    return (None if names is None else list(names)) == reference.names


def _PythonStarCatalogue():
    from GenADCS.backends.python.environment.star_catalogue.star_catalogue import StarCatalogue

    return StarCatalogue


def goal_summary(goal: object) -> dict[str, Any] | None:
    """Describe a registered built-in goal without invoking custom serializers."""
    backend = _builtin_backend(goal)
    if backend is None:
        return None
    try:
        entry = encode_object(goal, _Context(backend))
    except (NotStoredError, CodecError):
        return None
    return {"name": entry["name"], "backend": backend, "config": entry["config"]}


def encode_object(obj, ctx: _Context) -> dict:
    """Return the entry of one hardware object."""
    backend = _builtin_backend(obj)
    if backend is None:
        try:
            return codecs._custom_entry(obj, "hardware")
        except TypeError as exc:
            raise NotStoredError(str(exc)) from None
    name = type(obj).__name__
    if name == "StarCatalogue" and obj.source is not None and (backend != "Python" or _is_bundled_catalogue(obj)):
        # A bundled catalogue is identified by its source and magnitude limit.
        # User catalogues (including files) store their actual arrays below, and
        # so does a Python bundled catalogue whose arrays were changed in place
        # (the native catalogues return copies, so theirs cannot change).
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
                raise NotStoredError(
                    f"{name}.{key} (the {backend} {name} has no attribute "
                    f"{attribute if isinstance(attribute, str) else key!r})") from None
        for key, attribute in extra:
            if hasattr(obj, attribute):
                config[key] = encode_value(getattr(obj, attribute), ctx)
        if name == "StarCatalogue" and getattr(obj, "source", None) is not None:
            # A bundled catalogue whose arrays were changed keeps its label;
            # the arrays above are what the run used.
            config["source"] = encode_value(obj.source, ctx)
        # A distinct key prevents old readers from silently narrowing wide Sun cones.
        if name == "AutonomousStarTracker" and obj.fov_half_angle > np.pi / 2:
            config["sun_exclusion_half_angle"] = config.pop("fov_half_angle")
        # Readers predating direction-aware callbacks reject unknown fields.
        if name == "CustomController" and config.get("with_pointing") is False:
            del config["with_pointing"]
        # Older readers can still load wheels without encoders.
        if name == "ReactionWheel" and config.get("speed_sensor") is None:
            config.pop("speed_sensor", None)
        entry = codecs._entry(name, config)
        if name in _CALLBACKS:
            entry["requires_reattachment"] = True
    if backend != ctx.backend:
        entry["backend"] = backend
    return entry


def _decode_field(name: str, key: str, value: Any, ctx: _Context) -> Any:
    """Restore native sensor arrays when switching backends."""
    decoded = decode_value(value, ctx)
    # C++ exposes these fields as lists. Python needs arrays for shape
    # checks and Rust returns a read-only array for the current bias.
    # Infer the dtype so exact comparisons still catch precision changes.
    if (
        not ctx.keep_backends
        and ctx.backend in ("Python", "Rust")
        and name in ("GNSS", "FineSunSensor", "FineEarthSensor")
        and key in ("noise", "bias", "current_bias", "fov_half_angles")
        and isinstance(decoded, (list, tuple))
    ):
        try:
            return np.asarray(decoded)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CodecError(f"cannot restore {name}.{key} as an array") from exc
    return decoded


def _constructor_value(value):
    """Protect saved arrays and containers from in-place constructor changes.

    Stop at hardware objects so devices and estimators keep their identity
    and nested conditions need no second traversal.
    """
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, list):
        return [_constructor_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_constructor_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _constructor_value(item) for key, item in value.items()}
    if isinstance(value, set):
        return value.copy()
    return value


def _set(obj: object, attribute: str, value: object) -> None:
    try:
        object.__setattr__(obj, attribute, value)
    except (AttributeError, TypeError):
        try:
            setattr(obj, attribute, value)
        except (AttributeError, TypeError) as exc:
            # A native constructor can already have populated a read-only value.
            name = f"{type(obj).__name__}.{attribute}"
            missing = object()
            actual = getattr(obj, attribute, missing)
            # A native read-only vector may be exposed as a sequence. Infer
            # its dtype so a precision change still fails the exact comparison.
            if isinstance(value, np.ndarray) and isinstance(actual, (list, tuple)):
                try:
                    actual = np.asarray(actual)
                except (ValueError, TypeError, OverflowError) as error:
                    raise CodecError(f"cannot restore {name} to its saved value") from error
            if actual is missing or _difference(value, actual, name) is not None:
                raise CodecError(f"cannot restore {name} to its saved value") from exc


def _needs_python_mission(name: str, values: dict, backend: str) -> bool:
    """Keep typed, ordered switches intact until the solver resolves its device inventory."""
    if name in {"Mode", "Telecommand", "ADCSMode"}:
        bindings = values.get("bindings", {}) if name == "Mode" else values
        for key in ("sensors", "actuators"):
            mask = bindings.get(key)
            if not mask:
                continue
            # Both native constructors take string keys. C++ also sorts them,
            # which can reverse the precedence of overlapping switches.
            if any(not isinstance(k, str) or not isinstance(v, bool) for k, v in mask.items()):
                return True
            if backend == "C" and list(mask) != sorted(mask):
                return True
    # Native parents require native children. Keep only the enclosing mission
    # containers in Python, leaving hardware, laws and filters on the target.
    if name == "Transition":
        return _builtin_backend(values.get("trigger")) == "Python"
    if name == "OBCSubsystem":
        return _builtin_backend(values.get("state_machine")) == "Python"
    if name in {"Mode", "StateMachine", "ADCSStateMachine"}:
        return any(
            _builtin_backend(child) == "Python"
            for key in ("submodes", "modes", "transitions")
            for child in values.get(key, ())
        )
    return False


def decode_object(entry: dict, ctx: _Context):
    """Rebuild one hardware object for ``ctx.backend``."""
    kind = entry.get("kind")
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
    # Runs saved before the 0.2.2 sliding-mode law was restored as Wisniewski
    # stored the PD law under that name, with its kp and kd gains.
    if name == "Wisniewski" and {"kp", "kd"} & set(config):
        name = "WisniewskiPD"
    cls = resolve(backend, name)
    if cls is None or resolve("Python", name) is None:
        raise CodecError(f"unknown hardware type {name!r} for the {backend} backend")
    catalogue_source = None
    if name == "StarCatalogue" and "source" in config:
        source = decode_value(config["source"], ctx)
        if set(config) == {"source"} and isinstance(source, dict):
            if source == {"kind": "default"}:
                return cls.default()
            if set(source) == {"kind", "max_vmag"} and source["kind"] == "bright_star":
                return cls.bright_star(source["max_vmag"])
            raise CodecError("unknown StarCatalogue source")
        # Arrays plus the label of the bundled catalogue they were changed from.
        catalogue_source = source
        config = {key: value for key, value in config.items() if key != "source"}
    # The altitude argument was called ``alt`` before its unit joined the name.
    if name in _ALT_KM and "alt" in config:
        config = {("alt_km" if key == "alt" else key): value for key, value in config.items()}
    if name == "AutonomousStarTracker":
        config = dict(config)
        if "sun_exclusion_half_angle" in config:
            if "fov_half_angle" in config:
                raise CodecError("conflicting star tracker Sun exclusion angles")
            config["fov_half_angle"] = config.pop("sun_exclusion_half_angle")
        else:
            # Legacy Sun tests first rejected every direction behind the camera.
            # An omitted angle or the old default pi therefore meant pi/2.
            angle = plain(config.get("fov_half_angle", np.pi))
            if isinstance(angle, (float, int)) and np.pi / 2 < angle <= np.pi:
                config["fov_half_angle"] = np.pi / 2
    fields, extra = _spec(name)
    known = {key for key, _ in fields} | {key for key, _ in extra}
    unknown = sorted(set(config) - known)
    if unknown:
        raise CodecError(f"unknown {name} fields {unknown}")
    # Coordinate goals always fixed roll before they had the option.
    if name in {"CoordinateGoal", "CoordinateFMCGoal"} and "constrain_roll" not in config:
        config = {**config, "constrain_roll": True}
    if name in _CALLBACKS and entry.get("requires_reattachment") is not True:
        raise CodecError(f"{name} must be marked for reattachment")
    # Older saved filters treated clipped measurements as ordinary readings.
    if "saturation_policy" in known and "saturation_policy" not in config:
        config = {**config, "saturation_policy": "as_reported"}
    # The first version 1 files predate dynamics propagation. Their plain
    # filters always assumed constant rate, even for asymmetric satellites.
    if (name in {"AttitudeMEKF", "AttitudeEKF", "AttitudeSequentialUKF",
                 "AttitudeSequentialSRUKF", "AttitudeBatchedUKF"}
            and not {"propagation", "inertia", "disturbance_torques", "control_noise"}.intersection(config)):
        config = {**config, "propagation": "constant_rate"}
    # Earlier augmented filters had no selectable process model.
    if name in {"AugmentedAttitudeMEKF", "AugmentedAttitudeUKF", "AugmentedAttitudeSRUKF"} and (
        "propagation" not in config
    ):
        physical = any(config.get(flag, False) for flag in (
            "estimate_inertia", "estimate_residual_dipole", "estimate_external_torque"
        ))
        if physical:
            warnings.warn(
                "This run predates augmented prediction options. Replaying with the updated "
                "dynamics model can change the estimate and covariance.",
                UserWarning, stacklevel=2,
            )
        else:
            config = {**config, "propagation": "constant_rate"}
    # Fine-sensor underweighting became the default later, and the augmented
    # UKF and SRUKF gained it later still. A block without the option was
    # written when it was off.
    sequential = {"AttitudeSequentialUKF", "AttitudeSequentialSRUKF"}
    augmented = {"AugmentedAttitudeUKF", "AugmentedAttitudeSRUKF"}
    if name in sequential | augmented and "fine_sensor_underweighting" not in config:
        config = {**config, "fine_sensor_underweighting": False}
    # encode_object tags every override relative to the satellite, not the parent.
    saved = {
        key: (
            _NAME_SET_TYPES[backend](config[key])
            if key in _NAME_SETS
            else _decode_field(name, key, config[key], ctx)
        )
        for key, _ in fields
        if key in config
    }
    if ctx.keep_backends:
        kwargs = {key: _constructor_value(value) for key, value in saved.items()}
    else:
        # Another backend may write ``None`` where this one wants its default.
        kwargs = {key: value for key, value in saved.items() if value is not None}
    if (
        not ctx.keep_backends
        and backend != "Python"
        and _needs_python_mission(name, kwargs, backend)
    ):
        cls = resolve("Python", name)
    if name in _CALLBACKS:
        kwargs["kernel"] = cls._detached_kernel
    try:
        obj = cls(**kwargs)
    except TypeError:
        if name in {"Mode", "Telecommand", "ADCSMode"}:
            # Omitting an optional goal would shift a switch into the goal slot.
            raise
        # Some native constructors take positional arguments only.
        obj = cls(*kwargs.values())
    # Put back the saved attribute values: constructors may normalise or
    # convert them, and the saved values are the ones the run used. Values
    # written by another backend only feed the constructor (its containers,
    # such as a ``None`` timeline, need not suit this one); the attributes
    # that are not constructor arguments (``enabled``, ...) are set either way.
    # Mission constructors own their validated schedules and immutable
    # snapshots. Restoring raw lists or dicts over them would bypass both.
    mission_types = {"OBCSubsystem", "StateMachine", "Mode", "Transition", "Telecommand",
                     "ADCSStateMachine", "ADCSMode", "FDIR", "ACEMonitor", "And", "Or",
                     "SunAngleAbove", "SunAngleBelow"}
    if ctx.keep_backends and name not in mission_types:
        for key, attribute in fields:
            if isinstance(attribute, str) and key in config and key not in _NAME_SETS:
                _set(obj, attribute, saved[key])
    for key, attribute in extra:
        # Only C++ sensors have a per-device seed. Other backends use the run seed.
        if key == "seed" and not ctx.keep_backends and not hasattr(obj, attribute):
            continue
        if key in config and (ctx.keep_backends or config[key] is not None):
            _set(obj, attribute, _decode_field(name, key, config[key], ctx))
    if catalogue_source is not None:
        _set(obj, "source", catalogue_source)
    return obj


# --------------------------------------------------------------------------
# Satellite
# --------------------------------------------------------------------------

_PANEL_FIELDS = ("position", "orientation", "dimensions", "eta_s", "eta_d", "eta_a", "cd")


def _encode_geometry(geometry, ctx: _Context) -> dict:
    """Mass properties and panels, each value in the container it was given in (list, tuple or array)."""
    return {
        "mass": encode_value(geometry.mass, ctx),
        "inertia": encode_value(geometry.inertia, ctx),
        "center_of_mass": encode_value(geometry.center_of_mass, ctx),
        "panels": [{name: encode_value(getattr(panel, name), ctx) for name in _PANEL_FIELDS}
                   for panel in geometry.panels],
    }


def plain(value):
    """A saved number or vector without its container tag, for readers that only need the numbers."""
    if isinstance(value, dict):
        for tag in ("tuple", "value"):
            if tag in value:
                return plain(value[tag])
    if isinstance(value, list):
        return [plain(item) for item in value]
    return value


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
        except (NotStoredError, CodecError, TypeError, ValueError, AttributeError) as exc:
            unsaved.append(f"{label} ({exc})")
            return None

    # Geometry is also needed by the viewer. Keep its built-in fields for
    # partial loads, but never promise to reconstruct an unknown subtype.
    if unsaved is not None:
        if _builtin_backend(satellite.geometry) is None:
            unsaved.append(f"geometry ({type(satellite.geometry).__name__})")
        for i, panel in enumerate(satellite.geometry.panels):
            if _builtin_backend(panel) is None:
                unsaved.append(f"geometry.panels[{i}] ({type(panel).__name__})")

    block = {
        "version": SATELLITE_VERSION,
        "object_backend": backend,
        "geometry": _encode_geometry(satellite.geometry, ctx),
    }
    for group in _DEVICE_LISTS:
        entries = []
        for i, device in enumerate(getattr(adcs, group, None) or ()):
            if id(device) in ctx.devices:
                entries.append({"device": list(ctx.devices[id(device)])})
            else:
                entries.append(part(f"adcs.{group}[{i}]", lambda d=device: encode_object(d, ctx)))
            ctx.add_device(group, i, device)
        block[group] = entries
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
    tree.check_tree(block, "satellite")
    return block


ENVIRONMENT_CATALOGUE = "environment_star_catalogue"


def snapshot(satellite, backend: str | None = None, environment=None) -> dict:
    """The satellite block, or a partial block with ``"unsaved"`` when it cannot be saved exactly.

    When a star tracker takes its sky from ``environment``, the block also
    names that catalogue, so the satellite can be rebuilt as it ran without
    the environment (the viewer does).
    """
    try:
        block = encode_satellite(satellite, backend)
    except NotStoredError as exc:
        unsaved: list[str] = []
        block = _encode_parts(satellite, objects_backend(satellite, backend), unsaved)
        # Name the parts that could not be written; when every part was written
        # but one does not come back exactly, the check names the attribute.
        block["unsaved"] = "; ".join(unsaved) if unsaved else str(exc)
    stars = getattr(environment, "star_catalogue", None)
    if stars is not None and any(getattr(sensor, "use_environment_catalogue", False)
                                 for sensor in getattr(satellite.adcs, "sensors", None) or ()):
        try:
            block[ENVIRONMENT_CATALOGUE] = codecs.encode_model(stars, "star_catalogue")
        except (NotStoredError, CodecError):
            pass  # the run part of the configuration reports a catalogue that cannot be stored
    return block


def _with_environment_catalogue(entry, catalogue):
    """The tracker entry with the environment's catalogue in place of none."""
    if (isinstance(entry, dict) and entry.get("name") == "AutonomousStarTracker"
            and entry.get("config", {}).get("star_catalogue", 0) is None
            and entry["config"].get("min_stars", 0) > 0):
        return {**entry, "config": {**entry["config"], "star_catalogue": catalogue}}
    return entry


def encode_satellite(
    satellite: Any, backend: str | None = None, check: bool = True
) -> dict[str, Any]:
    r"""
    Encode satellite settings, excluding callback code. A failed round trip raises
    ``NotStoredError``.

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
        raise NotStoredError("the satellite codec cannot save " + "; ".join(unsaved))
    if check:
        try:
            rebuilt = decode_satellite(block, objects)
        except CodecError as exc:
            raise NotStoredError(f"the satellite cannot be rebuilt from its saved form: {exc}") from None
        difference = (
            _difference(satellite, rebuilt, "satellite")
            or _difference(satellite.geometry, rebuilt.geometry, "satellite.geometry")
            or _shared_difference(satellite, rebuilt)
        )
        if difference is not None:
            raise NotStoredError(f"{difference} does not come back equal after saving")
        again = _encode_parts(rebuilt, objects)
        if codecs.canonical(again) != codecs.canonical(block):
            raise NotStoredError("the rebuilt satellite writes a different block")
    return block


_PICKLED_KEYS = ("sensors", "estimator", "state_machine", "adcs_state_machine", "obc")


def check_block(block, partial: bool = False) -> dict:
    """Validate the version of a satellite block."""
    if not isinstance(block, dict) or "geometry" not in block:
        raise ValueError("not a satellite configuration")
    if "version" not in block:
        pickled = any(isinstance(block.get(key), str) for key in _PICKLED_KEYS) or any(
            "legacy_rw" in wheel for wheel in block.get("reaction_wheels", ()) if isinstance(wheel, dict))
        raise ValueError(
            "this satellite configuration was written by a GenADCS 3.0 pre-release "
            + ("and holds pickled Python objects, which GenADCS does not load because unpickling runs "
               "code from the file" if pickled else "without a version")
            + "; rerun the simulation to save it again"
        )
    if block.get("version") != SATELLITE_VERSION:
        raise ValueError(
            f"Unsupported satellite configuration version {block.get('version')!r}; "
            f"this GenADCS reads version {SATELLITE_VERSION}"
        )
    if "unsaved" in block and not partial:
        raise NotStoredError(f"the result does not hold the whole satellite: {block['unsaved']}")
    return block


def decode_satellite(
    block: dict[str, Any],
    backend: str | None = None,
    partial: bool = False,
    default_backend: str | None = None,
    environment_catalogue: bool = False,
) -> Any:
    r"""
    Rebuild the satellite. Reattach any custom callbacks before simulation.

    :param block: Versioned satellite block.
    :type block: dict
    :param backend: Requested backend. The default preserves the original classes.
    :type backend: str or None
    :param partial: Allow missing components listed in ``unsaved``.
    :type partial: bool
    :param default_backend: Backend to use if the block omits one.
    :type default_backend: str or None
    :param environment_catalogue: Give a tracker that used the environment's star catalogue
        that catalogue as its own, so the satellite stands without the environment.
    :type environment_catalogue: bool
    :return: Satellite with the recorded hardware and mode assignments.
    :rtype: Satellite

    """
    block = check_block(block, partial)
    saved = normalize_backend(block.get("object_backend") or default_backend or "Python")
    target = saved if backend is None else normalize_backend(backend)
    ctx = _Context(target, keep_backends=target == saved)
    hardware = importlib.import_module(f"GenADCS.backends.{_PACKAGES[target]}.hardware")
    geometry_data = block["geometry"]
    panels = [hardware.SatellitePanel(**{name: decode_value(value, ctx) for name, value in panel.items()})
              for panel in geometry_data["panels"]]
    geometry = hardware.SatelliteGeometry(
        decode_value(geometry_data["mass"], ctx), decode_value(geometry_data["inertia"], ctx),
        panels, decode_value(geometry_data["center_of_mass"], ctx))
    devices = {}
    stars = block.get(ENVIRONMENT_CATALOGUE) if environment_catalogue else None
    for group in _DEVICE_LISTS:
        entries = [entry for entry in block.get(group, ()) if entry is not None]
        if stars is not None and group == "sensors":
            entries = [_with_environment_catalogue(entry, stars) for entry in entries]
        devices[group] = []
        for entry in entries:
            device = decode_value(entry, ctx) if set(entry) == {"device"} else decode_object(entry, ctx)
            ctx.add_device(group, len(devices[group]), device)
            devices[group].append(device)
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
    # By keyword: every backend takes (geometry, adcs, state_machine, obc).
    return hardware.Satellite(geometry=geometry, adcs=adcs, obc=obc, state_machine=state_machine)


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


def _sharing(satellite) -> list[int]:
    """For each listed device, the place where the same object first appears."""
    first: dict[int, int] = {}
    pattern = []
    for group in _DEVICE_LISTS:
        for device in getattr(satellite.adcs, group, None) or ():
            pattern.append(first.setdefault(id(device), len(pattern)))
    return pattern


def _shared_difference(satellite, rebuilt) -> str | None:
    """Name the devices that are one object in ``satellite`` but not in ``rebuilt`` (or the reverse)."""
    if _sharing(satellite) != _sharing(rebuilt):
        return "satellite.adcs device sharing (an object listed twice)"
    return None


def _is_hardware(value) -> bool:
    return _package_of(type(value)) is not None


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
    if isinstance(a, str) and isinstance(b, str):
        if str.__str__(a) != str.__str__(b):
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
        except Exception:  # noqa: BLE001 - the copy lost this property
            out.append(f"{path}.{name}")
            continue
        _walk(x, y, f"{path}.{name}", depth + 1, out, first)
