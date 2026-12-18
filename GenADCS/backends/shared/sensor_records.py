"""Built-in sensor identities and setup records shared by the three simulators.

Constructors resolve defaults. A record copies the configured fields once at
setup, so every field must exist and later changes to the sensor cannot reach
a running simulation.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from functools import lru_cache
from types import ModuleType
from typing import Any, NamedTuple

import numpy as np

from GenADCS.backends.shared import _runtime_spec as layout

GYROSCOPE = layout.SENSOR_GYROSCOPE
MAGNETOMETER = layout.SENSOR_MAGNETOMETER
STAR_TRACKER = layout.SENSOR_AUTONOMOUS_STAR_TRACKER
COARSE_SUN_SENSOR = layout.SENSOR_COARSE_SUN_SENSOR
FINE_SUN_SENSOR = layout.SENSOR_FINE_SUN_SENSOR
FINE_EARTH_SENSOR = layout.SENSOR_FINE_EARTH_SENSOR
GNSS = layout.SENSOR_GNSS
ACCELEROMETER = layout.SENSOR_ACCELEROMETER

Values = tuple[float, ...]
Vec3 = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]
Matrix = tuple[Values, ...]


class BiasModel(NamedTuple):
    """Truth-side bias error. It has the attributes of ``Bias``, one value per output."""

    bias: Values
    std_bias: Values
    bounds: tuple[Values, Values]
    drift_rate: Values
    scale_factor_error: Values

    @property
    def is_constant(self) -> bool:
        """Whether the bias never changes and no scale-factor error applies."""
        return not (any(self.drift_rate) or any(self.std_bias) or any(self.scale_factor_error))


class VectorSensor(NamedTuple):
    """Gyroscope, magnetometer or accelerometer."""

    kind: int
    enabled: bool
    position: Vec3
    orientation: Quaternion
    misalignment: Quaternion
    saturation_value: float
    noise: Matrix
    noise_cholesky: Matrix
    bias: Values
    bias_model: BiasModel
    estimate_bias: bool


class StarTracker(NamedTuple):
    """Star tracker. Its bias is stored but never applied, so it has no bias model."""

    kind: int
    enabled: bool
    position: Vec3
    orientation: Quaternion
    misalignment: Quaternion
    saturation_value: float
    noise: Matrix
    noise_cholesky: Matrix
    bias: Values
    estimate_bias: bool
    fov_half_angle: float
    earth_limb_margin: float
    min_stars: int
    star_fov_half_angle: float
    moon_exclusion_half_angle: float
    use_environment_catalogue: bool
    star_catalogue: Any


class CoarseSun(NamedTuple):
    kind: int
    enabled: bool
    position: Vec3
    orientation: Quaternion
    misalignment: Quaternion
    normal: Vec3
    sensitivity: float
    saturation_value: float
    noise_variance: float
    noise_std: float
    bias: Values
    bias_model: BiasModel
    estimate_bias: bool
    fov_half_angle: float
    albedo: float
    earth_radius: float


class FineDirection(NamedTuple):
    """Fine Sun or fine Earth sensor."""

    kind: int
    enabled: bool
    position: Vec3
    orientation: Quaternion
    misalignment: Quaternion
    noise: Matrix
    noise_cholesky: Matrix
    bias: Values
    bias_model: BiasModel
    estimate_bias: bool
    fov_half_angles: tuple[float, float]


class Receiver(NamedTuple):
    """GNSS receiver. Position (m) comes before velocity (m/s)."""

    kind: int
    enabled: bool
    noise: Matrix
    noise_cholesky: Matrix
    bias: Values
    bias_model: BiasModel
    estimate_bias: bool


SensorRecord = VectorSensor | StarTracker | CoarseSun | FineDirection | Receiver


class SensorSpec(NamedTuple):
    name: str
    schema: type[SensorRecord]
    error_width: int  # independent noise and bias components


# Names select exports when building the registry. Only the class object can
# select a schema at runtime, including when a subclass reuses a built-in name.
SPECS = {
    GYROSCOPE: SensorSpec(layout.SENSOR_CLASSES[GYROSCOPE], VectorSensor, 3),
    MAGNETOMETER: SensorSpec(layout.SENSOR_CLASSES[MAGNETOMETER], VectorSensor, 3),
    STAR_TRACKER: SensorSpec(layout.SENSOR_CLASSES[STAR_TRACKER], StarTracker, 3),
    COARSE_SUN_SENSOR: SensorSpec(layout.SENSOR_CLASSES[COARSE_SUN_SENSOR], CoarseSun, 1),
    FINE_SUN_SENSOR: SensorSpec(layout.SENSOR_CLASSES[FINE_SUN_SENSOR], FineDirection, 2),
    FINE_EARTH_SENSOR: SensorSpec(layout.SENSOR_CLASSES[FINE_EARTH_SENSOR], FineDirection, 2),
    GNSS: SensorSpec(layout.SENSOR_CLASSES[GNSS], Receiver, 6),
    ACCELEROMETER: SensorSpec(layout.SENSOR_CLASSES[ACCELEROMETER], VectorSensor, 3),
}

# GNSS and accelerometers are sampled but not estimated by the attitude
# filters. The star tracker has no modeled bias.
_BIAS_WIDTHS = {
    SPECS[kind].name: SPECS[kind].error_width
    for kind in (GYROSCOPE, MAGNETOMETER, COARSE_SUN_SENSOR, FINE_SUN_SENSOR, FINE_EARTH_SENSOR)
}


def sensor_bias_width(sensor: object) -> int:
    """Number of bias states supported by an attitude filter for this sensor."""
    return _BIAS_WIDTHS.get(type(sensor).__name__, 0)


_MODULES = (
    "GenADCS.backends.python.hardware.ADCS_subsystem.sensors",
    "GenADCS.backends.cpp.hardware.ADCS_subsystem._adcs_subsystem",
    "GenADCS.backends.rust.hardware.ADCS_subsystem._subsystem",
)

_LENGTHS = {"position": 3, "normal": 3, "orientation": 4, "misalignment": 4, "fov_half_angles": 2}
_FLAGS = frozenset({"enabled", "estimate_bias", "use_environment_catalogue"})


@lru_cache(maxsize=8)
def _registry(*modules: ModuleType) -> dict[type, int]:
    registry: dict[type, int] = {}
    for module in modules:
        for kind, spec in SPECS.items():
            cls = getattr(module, spec.name, None)
            if isinstance(cls, type):
                registry[cls] = kind
    return registry


def sensor_kind(sensor: object, index: int) -> int:
    """Resolve an exact exported class without importing optional native modules."""
    modules = (sys.modules.get(name) for name in _MODULES)
    loaded = (module for module in modules if module is not None)
    kind = _registry(*loaded).get(type(sensor))
    if kind is None:
        supported = ", ".join(spec.name for spec in SPECS.values())
        raise NotImplementedError(
            f"Sensor[{index}] {type(sensor).__name__!r} cannot be compiled. Use a built-in "
            f"sensor class ({supported}). Subclass overrides do not run during simulation."
        )
    return kind


def _attribute(owner: object, label: str, field: str) -> Any:
    try:
        return getattr(owner, field)
    except AttributeError as exc:
        raise ValueError(f"{label} is missing required field {field}") from exc


def _vector(value: Any, length: int, label: str) -> Values:
    vector = np.asarray(value, dtype=np.float64)
    # A one-component bias may be a plain float.
    if vector.shape != (length,) and not (length == 1 and vector.shape == ()):
        raise ValueError(f"{label} must be a {length}-element vector")
    return tuple(vector.reshape(length).tolist())


def _matrix(value: Any, size: int, label: str) -> Matrix:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (size, size):
        raise ValueError(f"{label} must be a {size}x{size} matrix")
    return tuple(tuple(row) for row in matrix.tolist())


def _bias_model(sensor: object, width: int, label: str) -> BiasModel:
    """Copy the error model, starting from the sensor's current bias."""
    current = _vector(_attribute(sensor, label, "bias"), width, f"{label}.bias")
    model = _attribute(sensor, label, "bias_model")
    label += ".bias_model"
    lower, upper = _attribute(model, label, "bounds")

    def values(field: str) -> Values:
        return _vector(_attribute(model, label, field), width, f"{label}.{field}")

    return BiasModel(
        bias=current,
        std_bias=values("std_bias"),
        bounds=(
            _vector(lower, width, f"{label}.bounds"),
            _vector(upper, width, f"{label}.bounds"),
        ),
        drift_rate=values("drift_rate"),
        scale_factor_error=values("scale_factor_error"),
    )


def _field(sensor: object, field: str, width: int, label: str) -> Any:
    if field == "bias_model":
        return _bias_model(sensor, width, label)
    value = _attribute(sensor, label, field)
    if field == "star_catalogue":
        return value
    if field in _FLAGS:
        return bool(value)
    if field == "min_stars":
        return int(value)
    if field == "bias" or field in _LENGTHS:
        return _vector(value, _LENGTHS.get(field, width), f"{label}.{field}")
    if field in ("noise", "noise_cholesky"):
        return _matrix(value, width, f"{label}.{field}")
    return float(value)


def lower_sensor(sensor: object, index: int) -> SensorRecord:
    """Snapshot one configured sensor before the integration loop starts."""
    kind = sensor_kind(sensor, index)
    name, schema, width = SPECS[kind]
    label = f"{name}[{index}]"
    fields = (_field(sensor, field, width, label) for field in schema._fields[1:])
    return schema(kind, *fields)


def lower_sensors(sensors: Iterable[object]) -> list[SensorRecord]:
    """Snapshot every sensor of one subsystem, in order."""
    return [lower_sensor(sensor, index) for index, sensor in enumerate(sensors)]


def build_sensor(cls: Any, record: SensorRecord) -> Any:
    """Construct a sensor of one backend's class ``cls`` from its record."""
    if isinstance(record, StarTracker) or record.bias_model.is_constant:
        # A tracker applies no bias; the constructor only stores it.
        bias: Any = np.array(record.bias)
    else:
        bias = record.bias_model
    if isinstance(record, Receiver):
        built = cls(np.array(record.noise), bias, estimate_bias=record.estimate_bias)
    else:
        mounting = tuple(
            np.array(value) for value in (record.position, record.orientation, record.misalignment)
        )
        if isinstance(record, VectorSensor):
            built = cls(
                *mounting,
                record.saturation_value,
                np.array(record.noise),
                bias,
                estimate_bias=record.estimate_bias,
            )
        elif isinstance(record, FineDirection):
            built = cls(
                *mounting,
                np.array(record.noise),
                bias,
                np.array(record.fov_half_angles),
                estimate_bias=record.estimate_bias,
            )
        elif isinstance(record, CoarseSun):
            built = cls(
                *mounting,
                np.array(record.normal),
                record.sensitivity,
                record.saturation_value,
                record.noise_variance,
                record.bias[0] if record.bias_model.is_constant else bias,
                record.fov_half_angle,
                estimate_bias=record.estimate_bias,
                albedo=record.albedo,
                earth_radius=record.earth_radius,
            )
        else:
            built = cls(
                *mounting,
                record.saturation_value,
                np.array(record.noise),
                bias,
                fov_half_angle=record.fov_half_angle,
                estimate_bias=record.estimate_bias,
                earth_limb_margin=record.earth_limb_margin,
                min_stars=record.min_stars,
                star_fov_half_angle=record.star_fov_half_angle,
                star_catalogue=(
                    None if record.use_environment_catalogue else record.star_catalogue
                ),
                moon_exclusion_half_angle=record.moon_exclusion_half_angle,
            )
    built.enabled = record.enabled
    return built


def nominal_sensors(sensors: Iterable[object]) -> list[Any] | None:
    """The sensors without their misalignment and bias, or ``None`` if none has either.

    Each replaced sensor is a new object of the same class. Noise, limits,
    ``estimate_bias`` and the nominal ``orientation`` stay as configured.
    """
    nominal: list[Any] = []
    changed = False
    for index, sensor in enumerate(sensors):
        record = lower_sensor(sensor, index)
        # q and -q are the same rotation, so only the vector part matters.
        misaligned = not isinstance(record, Receiver) and any(record.misalignment[1:])
        if not misaligned and not any(record.bias):
            nominal.append(sensor)
            continue
        zeros = (0.0,) * len(record.bias)
        fields: dict[str, Any] = {"bias": zeros}
        if not isinstance(record, Receiver):
            fields["misalignment"] = (1.0, 0.0, 0.0, 0.0)
        if not isinstance(record, StarTracker):
            fields["bias_model"] = BiasModel(zeros, zeros, (zeros, zeros), zeros, zeros)
        built = build_sensor(type(sensor), record._replace(**fields))
        name = getattr(sensor, "name", None)
        if name is not None:
            built.name = name
        nominal.append(built)
        changed = True
    return nominal if changed else None
