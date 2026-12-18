"""Snapshot the actuators used by the Python, C++ and Rust propagation loops.

Each collection already selects a distinct array layout, so its record class
identifies the kind without adding a tag to the numerical kernels. Only
dynamics inputs belong here. Device masks and controller setup stay separate.
"""

from __future__ import annotations

import math
import sys
from functools import lru_cache
from types import ModuleType
from typing import Any, NamedTuple, TypeVar

import numpy as np

from .validation import validate_wheel_misalignment, validate_wheel_torque

Vec3 = tuple[float, float, float]


class Wheel(NamedTuple):
    orientation: Vec3
    rotational_inertia: float
    max_torque: float
    max_momentum: float
    misalignment: Vec3
    bias: float
    noise: float


class Torquer(NamedTuple):
    orientation: Vec3
    max_dipole: float


class Thruster(NamedTuple):
    orientation: Vec3
    misalignment: Vec3
    position: Vec3
    thrust: float
    bias: float
    enabled: bool


_Record = TypeVar("_Record", Wheel, Torquer, Thruster)
_NAMES = {Wheel: "ReactionWheel", Torquer: "Magnetorquer", Thruster: "Thruster"}
_MODULES = (
    "GenADCS.backends.python.hardware.ADCS_subsystem.actuators",
    "GenADCS.backends.cpp.hardware.ADCS_subsystem._adcs_subsystem",
    "GenADCS.backends.rust.hardware.ADCS_subsystem._subsystem",
)


@lru_cache(maxsize=8)
def _registry(*modules: ModuleType) -> dict[type, type]:
    """Resolve exports only for loaded backends. Native extensions are optional."""
    registry: dict[type, type] = {}
    for module in modules:
        for schema, name in _NAMES.items():
            cls = getattr(module, name, None)
            if isinstance(cls, type):
                registry[cls] = schema
    return registry


def _field(device: object, label: str, field: str) -> Any:
    try:
        value = getattr(device, field)
    except AttributeError as exc:
        raise ValueError(f"{label} is missing required field {field}") from exc
    if field in ("orientation", "misalignment", "position"):
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (3,):
            raise ValueError(f"{label}.{field} must be a 3-vector")
        return tuple(vector.tolist())
    if field == "enabled":
        return bool(value)
    return float(value)


def lower_actuator(device: object, schema: type[_Record], index: int) -> _Record:
    """Copy the fields required by the requested collection, in schema order."""
    modules = (sys.modules.get(name) for name in _MODULES)
    registry = _registry(*(module for module in modules if module is not None))
    name = _NAMES[schema]
    label = f"{name}[{index}]"
    if registry.get(type(device)) is not schema:
        raise NotImplementedError(
            f"{label} cannot compile {type(device).__name__!r}. Use a built-in {name} "
            "instance. Subclass overrides do not run during simulation."
        )
    return schema(*(_field(device, label, field) for field in schema._fields))


def _axis(orientation: Vec3, label: str) -> np.ndarray:
    x, y, z = (float(value) for value in np.asarray(orientation, dtype=np.float64).reshape(3))
    norm = math.sqrt(x * x + y * y + z * z)
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"{label} orientation must be a nonzero finite vector")
    return np.array([x / norm, y / norm, z / norm], dtype=np.float64)


def reaction_wheel_axis(orientation: Vec3) -> np.ndarray:
    """Return the unit spin axis in body frame for a wheel ``orientation``."""
    return _axis(orientation, "reaction wheel")


def magnetorquer_axis(orientation: Vec3) -> np.ndarray:
    """Return the unit dipole axis in body frame for a magnetorquer ``orientation``."""
    return _axis(orientation, "magnetorquer")


def thruster_direction_with_misalignment(
    orientation: tuple[float, float, float],
    misalignment: tuple[float, float, float],
) -> np.ndarray:
    """Return the unit thrust direction in body frame with Euler misalignment."""
    axis = np.asarray(orientation, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("thruster orientation must be a nonzero finite vector")
    axis = axis / norm
    rx, ry, rz = (float(misalignment[0]), float(misalignment[1]), float(misalignment[2]))
    if rx == 0.0 and ry == 0.0 and rz == 0.0:
        return np.ascontiguousarray(axis)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    direction = rot_z @ (rot_y @ (rot_x @ axis))
    return np.ascontiguousarray(direction / np.linalg.norm(direction))


class ActuatorArrays(NamedTuple):
    wheel_axes: np.ndarray
    wheel_inertias: np.ndarray
    inverse_bus_inertia: np.ndarray
    wheel_commands: np.ndarray
    wheel_max_torque: np.ndarray
    wheel_max_momentum: np.ndarray
    mtq_axes: np.ndarray
    mtq_max_dipole: np.ndarray
    dipole_commands: np.ndarray
    thruster_axes: np.ndarray
    thruster_arms: np.ndarray
    thruster_thrust: np.ndarray
    thruster_enabled: np.ndarray


def prepare_actuators(
    adcs: Any, inertia: np.ndarray, center_of_mass: np.ndarray, *, is_model: bool
) -> ActuatorArrays:
    """Build fresh arrays for one plant or one independent estimator model."""
    wheels = [lower_actuator(w, Wheel, i) for i, w in enumerate(adcs.reaction_wheels)]
    validate_wheel_misalignment(wheels)
    validate_wheel_torque(wheels, is_model=is_model)
    axes = np.array([reaction_wheel_axis(w.orientation) for w in wheels]).reshape(-1, 3)
    inertias = np.array([w.rotational_inertia for w in wheels])
    torque = np.array([w.max_torque for w in wheels])
    momentum = np.array([w.max_momentum for w in wheels])
    for values in (inertias, torque, momentum):
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            raise ValueError("wheel axes, inertias and limits must be finite and valid")
    # Remove each rotor's spin inertia from the full spacecraft tensor.
    bus = inertia.copy()
    for axis, rotor in zip(axes, inertias):
        bus -= rotor * np.outer(axis, axis)
    if np.linalg.eigvalsh(bus).min() <= 0:
        raise ValueError("inertia excluding wheel rotors must be positive definite")

    mtqs = [lower_actuator(m, Torquer, i) for i, m in enumerate(adcs.magnetorquers)]
    dipole = np.array([m.max_dipole for m in mtqs])
    if not np.isfinite(dipole).all() or np.any(dipole <= 0.0):
        raise ValueError("max_dipole must be finite and positive")

    thrusters = [lower_actuator(t, Thruster, i) for i, t in enumerate(adcs.thrusters)]
    directions = [
        thruster_direction_with_misalignment(t.orientation, t.misalignment) for t in thrusters
    ]
    positions = np.array([t.position for t in thrusters]).reshape(-1, 3)
    return ActuatorArrays(
        wheel_axes=axes,
        wheel_inertias=inertias,
        inverse_bus_inertia=np.ascontiguousarray(np.linalg.inv(bus)),
        wheel_commands=np.zeros(len(wheels)),
        wheel_max_torque=torque,
        wheel_max_momentum=momentum,
        mtq_axes=np.array([magnetorquer_axis(m.orientation) for m in mtqs]).reshape(-1, 3),
        mtq_max_dipole=dipole,
        dipole_commands=np.zeros(len(mtqs)),
        thruster_axes=np.array(directions).reshape(-1, 3),
        thruster_arms=positions - center_of_mass,
        thruster_thrust=np.array([max(0.0, t.thrust + t.bias) for t in thrusters]),
        thruster_enabled=np.array([t.enabled for t in thrusters], dtype=np.bool_),
    )
