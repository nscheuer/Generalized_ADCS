"""Built-in goal identities and immutable setup records shared by the three simulators.

Constructors resolve defaults. Translation snapshots the configured fields
without evaluating a reference or retaining a mutable array.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from types import ModuleType
from typing import Any, NamedTuple

import numpy as np

from GenADCS.backends.shared._runtime_spec import (
    GOAL_NONE,
    GOAL_NADIR,
    GOAL_ZENITH,
    GOAL_ALONG_TRACK,
    GOAL_CROSS_TRACK,
    GOAL_VELOCITY,
    GOAL_SUN,
    GOAL_COORDINATE,
    GOAL_COORDINATE_FMC,
    GOAL_QUATERNION,
    GOAL_ANGULAR_RATE,
    GOAL_VECTOR,
    GOAL_TWO_VECTOR,
    GOAL_BFIELD,
    GOAL_ANTI_BFIELD,
    GOAL_PERP_BFIELD,
)

Vec3 = tuple[float, float, float]


class Inactive(NamedTuple):
    kind: int


class Pointing(NamedTuple):
    kind: int
    boresight: Vec3
    constrain_roll: bool


class Sun(NamedTuple):
    kind: int
    boresight: Vec3
    constrain_roll: bool
    roll_reference: str


class Coordinate(NamedTuple):
    kind: int
    lat_deg: float
    lon_deg: float
    alt_km: float
    boresight: Vec3
    constrain_roll: bool


class ForwardMotion(NamedTuple):
    kind: int
    lat_deg: float
    lon_deg: float
    alt_km: float
    fmc_level: float
    max_off_nadir_deg: float
    constrain_roll: bool


class Attitude(NamedTuple):
    kind: int
    quaternion: tuple[float, float, float, float]
    rate: Vec3


class Rate(NamedTuple):
    kind: int
    rate: Vec3


class Axis(NamedTuple):
    kind: int
    inertial_vector: Vec3
    body_axis: Vec3
    inertial_roll: Vec3 | None
    body_roll: Vec3 | None
    constrain_roll: bool


class Triad(NamedTuple):
    kind: int
    inertial_first: Vec3
    inertial_second: Vec3
    body_first: Vec3
    body_second: Vec3


GoalRecord = Inactive | Pointing | Sun | Coordinate | ForwardMotion | Attitude | Rate | Axis | Triad


class GoalSpec(NamedTuple):
    name: str
    schema: type[GoalRecord]


# Names select exports when building the registry. Only the class object can
# select a schema at runtime, including when a subclass reuses a built-in name.
SPECS = {
    GOAL_NONE: GoalSpec("NoGoal", Inactive),
    GOAL_NADIR: GoalSpec("NadirGoal", Pointing),
    GOAL_ZENITH: GoalSpec("ZenithGoal", Pointing),
    GOAL_ALONG_TRACK: GoalSpec("AlongTrackGoal", Pointing),
    GOAL_CROSS_TRACK: GoalSpec("CrossTrackGoal", Pointing),
    GOAL_VELOCITY: GoalSpec("VelocityGoal", Pointing),
    GOAL_SUN: GoalSpec("SunGoal", Sun),
    GOAL_COORDINATE: GoalSpec("CoordinateGoal", Coordinate),
    GOAL_COORDINATE_FMC: GoalSpec("CoordinateFMCGoal", ForwardMotion),
    GOAL_QUATERNION: GoalSpec("QuaternionGoal", Attitude),
    GOAL_ANGULAR_RATE: GoalSpec("AngularRateGoal", Rate),
    GOAL_VECTOR: GoalSpec("VectorGoal", Axis),
    GOAL_TWO_VECTOR: GoalSpec("TwoVectorGoal", Triad),
    GOAL_BFIELD: GoalSpec("BFieldGoal", Pointing),
    GOAL_ANTI_BFIELD: GoalSpec("AntiBFieldGoal", Pointing),
    GOAL_PERP_BFIELD: GoalSpec("PerpBFieldGoal", Pointing),
}

_MODULES = (
    "GenADCS.backends.python.hardware.ADCS_subsystem.goals",
    "GenADCS.backends.cpp.hardware.ADCS_subsystem._adcs_subsystem",
    "GenADCS.backends.rust.hardware.ADCS_subsystem._subsystem",
)


@lru_cache(maxsize=8)
def _registry(*modules: ModuleType) -> dict[type, int]:
    registry: dict[type, int] = {}
    for module in modules:
        for kind, spec in SPECS.items():
            cls = getattr(module, spec.name, None)
            if isinstance(cls, type):
                registry[cls] = kind
    return registry


def goal_kind(goal: object) -> int:
    """Resolve an exact exported class without importing optional native modules."""
    if goal is None:
        return GOAL_NONE
    modules = (sys.modules.get(name) for name in _MODULES)
    loaded = (module for module in modules if module is not None)
    kind = _registry(*loaded).get(type(goal))
    if kind is None:
        supported = ", ".join(spec.name for spec in SPECS.values())
        raise NotImplementedError(
            f"Goal {type(goal).__name__!r} cannot be compiled. Use a built-in goal class "
            f"({supported}). Subclass reference overrides do not run during simulation."
        )
    return kind


def _field(goal: Any, field: str) -> Any:
    # Bind the private spelling here only. Native readers use the public record.
    attr = "_boresight" if field == "boresight" else field
    try:
        value = getattr(goal, attr)
    except AttributeError as exc:
        raise ValueError(f"{type(goal).__name__} is missing required field {attr}") from exc
    if field == "constrain_roll":
        if not isinstance(value, bool):
            raise ValueError("constrain_roll must be a bool")
        return value
    if field == "roll_reference":
        if value not in ("along_track", "orbit_normal"):
            raise ValueError("invalid SunGoal roll_reference")
        return value
    if field in ("lat_deg", "lon_deg", "alt_km", "fmc_level", "max_off_nadir_deg"):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError(f"{field} must be finite")
        return number
    if field in ("inertial_roll", "body_roll") and value is None and not goal.constrain_roll:
        return None
    width = 4 if field == "quaternion" else 3
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (width,) or not np.isfinite(vector).all():
        raise ValueError(f"{attr} must be a finite {width}-element vector")
    return tuple(vector.tolist())


def lower_goal(goal: object) -> GoalRecord:
    """Snapshot a configured goal before the integration loop starts."""
    kind = goal_kind(goal)
    schema = SPECS[kind].schema
    return schema(kind, *(_field(goal, name) for name in schema._fields[1:]))
