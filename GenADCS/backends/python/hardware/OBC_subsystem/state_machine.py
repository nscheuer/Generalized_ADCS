"""User-configurable hierarchical state machine for the OBC."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

from GenADCS.backends.shared.mission import Command, command_timeline, freeze_mapping, freeze_mask
from GenADCS.backends.shared.obc_puml import export_state_machine_puml, state_machine_to_puml
from GenADCS.backends.shared.renamed import accept_alt


def _check_condition_trigger(trigger: Any) -> Trigger:
    if not isinstance(trigger, Trigger):
        raise TypeError(f"expected Trigger, got {type(trigger).__name__}")
    if isinstance(trigger, (Telecommand, Completion, FDIRTriggered)):
        raise TypeError(
            f"{type(trigger).__name__} cannot be combined in boolean trigger expressions"
        )
    return trigger


class Trigger:
    """Base class for state-machine transition triggers."""

    def __and__(self, other: Trigger) -> And:
        a = _check_condition_trigger(self)
        b = _check_condition_trigger(other)
        items: list[Trigger] = []
        for item in (a, b):
            if isinstance(item, And):
                items.extend(item.triggers)
            else:
                items.append(item)
        return And(tuple(items))

    def __or__(self, other: Trigger) -> Or:
        a = _check_condition_trigger(self)
        b = _check_condition_trigger(other)
        items: list[Trigger] = []
        for item in (a, b):
            if isinstance(item, Or):
                items.extend(item.triggers)
            else:
                items.append(item)
        return Or(tuple(items))

    def __invert__(self) -> Trigger:
        _check_condition_trigger(self)
        return Not(self)


@dataclass(frozen=True, slots=True)
class And(Trigger):
    """Logical conjunction of two or more condition triggers."""

    triggers: tuple[Trigger, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "triggers", tuple(self.triggers))
        if len(self.triggers) < 2:
            raise ValueError("And requires at least 2 triggers")
        for tr in self.triggers:
            _check_condition_trigger(tr)


@dataclass(frozen=True, slots=True)
class Or(Trigger):
    """Logical disjunction of two or more condition triggers."""

    triggers: tuple[Trigger, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "triggers", tuple(self.triggers))
        if len(self.triggers) < 2:
            raise ValueError("Or requires at least 2 triggers")
        for tr in self.triggers:
            _check_condition_trigger(tr)


@dataclass(frozen=True, slots=True)
class Not(Trigger):
    """Logical negation of a condition trigger."""

    trigger: Trigger

    def __post_init__(self) -> None:
        _check_condition_trigger(self.trigger)

    def __invert__(self) -> Trigger:
        return self.trigger


@dataclass(frozen=True, slots=True)
class Unavailable(Trigger):
    """True only when the enclosed condition cannot yet be decided."""

    trigger: Trigger

    def __post_init__(self) -> None:
        _check_condition_trigger(self.trigger)


@dataclass(frozen=True, slots=True)
class Telecommand(Trigger):
    """Transition when the named telecommand arrives, optionally overriding ADCS goal or hardware."""

    command: str
    goal: Any = None
    sensors: Any = None
    actuators: Any = None

    def __post_init__(self) -> None:
        if not self.command:
            raise ValueError("telecommand name must be nonempty")
        object.__setattr__(self, "command", str.__str__(self.command))
        object.__setattr__(self, "sensors", freeze_mask(self.sensors))
        object.__setattr__(self, "actuators", freeze_mask(self.actuators))


@accept_alt
@dataclass(frozen=True, slots=True)
class InFOV(Trigger):
    """Require a target inside the off-nadir cone and a spacecraft at or above its local horizon.

    The local horizontal passes through the target at its specified height.

    Latitude and longitude are in degrees. ``alt_km`` is height above the WGS84 ellipsoid in km.
    """

    lat: float
    lon: float
    alt_km: float = 0.0
    max_off_nadir_deg: float = 45.0
    negate: bool = False
    goal: Any = None

    def __post_init__(self) -> None:
        if not all(map(math.isfinite, (self.lat, self.lon, self.alt_km, self.max_off_nadir_deg))):
            raise ValueError("InFOV parameters must be finite")
        if not -90.0 <= self.lat <= 90.0:
            raise ValueError("latitude must be between -90 and 90 degrees")
        if not -180.0 <= self.lon <= 180.0:
            raise ValueError("longitude must be between -180 and 180 degrees")
        if not 0.0 < self.max_off_nadir_deg <= 90.0:
            raise ValueError("max_off_nadir_deg must be in (0, 90]")

    def __invert__(self) -> InFOV:
        return InFOV(
            lat=self.lat,
            lon=self.lon,
            alt_km=self.alt_km,
            max_off_nadir_deg=self.max_off_nadir_deg,
            negate=not self.negate,
            goal=None,
        )


@dataclass(frozen=True, slots=True)
class Completion(Trigger):
    """Transition automatically when the source mode's ``duration`` elapses.

    The source mode needs a ``duration``. From a parent mode the parent's
    ``duration`` is used, counted from the entry of the parent; if the parent
    has none, every submode needs its own.
    """


@dataclass(frozen=True, slots=True)
class After(Trigger):
    """Transition automatically after ``duration`` seconds in the source mode.

    Each ``After`` has its own clock. It starts when the source mode is
    entered; from a parent mode it keeps running while the submodes switch.
    """

    duration: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration) or self.duration <= 0.0:
            raise ValueError("duration must be finite and positive seconds")


@dataclass(frozen=True, slots=True)
class FDIRTriggered(Trigger):
    """Transition when an FDIR monitor raises a fault (optional monitor filter)."""

    monitor: str | None = None


def _validate_nonneg_threshold(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} threshold must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class RateBelow(Trigger):
    """Transition when body angular rate magnitude ||w|| < threshold (rad/s)."""

    threshold: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.threshold, "RateBelow")


@dataclass(frozen=True, slots=True)
class RateAbove(Trigger):
    """Transition when body angular rate magnitude ||w|| > threshold (rad/s)."""

    threshold: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.threshold, "RateAbove")


@dataclass(frozen=True, slots=True)
class ACEBelow(Trigger):
    """Transition when Attitude Control Error (rad) < threshold."""

    threshold: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.threshold, "ACEBelow")


@dataclass(frozen=True, slots=True)
class ACEAbove(Trigger):
    """Transition when Attitude Control Error (rad) > threshold."""

    threshold: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.threshold, "ACEAbove")


@dataclass(frozen=True, slots=True)
class WheelAbove(Trigger):
    """Transition when reaction-wheel momentum norm ||h_rw|| > threshold (N m s).

    The condition cannot be evaluated if the state contains no wheel momenta:
    it does not fire, and neither does its negation.
    """

    threshold: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.threshold, "WheelAbove")


@dataclass(frozen=True, slots=True)
class WheelBelow(Trigger):
    """Transition when reaction-wheel momentum norm ||h_rw|| < threshold (N m s).

    The condition cannot be evaluated if the state contains no wheel momenta:
    it does not fire, and neither does its negation.
    """

    threshold: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.threshold, "WheelBelow")


@dataclass(frozen=True, slots=True)
class CovarianceAbove(Trigger):
    """Transition when estimator covariance trace(P) > threshold."""

    threshold: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.threshold, "CovarianceAbove")


@dataclass(frozen=True, slots=True)
class CovarianceBelow(Trigger):
    """Transition when estimator covariance trace(P) < threshold."""

    threshold: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.threshold, "CovarianceBelow")


@dataclass(frozen=True, slots=True)
class InEclipse(Trigger):
    """Transition when spacecraft is in Earth's shadow (umbra or penumbra)."""

    negate: bool = False

    def __invert__(self) -> InEclipse:
        return InEclipse(negate=not self.negate)


@dataclass(frozen=True, slots=True)
class HoldFor(Trigger):
    """Transition when ``trigger`` remains continuously true for ``duration`` seconds."""

    trigger: Trigger
    duration: float

    def __post_init__(self) -> None:
        _check_condition_trigger(self.trigger)
        if not math.isfinite(self.duration) or self.duration <= 0.0:
            raise ValueError("duration must be finite and positive seconds")


@dataclass(frozen=True, slots=True)
class MissionTimeAfter(Trigger):
    """Transition when simulation elapsed time >= ``time_s`` seconds."""

    time_s: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.time_s) or self.time_s < 0.0:
            raise ValueError("time_s must be finite and nonnegative seconds")


@accept_alt
@dataclass(frozen=True, slots=True)
class GroundStationElevationAbove(Trigger):
    """Test whether elevation above the WGS84 local tangent plane reaches ``min_el_deg``.

    Geodetic latitude and longitude are in degrees. ``alt_km`` is height above the WGS84 ellipsoid in km.
    """

    lat: float
    lon: float
    alt_km: float = 0.0
    min_el_deg: float = 5.0
    negate: bool = False

    def __post_init__(self) -> None:
        if not all(map(math.isfinite, (self.lat, self.lon, self.alt_km, self.min_el_deg))):
            raise ValueError("GroundStationElevationAbove parameters must be finite")
        if not -90.0 <= self.lat <= 90.0:
            raise ValueError("latitude must be between -90 and 90 degrees")
        if not -180.0 <= self.lon <= 180.0:
            raise ValueError("longitude must be between -180 and 180 degrees")
        if not 0.0 <= self.min_el_deg < 90.0:
            raise ValueError("min_el_deg must be in [0, 90)")

    def __invert__(self) -> GroundStationElevationAbove:
        return GroundStationElevationAbove(
            lat=self.lat,
            lon=self.lon,
            alt_km=self.alt_km,
            min_el_deg=self.min_el_deg,
            negate=not self.negate,
        )


def _validate_unit_boresight(boresight: tuple[float, float, float], name: str) -> None:
    if len(boresight) != 3 or not all(map(math.isfinite, boresight)):
        raise ValueError(f"{name} boresight must be 3 finite numbers")
    norm_sq = boresight[0] ** 2 + boresight[1] ** 2 + boresight[2] ** 2
    if norm_sq <= 0.0:
        raise ValueError(f"{name} boresight must be nonzero")


def _validate_angle_deg(angle_deg: float, name: str) -> None:
    if not math.isfinite(angle_deg) or not 0.0 <= angle_deg <= 180.0:
        raise ValueError(f"{name} angle must be in [0, 180] degrees")


@dataclass(frozen=True, slots=True)
class SunAngleBelow(Trigger):
    """Transition when angle between body ``boresight`` and Sun vector < ``max_deg``."""

    boresight: tuple[float, float, float]
    max_deg: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "boresight", tuple(self.boresight))
        _validate_unit_boresight(self.boresight, "SunAngleBelow")
        _validate_angle_deg(self.max_deg, "SunAngleBelow")


@dataclass(frozen=True, slots=True)
class SunAngleAbove(Trigger):
    """Transition when angle between body ``boresight`` and Sun vector > ``min_deg``."""

    boresight: tuple[float, float, float]
    min_deg: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "boresight", tuple(self.boresight))
        _validate_unit_boresight(self.boresight, "SunAngleAbove")
        _validate_angle_deg(self.min_deg, "SunAngleAbove")


@dataclass(frozen=True, slots=True)
class AltitudeBelow(Trigger):
    """Transition when spherical orbital altitude (||r|| - R_earth) < ``alt_m`` (m)."""

    alt_m: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.alt_m, "AltitudeBelow")


@dataclass(frozen=True, slots=True)
class AltitudeAbove(Trigger):
    """Transition when spherical orbital altitude (||r|| - R_earth) > ``alt_m`` (m)."""

    alt_m: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.alt_m, "AltitudeAbove")


@dataclass(frozen=True, slots=True)
class WheelSaturationBelow(Trigger):
    """Transition when max_i(||h_i|| / h_max_i) < ``fraction``."""

    fraction: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.fraction, "WheelSaturationBelow")


@dataclass(frozen=True, slots=True)
class WheelSaturationAbove(Trigger):
    """Transition when max_i(||h_i|| / h_max_i) > ``fraction``."""

    fraction: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.fraction, "WheelSaturationAbove")


@dataclass(frozen=True, slots=True)
class RateErrorBelow(Trigger):
    """Transition when angular rate tracking error ||w - w_ref|| < ``threshold`` (rad/s)."""

    threshold: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.threshold, "RateErrorBelow")


@dataclass(frozen=True, slots=True)
class RateErrorAbove(Trigger):
    """Transition when angular rate tracking error ||w - w_ref|| > ``threshold`` (rad/s)."""

    threshold: float

    def __post_init__(self) -> None:
        _validate_nonneg_threshold(self.threshold, "RateErrorAbove")


@dataclass(frozen=True, slots=True)
class EstimatorValid(Trigger):
    """True for a healthy solution.

    With explicit onboard inputs, ideal state access alone never counts as
    an estimate. Legacy runs also accept intentional estimator-free operation.
    """

    negate: bool = False

    def __invert__(self) -> EstimatorValid:
        return EstimatorValid(negate=not self.negate)


@dataclass(frozen=True, slots=True)
class EstimatorFailed(Trigger):
    """A solution was lost or a filter failed, pending a validated solution."""

    negate: bool = False

    def __invert__(self) -> EstimatorFailed:
        return EstimatorFailed(negate=not self.negate)


@dataclass(frozen=True, slots=True)
class Mode:
    """Operating mode (optionally containing nested submodes).

    With ``duration`` and ``auto_target`` the mode is left for ``auto_target``
    after ``duration`` seconds. On a mode with submodes the time counts from
    the entry of the parent and keeps running while the submodes switch.
    """

    name: str
    submodes: Sequence[Mode] = ()
    initial_submode: str | None = None
    duration: float | None = None
    auto_target: str | None = None
    bindings: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "submodes", tuple(self.submodes))
        object.__setattr__(self, "bindings", freeze_mapping(self.bindings))
        if not self.name or "." in self.name or "*" in self.name:
            raise ValueError(f"invalid mode name: {self.name!r}")
        # Store the same plain text as the native bindings. str(enum_member)
        # can include the class name instead of the underlying mode name.
        object.__setattr__(self, "name", str.__str__(self.name))
        if self.initial_submode is not None:
            object.__setattr__(self, "initial_submode", str.__str__(self.initial_submode))
        if self.auto_target is not None:
            object.__setattr__(self, "auto_target", str.__str__(self.auto_target))
        if self.duration is not None and (
            not math.isfinite(self.duration) or self.duration <= 0.0
        ):
            raise ValueError("mode duration must be finite and positive seconds")
        if self.submodes:
            names = [sub.name for sub in self.submodes]
            if len(set(names)) != len(names):
                raise ValueError(f"duplicate submode names in {self.name!r}")
            if self.initial_submode is None:
                object.__setattr__(self, "initial_submode", self.submodes[0].name)
            elif self.initial_submode not in names:
                raise ValueError(
                    f"initial_submode {self.initial_submode!r} not in {self.name!r}"
                )
        elif self.initial_submode is not None:
            raise ValueError("initial_submode requires submodes")


@dataclass(frozen=True, slots=True)
class Transition:
    """Directed transition between two mode paths (supports ``*`` wildcards)."""

    source: str
    target: str
    trigger: Trigger
    priority: int = 0

    def __post_init__(self) -> None:
        if not self.source or not self.target:
            raise ValueError("transition source and target must be nonempty")
        object.__setattr__(self, "source", str.__str__(self.source))
        object.__setattr__(self, "target", str.__str__(self.target))
        if not isinstance(self.trigger, Trigger):
            raise TypeError(f"invalid trigger: {type(self.trigger).__name__}")


@dataclass(frozen=True, slots=True)
class StateMachine:
    """Fixed OBC rules with a telecommand timeline editable before each run."""

    initial: str
    modes: Sequence[Mode]
    transitions: Sequence[Transition] = ()
    timeline: list[Command] = field(default_factory=list)

    def __post_init__(self) -> None:
        object.__setattr__(self, "modes", tuple(self.modes))
        object.__setattr__(self, "transitions", tuple(self.transitions))
        if not self.modes:
            raise ValueError("StateMachine requires at least one Mode")
        names = [mode.name for mode in self.modes]
        if len(set(names)) != len(names):
            raise ValueError("duplicate top-level mode names")
        if not self.initial:
            raise ValueError("initial mode must be nonempty")
        object.__setattr__(self, "initial", str.__str__(self.initial))
        object.__setattr__(self, "timeline", command_timeline(self.timeline))

    def to_puml(self, title: str | None = None) -> str:
        """Render this state machine as a PlantUML (.puml) state diagram."""
        return state_machine_to_puml(self, title=title)

    def export_puml(self, path: str | Path, title: str | None = None) -> Path:
        """Export this state machine as a PlantUML (.puml) file."""
        return export_state_machine_puml(self, path, title=title)
