"""Flight-software state sources, independent of hardware calibration."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from . import goal_records
from .mission import trigger_kind

Source = Literal["estimated", "ideal"]


@dataclass(frozen=True, slots=True, kw_only=True)
class OnboardInputs:
    """Select the information available to flight software during a run.

    "estimated" requests the onboard solution. "ideal" explicitly supplies
    the corresponding simulated state, independently for each signal.
    The orbit selection takes precedence over use_estimated_orbit.
    Hardware calibration remains a separate model_satellite argument.

    on_missing="raise" stops a run that requires an unavailable input.
    "inhibit" suppresses dependent actions. Choose wheel_momentum="measured" for
    per-wheel speed sensors or "ideal" for direct rotor momentum.
    """

    attitude: Source = "estimated"
    angular_rate: Source = "estimated"
    orbit: Source = "estimated"
    wheel_momentum: Literal["ideal", "measured"] | None = None
    on_missing: Literal["raise", "inhibit"] = "raise"

    def __post_init__(self) -> None:
        for name in ("attitude", "angular_rate", "orbit"):
            value = getattr(self, name)
            if type(value) is not str or value not in ("estimated", "ideal"):
                raise ValueError(f"{name} must be 'estimated' or 'ideal'")
        if self.wheel_momentum is not None and (
            type(self.wheel_momentum) is not str or self.wheel_momentum not in ("ideal", "measured")
        ):
            raise ValueError("wheel_momentum must be None, 'ideal' or 'measured'")
        if type(self.on_missing) is not str or self.on_missing not in ("raise", "inhibit"):
            raise ValueError("on_missing must be 'raise' or 'inhibit'")


class _LegacyInputs(Enum):
    # Only old saved runs lack a source selection. This token survives
    # copying and nested fleet dispatch without changing other simulations.
    REPLAY = "pre-policy run"


LEGACY_INPUTS = _LegacyInputs.REPLAY
DEFAULT_INPUTS = OnboardInputs()
SingleInputs = OnboardInputs | _LegacyInputs | None
FleetInputs = SingleInputs | list[OnboardInputs] | tuple[OnboardInputs, ...]


def member_inputs(inputs: FleetInputs, count: int) -> list[SingleInputs]:
    """Normalize one broadcast value or one explicit selection per member."""
    if inputs is LEGACY_INPUTS or inputs is None or isinstance(inputs, OnboardInputs):
        return [inputs] * count
    if not isinstance(inputs, (list, tuple)):
        raise TypeError("onboard_inputs must be OnboardInputs or a list or tuple of them")
    if len(inputs) != count:
        raise ValueError(f"expected {count} onboard_inputs entries, got {len(inputs)}")
    if any(not isinstance(item, OnboardInputs) for item in inputs):
        raise TypeError("each onboard_inputs entry must be OnboardInputs")
    return list(inputs)


class _ADCSView:
    """Keep device identity and change only this run's navigation selection."""

    def __init__(self, adcs: Any, policy: OnboardInputs) -> None:
        self._adcs = adcs
        self.use_estimated_orbit = policy.orbit == "estimated"

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adcs, name)


class _FlightView:
    def __init__(self, satellite: Any, policy: OnboardInputs, member: int) -> None:
        self._satellite = satellite
        self._onboard_member = member
        self._onboard_inputs = policy
        self._wheel_speed_config = (
            _measured_wheels(satellite) if policy.wheel_momentum == "measured" else None
        )
        self.adcs = _ADCSView(satellite.adcs, policy)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._satellite, name)


def _controller_kind(controller: Any) -> str:
    """Dispatch accepts subclasses of the Python callback, unlike built-in laws."""
    from GenADCS.backends.python.hardware import CustomController

    if isinstance(controller, CustomController):
        return "CustomController"
    return type(controller).__name__


def _predicts_wheels(estimator: Any) -> bool:
    """Only rigid-body prediction consumes wheels. Determinations and callbacks do not."""
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.base import (
        AttitudeEstimator,
        AttitudeFilter,
    )

    if getattr(estimator, "propagation", None) != "dynamics":
        return False
    if isinstance(estimator, AttitudeEstimator):
        return isinstance(estimator, AttitudeFilter)
    return type(estimator).__name__ not in ("AttitudeQUEST", "AttitudeTRIAD", "AttitudeREQUEST")


def _measured_wheels(satellite: Any):
    """Pack actual rotor inertias after dispersion, independently of the onboard model."""
    from .wheel_speed import speed_config

    adcs = satellite.adcs
    config = speed_config(adcs.reaction_wheels)
    if not len(config):
        return None
    modes = getattr(getattr(adcs, "state_machine", None), "modes", ())
    for mode in modes or (adcs,):
        estimator = getattr(mode, "estimator", None) or adcs.estimator
        if not _predicts_wheels(estimator):
            continue
        if not config[:, 1].all():
            raise ValueError("Dynamics estimation needs an enabled speed sensor on every wheel")
        # These filters difference endpoint momenta to infer delivered impulse.
        # Differencing encoder noise introduces time-correlated errors. Never
        # silently substitute physical momentum or treat it as measured torque.
        if any(
            getattr(estimator, field, False)
            for field in (
                "estimate_inertia",
                "estimate_residual_dipole",
                "estimate_external_torque",
            )
        ):
            raise ValueError(
                "Measured wheel speed is unsupported for filters inferring delivered impulse "
                "while estimating inertia, residual dipole or external torque"
            )
    return config


def _wheel_consumer(satellite: Any) -> str | None:
    """Identify consumers for which no independent telemetry source exists yet."""
    from GenADCS.backends.python.hardware import WheelSaturationMonitor

    adcs = satellite.adcs
    if not adcs.reaction_wheels:
        return None
    machine = getattr(adcs, "state_machine", None)
    for mode in machine.modes if machine is not None else (adcs,):
        ctrl = getattr(mode, "controller", None)
        kind = _controller_kind(ctrl)
        if kind in ("AttitudeController", "CustomController") or getattr(
            ctrl, "gyro_compensation", False
        ):
            return kind
        estimator = getattr(mode, "estimator", None) or adcs.estimator
        if _predicts_wheels(estimator):
            return type(estimator).__name__
    obc = getattr(satellite, "obc", None)
    mission = getattr(obc, "state_machine", None)
    if mission is None:
        return None
    monitors = getattr(getattr(obc, "fdir", None), "monitors", ())
    if any(
        isinstance(m, WheelSaturationMonitor) or type(m).__name__ == "WheelSaturationMonitor"
        for m in monitors
    ):
        return "WheelSaturationMonitor"
    pending: list[Any] = [tr.trigger for tr in mission.transitions]
    while pending:
        condition = pending.pop()
        name = trigger_kind(condition)
        if name in ("WheelAbove", "WheelBelow", "WheelSaturationAbove", "WheelSaturationBelow"):
            return name
        pending.extend(getattr(condition, "triggers", ()))
        if hasattr(condition, "trigger"):
            pending.append(condition.trigger)
    return None


def _check_initial_controller(satellite: Any, policy: OnboardInputs, member: int) -> None:
    """Validate fixed startup dependencies. Resolve overrides at their actual tick."""
    adcs = satellite.adcs
    sm = getattr(adcs, "state_machine", None)
    if getattr(getattr(satellite, "obc", None), "state_machine", None) is not None:
        return
    if sm is not None and any(time <= 0 for time, _ in sm.timeline):
        return
    mode = next(m for m in sm.modes if m.name == sm.initial) if sm is not None else adcs
    ctrl = getattr(mode, "controller", None)
    kind = _controller_kind(ctrl)
    if ctrl is None or kind in ("NoController", "BDot", "BCross"):
        return
    goal = goal_records.goal_kind(getattr(mode, "goal", None))
    missing: list[str] = []
    if getattr(mode, "estimator", None) is None and adcs.estimator is None:
        if policy.attitude == "estimated" and (
            goal not in (goal_records.GOAL_NONE, goal_records.GOAL_ANGULAR_RATE)
            or kind == "CustomController"
        ):
            missing.append("attitude")
        if policy.angular_rate == "estimated":
            missing.append("angular_rate")
    if (
        policy.orbit == "estimated"
        and getattr(adcs, "orbit_estimator", None) is None
        and goal
        not in (
            goal_records.GOAL_NONE,
            goal_records.GOAL_ANGULAR_RATE,
            goal_records.GOAL_QUATERNION,
            goal_records.GOAL_VECTOR,
            goal_records.GOAL_TWO_VECTOR,
        )
    ):
        missing.append("orbit")
    if missing:
        raise ValueError(
            f"sat_{member:03d}, t=0 s, ADCS mode {getattr(mode, 'name', 'default')}: "
            f"{kind} needs {', '.join(missing)}. Configure an estimator or select an ideal input."
        )


_member_number = ContextVar("onboard_member", default=0)


@contextmanager
def member_scope(member: int) -> Iterator[None]:
    """Preserve the fleet index through single-member split and DOP853 calls."""
    token = _member_number.set(member)
    try:
        yield
    finally:
        _member_number.reset(token)


def flight_view(satellite: Any, inputs: SingleInputs, member: int | None = None) -> Any:
    """A per-integration view, created after resolving all calibration identities."""
    if inputs is LEGACY_INPUTS:
        return satellite
    if inputs is None:
        inputs = DEFAULT_INPUTS
    if not isinstance(inputs, OnboardInputs):
        raise TypeError("onboard_inputs must be OnboardInputs")
    if member is None:
        member = _member_number.get()
    if inputs.on_missing == "raise":
        _check_initial_controller(satellite, inputs, member)
    if inputs.wheel_momentum is None:
        consumer = _wheel_consumer(satellite)
        if consumer:
            raise ValueError(
                f"sat_{member:03d}: {consumer} needs wheel telemetry. "
                "Select wheel_momentum='ideal' in OnboardInputs or configure measured wheel speeds."
            )
    return _FlightView(satellite, inputs, member)
