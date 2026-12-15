"""Centralized configuration and backend capability validation for ``simulate()``.

Validates that all configured ADCS components, controller subcomponents,
goals, pointing boresights, and actuator parameters are supported by the
selected backend before propagation begins, raising descriptive
``NotImplementedError`` or ``ValueError`` exceptions rather than silently
falling back to default behaviour.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_NATIVE_GOALS = frozenset({
    "NoGoal",
    "NadirGoal",
    "ZenithGoal",
    "AlongTrackGoal",
    "CrossTrackGoal",
    "VelocityGoal",
    "SunGoal",
    "QuaternionGoal",
    "AngularRateGoal",
    "VectorGoal",
    "TwoVectorGoal",
    "CoordinateGoal",
    "CoordinateFMCGoal",
    "BFieldGoal",
    "AntiBFieldGoal",
    "PerpBFieldGoal",
})

_NATIVE_CONTROLLERS = frozenset({
    "NoController",
    "BDot",
    "BCross",
    "Lovera",
    "Wisniewski",
    "MagSpin",
    "AttitudeController",
})

_NATIVE_ALLOCATORS = frozenset({
    "L2Allocator",
    "LInfinityAllocator",
    "LPAllocator",
    "QPAllocator",
})

_NATIVE_FEEDBACKS = frozenset({
    "MRPFeedbackLinearized",
    "QuaternionPD",
})

_NATIVE_FEEDFORWARDS = frozenset({
    "Passthrough",
})

_NATIVE_DESATURATIONS = frozenset({
    "NoDesaturation",
    "HoganSchaubManagement",
})


def _type_name(obj: Any) -> str:
    return type(obj).__name__


def _obc_modes(mission: Any) -> list[Any]:
    """Visit nested modes once, including parents with overridden bindings."""
    modes: list[Any] = []
    pending = list(getattr(mission, "modes", ()) or ())
    seen: set[int] = set()
    while pending:
        mode = pending.pop()
        if id(mode) in seen:
            continue
        seen.add(id(mode))
        pending.extend(getattr(mode, "submodes", ()) or ())
        modes.append(mode)
    return modes


def _validate_obc_bindings(obc: Any, backend: str) -> None:
    """Validate the ADCS value while leaving custom binding metadata intact."""
    import warnings

    from GenADCS.backends.python.hardware.ADCS_subsystem.goals import Goal

    mission = getattr(obc, "state_machine", None)
    if mission is None:
        return
    hints = {
        "actuator": "actuators",
        "sensor": "sensors",
        "goal": "adcs",
        "actuators": "actuators",
        "sensors": "sensors",
        "adcs": "adcs",
    }
    for mode in _obc_modes(mission):
        bindings = getattr(mode, "bindings", None) or {}
        for key in bindings:
            suggestion = hints.get(key.lower()) if isinstance(key, str) else None
            if suggestion and suggestion != key:
                warnings.warn(
                    f"OBC mode {mode.name!r} ignores binding {key!r}. "
                    f"Use {suggestion!r} to control the simulation.",
                    UserWarning,
                    stacklevel=3,
                )
        value = bindings.get("adcs")
        if value is None or isinstance(value, str):
            continue
        message = f"OBC mode {mode.name!r} needs a mode name, goal or (name, goal) for 'adcs'"
        if isinstance(value, tuple):
            if len(value) != 2 or not isinstance(value[0], str):
                raise ValueError(message)
            value = value[1]
            if value is None:
                continue
        if isinstance(value, Goal) or (backend != "Python" and _type_name(value) in _NATIVE_GOALS):
            continue
        raise ValueError(message)


def _iter_goals_from_adcs(adcs: Any, obc: Any) -> list[Any]:
    """Visit goals that the ADCS and OBC runtimes register before integration."""
    goals: list[Any] = []

    def add(goal: Any) -> None:
        if goal is not None:
            goals.append(goal)

    machine = getattr(adcs, "state_machine", None)
    for mode in getattr(machine, "modes", ()) or ():
        add(getattr(mode, "goal", None))
    for _, item in getattr(machine, "timeline", ()) or ():
        if not isinstance(item, str):
            add(item)

    mission = getattr(obc, "state_machine", None)
    if mission is None:
        return goals
    # Both native adapters convert parent bindings even when every child
    # supplies an override. A bare string selects a mode, never a goal.
    for mode in _obc_modes(mission):
        binding = (getattr(mode, "bindings", None) or {}).get("adcs")
        if isinstance(binding, tuple) and len(binding) == 2:
            add(binding[1])
        elif not isinstance(binding, str):
            add(binding)
    for transition in getattr(mission, "transitions", ()) or ():
        add(getattr(getattr(transition, "trigger", None), "goal", None))
    for owner in (mission, obc):
        for entry in getattr(owner, "timeline", ()) or ():
            if len(entry) == 3:
                add(entry[2])
    return goals


def _iter_controllers_from_adcs(adcs: Any) -> list[Any]:
    """Collect all Controller objects referenced by ADCS or its state machine."""
    controllers: list[Any] = []
    ctrl = getattr(adcs, "controller", None)
    if ctrl is not None:
        controllers.append(ctrl)
    sm = getattr(adcs, "state_machine", None)
    if sm is not None:
        for mode in getattr(sm, "modes", ()) or ():
            c = getattr(mode, "controller", None)
            if c is not None:
                controllers.append(c)
    return controllers


def _validate_magnetorquers(adcs: Any, backend: str) -> None:
    """Reject magnetorquer noise, bias, or misalignment (unsupported on all backends)."""
    for idx, mtq in enumerate(getattr(adcs, "magnetorquers", ()) or ()):
        noise = float(getattr(mtq, "noise", 0.0))
        bias = float(getattr(mtq, "bias", 0.0))
        misalignment = getattr(mtq, "misalignment", (0.0, 0.0, 0.0))
        if noise != 0.0:
            raise NotImplementedError(
                f"Magnetorquer[{idx}] has non-zero noise ({noise}), which is not "
                f"implemented in the {backend} backend."
            )
        if bias != 0.0:
            raise NotImplementedError(
                f"Magnetorquer[{idx}] has non-zero bias ({bias}), which is not "
                f"implemented in the {backend} backend."
            )
        if any(float(x) != 0.0 for x in misalignment):
            raise NotImplementedError(
                f"Magnetorquer[{idx}] has non-zero misalignment ({misalignment}), "
                f"which is not implemented in the {backend} backend."
            )


def _validate_native_controller(ctrl: Any, backend: str) -> None:
    """Validate that a controller and its subcomponents are supported on C/Rust."""
    cname = _type_name(ctrl)
    if cname not in _NATIVE_CONTROLLERS:
        raise NotImplementedError(
            f"Controller {cname!r} is not supported on the {backend} backend "
            f"(supported: {sorted(_NATIVE_CONTROLLERS)})."
        )
    if cname != "AttitudeController":
        return

    fb = getattr(ctrl, "feedback", None)
    if fb is not None and _type_name(fb) not in _NATIVE_FEEDBACKS:
        raise NotImplementedError(
            f"Feedback {_type_name(fb)!r} is not supported on the {backend} backend "
            f"(supported: {sorted(_NATIVE_FEEDBACKS)})."
        )

    ff = getattr(ctrl, "feedforward", None)
    if ff is not None and _type_name(ff) not in _NATIVE_FEEDFORWARDS:
        raise NotImplementedError(
            f"Feedforward {_type_name(ff)!r} is not supported on the {backend} backend "
            f"(supported: {sorted(_NATIVE_FEEDFORWARDS)})."
        )

    alloc = getattr(ctrl, "allocator", None)
    if alloc is not None and _type_name(alloc) not in _NATIVE_ALLOCATORS:
        raise NotImplementedError(
            f"Allocator {_type_name(alloc)!r} is not supported on the {backend} backend "
            f"(supported: {sorted(_NATIVE_ALLOCATORS)})."
        )

    desat = getattr(ctrl, "desaturation", None)
    if desat is not None and _type_name(desat) not in _NATIVE_DESATURATIONS:
        raise NotImplementedError(
            f"Desaturation {_type_name(desat)!r} is not supported on the {backend} backend "
            f"(supported: {sorted(_NATIVE_DESATURATIONS)})."
        )


def _validate_native_goal(goal: Any, backend: str) -> None:
    """Validate that a goal is supported on C/Rust."""
    gname = _type_name(goal)
    if gname not in _NATIVE_GOALS:
        raise NotImplementedError(
            f"Goal {gname!r} is not supported on the {backend} backend "
            f"(supported: {sorted(_NATIVE_GOALS)})."
        )


def validate_simulation_config(
    satellite: Any,
    backend: str,
) -> None:
    """Validate simulation configuration against ``backend`` capabilities.

    Parameters
    ----------
    satellite:
        Satellite configuration object containing ``adcs`` (and optionally ``obc``).
    backend:
        Normalized backend name (``"Python"``, ``"C"``, or ``"Rust"``).
    """
    adcs = getattr(satellite, "adcs", None)
    if adcs is None:
        return

    _validate_magnetorquers(adcs, backend)
    _validate_obc_bindings(getattr(satellite, "obc", None), backend)

    if backend in ("C", "Rust"):
        for ctrl in _iter_controllers_from_adcs(adcs):
            _validate_native_controller(ctrl, backend)
        obc = getattr(satellite, "obc", None)
        for goal in _iter_goals_from_adcs(adcs, obc):
            _validate_native_goal(goal, backend)
