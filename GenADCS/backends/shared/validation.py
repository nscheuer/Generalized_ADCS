"""Centralized configuration and backend capability validation for ``simulate()``.

Validates that all configured ADCS components, controller subcomponents,
goals, pointing boresights, and actuator parameters are supported by the
selected backend before propagation begins, raising descriptive
``NotImplementedError`` or ``ValueError`` exceptions rather than silently
falling back to default behaviour.
"""

from __future__ import annotations

import sys
import warnings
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
    pending = list(getattr(mission, "modes", ()) or ())
    seen: set[int] = set()
    while pending:
        mode = pending.pop()
        if id(mode) in seen:
            continue
        seen.add(id(mode))
        pending.extend(getattr(mode, "submodes", ()) or ())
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

    from GenADCS.backends.python.hardware import CustomEstimator

    machine = getattr(adcs, "state_machine", None)
    for mode in getattr(machine, "modes", ()) or ():
        if isinstance(getattr(mode, "estimator", None), CustomEstimator):
            raise NotImplementedError(
                "Attach CustomEstimator to ADCSSubsystem and let modes inherit it"
            )

    if backend in ("C", "Rust"):
        if isinstance(getattr(adcs, "estimator", None), CustomEstimator):
            raise NotImplementedError("CustomEstimator is supported only on the Python backend")
        for ctrl in _iter_controllers_from_adcs(adcs):
            _validate_native_controller(ctrl, backend)
        obc = getattr(satellite, "obc", None)
        for goal in _iter_goals_from_adcs(adcs, obc):
            _validate_native_goal(goal, backend)


def is_builtin_dynamics_model(model: object, supported: frozenset[str]) -> bool:
    """Accept an exact built-in class from any available backend.

    Native dispatch uses the same names for Python, C++ and Rust. Check
    identity against the loaded exports without importing optional backends.
    """
    cls = type(model)
    return cls.__name__ in supported and any(
        getattr(sys.modules.get(f"GenADCS.backends.{backend}.dynamics"), cls.__name__, None) is cls
        for backend in ("python", "cpp", "rust")
    )


def warn_if_j_gravity_unused(environment: Any, dynamics: Any, solver: Any = None) -> None:
    r"""Warn when ``environment.j_gravity`` is set but nothing applies it.

    ``Environment.j_gravity`` only supplies the zonal coefficients that a
    ``ZonalForceModel`` reads when it is built. The propagators apply zonal
    gravity only through a ``ZonalForceModel`` in ``dynamics.forces``, so
    ``j_gravity`` alone leaves the orbit two-body.

    :param environment: Simulation environment.
    :type environment: Any
    :param dynamics: One dynamics configuration, or one per satellite.
    :type dynamics: Any
    :param solver: Solver. A split solver advances a Keplerian orbit and takes
        no orbit forces, so it does not warn.
    :type solver: Any
    """
    if getattr(environment, "j_gravity", None) is None:
        return
    if type(solver).__name__ == "Solver" and getattr(solver, "coupled", None) is None:
        return
    configs = dynamics if isinstance(dynamics, (list, tuple)) else (dynamics,)
    for config in configs:
        forces = getattr(config, "forces", None) or ()
        if not any(type(model).__name__ == "ZonalForceModel" for model in forces):
            warnings.warn(
                "Environment.j_gravity is set, but dynamics.forces has no ZonalForceModel, "
                "so no zonal gravity is applied and the orbit is two-body. j_gravity only "
                "supplies the coefficients: add ZonalForceModel(satellite.geometry, "
                "environment) to dynamics.forces.",
                UserWarning,
                stacklevel=3,
            )
            return
