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
    """Collect all Goal objects referenced by ADCS state machine, timeline, or OBC."""
    goals: list[Any] = []
    sm = getattr(adcs, "state_machine", None)
    if sm is not None:
        for mode in getattr(sm, "modes", ()) or ():
            g = getattr(mode, "goal", None)
            if g is not None:
                goals.append(g)
        for trig in getattr(sm, "triggers", ()) or ():
            g = getattr(trig, "goal", None)
            if g is not None:
                goals.append(g)
        for trans in getattr(sm, "transitions", ()) or ():
            g = getattr(trans, "goal", None)
            if g is not None:
                goals.append(g)
        for entry in getattr(sm, "adcs_timeline", ()) or ():
            if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                goals.append(entry[1])
    if obc is not None:
        for st in getattr(obc, "states", ()) or ():
            g = getattr(st, "adcs_goal", None)
            if g is not None:
                goals.append(g)
        for tc in getattr(obc, "telecommands", ()) or ():
            g = getattr(tc, "goal", None)
            if g is not None:
                goals.append(g)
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

    if backend in ("C", "Rust"):
        for ctrl in _iter_controllers_from_adcs(adcs):
            _validate_native_controller(ctrl, backend)
        obc = getattr(satellite, "obc", None)
        for goal in _iter_goals_from_adcs(adcs, obc):
            _validate_native_goal(goal, backend)


_MODEL_DEVICE_GROUPS = ("sensors", "reaction_wheels", "magnetorquers", "thrusters")


def validate_model_satellite(satellite: Any, model: Any, backend: str = "Python") -> None:
    """Check that ``model`` describes the same devices as ``satellite``.

    A model satellite is the hardware the controller and estimator assume.
    Its geometry and every device parameter may differ from the truth
    ``satellite``, but it must list the same sensors, reaction wheels,
    magnetorquers and thrusters, in the same order, with the same classes
    and names: readings, commands and state-machine hardware masks address
    devices by position and name. ``None`` (no model) always passes.

    :raises TypeError: if ``model`` has no ``geometry`` or ``adcs``.
    :raises ValueError: naming the first device that does not match.
    """
    if model is None or model is satellite:
        return
    model_adcs = getattr(model, "adcs", None)
    if model_adcs is None or getattr(model, "geometry", None) is None:
        raise TypeError("model_satellite must be a Satellite with geometry and adcs")
    truth_adcs = getattr(satellite, "adcs", None)
    for group in _MODEL_DEVICE_GROUPS:
        truth = tuple(getattr(truth_adcs, group, ()) or ())
        modeled = tuple(getattr(model_adcs, group, ()) or ())
        if len(modeled) != len(truth):
            raise ValueError(
                f"model_satellite has {len(modeled)} {group}; the satellite has {len(truth)}"
            )
        for index, (device, model_device) in enumerate(zip(truth, modeled)):
            if _type_name(model_device) != _type_name(device):
                raise ValueError(
                    f"model_satellite {group}[{index}] is a {_type_name(model_device)}; "
                    f"the satellite's is a {_type_name(device)}"
                )
            name = getattr(device, "name", None)
            model_name = getattr(model_device, "name", None)
            if model_name != name:
                raise ValueError(
                    f"model_satellite {group}[{index}] is named {model_name!r}; "
                    f"the satellite's is named {name!r}"
                )
    _validate_magnetorquers(model_adcs, backend)


def normalize_model_satellites(model_satellites: Any, satellites: list[Any]) -> list[Any]:
    """Broadcast ``model_satellites`` to one entry (or ``None``) per satellite."""
    count = len(satellites)
    if model_satellites is None:
        return [None] * count
    if hasattr(model_satellites, "adcs"):
        return [model_satellites] * count
    models = list(model_satellites)
    if len(models) != count:
        raise ValueError(
            f"expected {count} model satellites to match states, got {len(models)}"
        )
    return models


def run_estimators(adcs: Any) -> list[Any]:
    """The attitude estimator objects of a run, in estimator-table order.

    The subsystem estimator first, then each ADCS mode's estimator, an object
    once (by identity). A mode without its own estimator adds none.
    """
    found: list[Any] = []

    def add(estimator: Any) -> None:
        if estimator is None or not hasattr(estimator, "prepare"):
            return
        if not any(known is estimator for known in found):
            found.append(estimator)

    add(getattr(adcs, "estimator", None))
    machine = getattr(adcs, "state_machine", None)
    for mode in getattr(machine, "modes", ()) or ():
        add(getattr(mode, "estimator", None))
    return found


def resolve_estimator_models(
    satellite: Any,
    model_satellite: Any = None,
    estimator_models: Any = None,
    backend: str = "Python",
) -> list[tuple[Any, Any]]:
    """One ``(estimator, model satellite or None)`` pair per estimator of the run.

    Every estimator owns its model. ``model_satellite`` is the model of each
    estimator that ``estimator_models`` does not name. ``estimator_models``
    is a mapping or an iterable of ``(estimator, model)`` pairs; an estimator
    is named by the object itself (``adcs.estimator`` or a mode's
    ``estimator``), and a ``None`` model means the truth satellite. Each
    model is checked with :func:`validate_model_satellite`.

    :raises ValueError: if a pair names an object that is not an estimator of
        the run, or names one twice.
    """
    validate_model_satellite(satellite, model_satellite, backend)
    estimators = run_estimators(getattr(satellite, "adcs", None))
    models = [None if model_satellite is satellite else model_satellite] * len(estimators)
    if estimator_models is None:
        return list(zip(estimators, models))
    pairs = estimator_models.items() if hasattr(estimator_models, "items") else estimator_models
    named: list[Any] = []
    for pair in pairs:
        try:
            estimator, model = pair
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "estimator_models must be a mapping or (estimator, model satellite) pairs"
            ) from exc
        index = next((i for i, known in enumerate(estimators) if known is estimator), None)
        if index is None:
            raise ValueError(
                "estimator_models names an object that is not adcs.estimator "
                "or the estimator of an ADCS mode"
            )
        if any(known is estimator for known in named):
            raise ValueError("estimator_models names the same estimator twice")
        named.append(estimator)
        validate_model_satellite(satellite, model, backend)
        models[index] = None if model is satellite else model
    return list(zip(estimators, models))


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
