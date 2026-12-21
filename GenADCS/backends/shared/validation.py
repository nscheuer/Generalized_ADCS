"""Centralized configuration and backend capability validation for ``simulate()``.

Validates that all configured ADCS components, controller subcomponents,
goals, pointing boresights, and actuator parameters are supported by the
selected backend before propagation begins, raising descriptive
``NotImplementedError`` or ``ValueError`` exceptions rather than silently
falling back to default behaviour.
"""

from __future__ import annotations

import math
import sys
import warnings
from collections.abc import Collection
from typing import Any

import numpy as np

from ._body_disturbances import BodyDisturbance, noise_profile
from .controller_records import validate_controller
from .device_masks import wildcard_enabled_thrusters
from .estimator_records import estimator_kind, orbit_estimator_kind
from .goal_records import goal_kind
from .mission import trigger_kind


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


def validate_estimator_failure(obc: Any) -> None:
    """Validate again at setup because a mission definition can be edited."""
    policy = getattr(obc, "estimator_failure", "raise")
    ticks = getattr(obc, "estimator_hold_ticks", 0)
    if policy not in ("raise", "zero", "hold"):
        raise ValueError("estimator_failure must be 'raise', 'zero' or 'hold'")
    if isinstance(ticks, bool) or not isinstance(ticks, int) or not 0 <= ticks <= 2**31 - 1:
        raise ValueError("estimator_hold_ticks must be a nonnegative 32-bit integer")
    if (policy == "hold") != (ticks > 0):
        raise ValueError("estimator_hold_ticks must be positive for 'hold' and zero otherwise")
    if policy != "raise" and getattr(obc, "state_machine", None) is None:
        raise ValueError("estimator recovery requires an OBC state machine")


def _warn_ignored_obc_bindings(obc: Any) -> None:
    """Flag likely mistakes once per mission without rewriting application metadata."""
    mission = getattr(obc, "state_machine", None)
    if mission is None:
        return

    from .simulationresult.configuration.run import first_binding_check

    if not first_binding_check(mission):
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
                    f"OBC mode {mode.name!r} ignores binding {key!r} during simulation. "
                    f"Use {suggestion!r} instead.",
                    UserWarning,
                    stacklevel=3,
                )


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
    # Native conversion also visits InFOV inside boolean and timed conditions,
    # even though only a top-level InFOV issues a goal command.
    transitions = getattr(mission, "transitions", ()) or ()
    triggers = [getattr(tr, "trigger", None) for tr in transitions]
    # Keep native wrappers alive so a later child cannot reuse a visited id.
    seen_triggers: dict[int, Any] = {}
    while triggers:
        trigger = triggers.pop()
        if trigger is None or id(trigger) in seen_triggers:
            continue
        seen_triggers[id(trigger)] = trigger
        trigger_kind(trigger)
        add(getattr(trigger, "goal", None))
        triggers.extend(getattr(trigger, "triggers", ()))  # And, Or
        child = getattr(trigger, "trigger", None)  # Not, HoldFor
        if child is not None:
            triggers.append(child)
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


def check_shape(name: str, value: np.ndarray, shape: tuple[int, ...]) -> None:
    """Raise an error that names the setting when its shape is wrong."""
    if value.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {value.shape}")


def noise_cholesky(noise: object) -> np.ndarray:
    """Return the lower Cholesky factor of a sensor noise covariance after checking it.

    The covariance must be finite, symmetric to roundoff and positive definite,
    as on the C++ and Rust backends.
    """
    matrix = np.asarray(noise, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("noise covariance must be finite")
    scale = float(np.max(np.abs(matrix), initial=0.0))
    if np.any(np.abs(matrix - matrix.T) > 1e-12 * scale):
        raise ValueError("noise covariance must be symmetric")
    try:
        return np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        raise ValueError("noise covariance must be positive definite") from None


def symmetric_geometry_inertia(value: object) -> np.ndarray:
    """Prepare one satellite's tensor without changing its input geometry.

    Keep the geometry's elementwise symmetry tolerance. The flight model
    and the simulated satellite each go through this check independently.
    """
    inertia = np.ascontiguousarray(value, dtype=np.float64)
    if inertia.shape != (3, 3) or not np.isfinite(inertia).all():
        raise ValueError("geometry.inertia must be a finite 3x3 matrix")
    if not np.array_equal(inertia, inertia.T):
        if not np.allclose(inertia, inertia.T):
            raise ValueError("geometry.inertia must be symmetric")
        # Average only unequal pairs, leaving the caller's matrix untouched.
        inertia = inertia.copy()
        for i, j in ((0, 1), (0, 2), (1, 2)):
            if inertia[i, j] != inertia[j, i]:
                inertia[i, j] = inertia[j, i] = 0.5 * inertia[i, j] + 0.5 * inertia[j, i]
    return inertia


def validate_wheel_misalignment(wheels: Collection[Any]) -> None:
    """Reject ignored wheel offsets when preparing a simulation or standalone step."""
    for idx, wheel in enumerate(wheels):
        offset = np.asarray(wheel.misalignment, dtype=np.float64)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError(f"ReactionWheel[{idx}].misalignment must be a finite 3-vector")
        if np.any(offset != 0.0):
            raise NotImplementedError(
                f"ReactionWheel[{idx}].misalignment is not implemented. "
                "Set orientation to the actual spin axis in body coordinates "
                "and leave misalignment at (0, 0, 0). To model a misaligned "
                "wheel, give the real satellite the tilted orientation and keep "
                "the nominal axis in the filter's model satellite "
                "(model_satellite or estimator_models)."
            )


def validate_wheel_torque(wheels: Collection[Any], *, is_model: bool = False) -> None:
    """Only a separate estimator model can supply wheel command uncertainty."""
    for idx, wheel in enumerate(wheels):
        if float(getattr(wheel, "bias", 0.0)) != 0.0:
            raise NotImplementedError(
                f"ReactionWheel[{idx}].bias is not implemented for simulated wheel torque."
            )
        noise = float(getattr(wheel, "noise", 0.0))
        if is_model:
            if not np.isfinite(noise) or noise < 0.0:
                raise ValueError(f"ReactionWheel[{idx}].noise must be finite and nonnegative")
        elif noise != 0.0:
            raise NotImplementedError(
                f"ReactionWheel[{idx}].noise is not implemented for simulated wheel torque."
            )


#: Settings that must be finite and positive. A sensor without saturation uses infinity.
_POSITIVE_SETTINGS = (
    "rotational_inertia",
    "max_torque",
    "max_momentum",
    "max_dipole",
    "saturation_value",
)


#: Size of the noise covariance of each sensor type; the others measure 3 axes.
_NOISE_SIZES = {"FineSunSensor": 2, "FineEarthSensor": 2, "GNSS": 6}


def _validate_device_settings(adcs: Any) -> None:
    """Name the device and the setting when a vector, limit, noise or field of view is invalid.

    Constructors check these too, but a device can be edited before the run.
    """
    for group in _MODEL_DEVICE_GROUPS:
        axis_size = 4 if group == "sensors" else 3
        sizes = {"position": 3, "orientation": axis_size, "misalignment": axis_size}
        for index, device in enumerate(getattr(adcs, group, ()) or ()):
            label = f"{_type_name(device)}[{index}]"
            for field, size in sizes.items():
                value = getattr(device, field, None)
                if value is None:
                    continue
                vector = np.asarray(value, dtype=np.float64)
                nonzero = field == "orientation"
                if (
                    vector.shape != (size,)
                    or not np.isfinite(vector).all()
                    or (nonzero and not vector.any())
                ):
                    kind = "nonzero finite" if nonzero else "finite"
                    raise ValueError(
                        f"{label}.{field} must be a {kind} {size}-vector, got {value!r}"
                    )
            for field in _POSITIVE_SETTINGS:
                value = getattr(device, field, None)
                if value is None or (field == "saturation_value" and value == np.inf):
                    continue
                if not (np.isfinite(value) and value > 0.0):
                    raise ValueError(f"{label}.{field} must be finite and positive, got {value!r}")
            noise = getattr(device, "noise", None) if group == "sensors" else None
            if noise is not None:
                size = _NOISE_SIZES.get(_type_name(device), 3)
                matrix = np.asarray(noise, dtype=np.float64)
                if matrix.shape != (size, size) or not np.isfinite(matrix).all():
                    raise ValueError(
                        f"{label}.noise must be a finite {size}x{size} covariance, got {noise!r}"
                    )
            variance = getattr(device, "noise_variance", None)
            if variance is not None and not (np.isfinite(variance) and variance > 0.0):
                raise ValueError(
                    f"{label}.noise_variance must be finite and positive, got {variance!r}"
                )
            limit = np.pi if _type_name(device) == "AutonomousStarTracker" else np.pi / 2
            for field, shape in (("fov_half_angle", ()), ("fov_half_angles", (2,))):
                value = getattr(device, field, None)
                if value is None:
                    continue
                angles = np.asarray(value, dtype=np.float64)
                if angles.shape != shape or not ((angles > 0.0) & (angles <= limit)).all():
                    bound = "pi" if limit == np.pi else "pi/2"
                    raise ValueError(f"{label}.{field} must be in (0, {bound}], got {value!r}")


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


def _same_model(left: Any, right: Any) -> bool:
    """Compare built-in model parameters exactly, including array shape and values."""
    if left is right:
        return True
    if type(left) is not type(right):
        return False
    if any(
        getattr(sys.modules.get(f"GenADCS.backends.{backend}.dynamics"), _type_name(left), None)
        is type(left)
        for backend in ("python", "cpp", "rust")
    ):
        a, b = vars(left), vars(right)
        # Compare the effective noise settings, ignoring each wrapper's RNG state.
        disturbance = isinstance(left, BodyDisturbance)
        if disturbance:
            if not np.array_equal(left.noise_factor, right.noise_factor):
                return False
            if not np.array_equal(noise_profile(left.noise), noise_profile(right.noise)):
                return False
        return a.keys() == b.keys() and all(
            a[key] is b[key] or np.array_equal(a[key], b[key])
            for key in a
            if key != "noise" or not disturbance
        )
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        # An unknown model's equality may return an ambiguous NumPy array.
        return False


def _same_models(left: list[Any], right: list[Any]) -> bool:
    return len(left) == len(right) and all(
        _same_model(a, b) for a, b in zip(left, right, strict=True)
    )


def _validate_solver_dynamics(solver: Any, dynamics: Any) -> None:
    """Reject a ``Solver.dynamics`` model that differs from ``simulate()``'s dynamics.

    ``simulate()`` takes its force and torque models from its ``dynamics``
    argument only. ``Solver.dynamics`` that is empty, ``None`` or the same
    configuration is harmless; any other model would never act.
    """
    solver_dyn = getattr(solver, "dynamics", None)
    if solver_dyn is None or solver_dyn is dynamics:
        return
    forces = list(getattr(solver_dyn, "forces", ()) or ())
    torques = list(getattr(solver_dyn, "torques", ()) or ())
    if not forces and not torques:
        return
    if (
        _same_models(forces, list(getattr(dynamics, "forces", ()) or ()))
        and _same_models(torques, list(getattr(dynamics, "torques", ()) or ()))
    ):
        return
    raise ValueError(
        "Solver.dynamics holds force or torque models that differ from the "
        "dynamics passed to simulate(), which would ignore them; pass the "
        "models to simulate() (the same configuration may also be given to "
        "the Solver)"
    )


def _validate_initial_estimates(adcs: Any) -> None:
    """Recheck mutable filter inputs at the public simulation boundary."""
    for estimator in run_estimators(adcs):
        quaternion = getattr(estimator, "quaternion", None)
        if quaternion is None:
            continue
        q = np.asarray(quaternion, dtype=np.float64)
        norm = np.linalg.norm(q)
        if q.shape != (4,) or not np.isfinite(norm) or norm == 0.0:
            raise ValueError(
                f"{type(estimator).__name__} initial quaternion must be a finite nonzero Hamilton 4-vector"
            )


class ThrusterWildcardWarning(UserWarning):
    """An ADCS mode can start a burn through a blanket actuator switch."""


def warn_if_thruster_wildcard(satellite: Any) -> None:
    """Warn before a run that entering an ADCS mode can start a burn."""
    adcs = getattr(satellite, "adcs", None)
    thrusters = getattr(adcs, "thrusters", ())
    if not thrusters:
        return
    machine = getattr(adcs, "state_machine", None)
    for mode in getattr(machine, "modes", ()) or ():
        indices = wildcard_enabled_thrusters(getattr(mode, "actuators", None), thrusters)
        if indices:
            names = [getattr(thrusters[i], "name", None) or f"thruster[{i}]" for i in indices]
            warnings.warn(
                f"ADCS mode {mode.name!r} enables {', '.join(names)} through an actuator wildcard. "
                "Entering this mode can fire a thruster even after the OBC switched it off. "
                "Select only the actuators this mode controls or specify the thrusters explicitly.",
                ThrusterWildcardWarning,
                stacklevel=3,
            )


def _validate_thrusters(adcs: Any) -> None:
    for index, thruster in enumerate(getattr(adcs, "thrusters", ()) or ()):
        if getattr(thruster, "noise", 0.0) != 0.0:
            raise NotImplementedError(
                f"Thruster[{index}] has nonzero noise, which is not supported. Set noise=0.0."
            )


def validate_simulation_config(
    satellite: Any,
    backend: str,
    solver: Any = None,
    dynamics: Any = None,
) -> None:
    """Validate simulation configuration against ``backend`` capabilities.

    Parameters
    ----------
    satellite:
        Satellite configuration object containing ``adcs`` (and optionally ``obc``).
    backend:
        Normalized backend name (``"Python"``, ``"C"``, or ``"Rust"``).
    """
    _validate_solver_dynamics(solver, dynamics)

    adcs = getattr(satellite, "adcs", None)
    if adcs is None:
        return

    _validate_device_settings(adcs)
    validate_wheel_torque(getattr(adcs, "reaction_wheels", ()) or ())
    _validate_magnetorquers(adcs, backend)
    _validate_initial_estimates(adcs)
    _validate_thrusters(adcs)
    _warn_ignored_obc_bindings(getattr(satellite, "obc", None))
    validate_estimator_failure(getattr(satellite, "obc", None))

    for ctrl in _iter_controllers_from_adcs(adcs):
        validate_controller(ctrl, backend)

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

    for estimator in run_estimators(adcs):
        if not isinstance(estimator, CustomEstimator):
            estimator_kind(estimator)
    orbit_estimator = getattr(adcs, "orbit_estimator", None)
    if orbit_estimator is not None:
        orbit_estimator_kind(orbit_estimator)

    obc = getattr(satellite, "obc", None)
    for goal in _iter_goals_from_adcs(adcs, obc):
        goal_kind(goal)


def _is_builtin_model(model: object, package: str, supported: Collection[str]) -> bool:
    """Accept an exact built-in class from any available backend.

    Native dispatch uses the same names for Python, C++ and Rust. Check
    identity against the loaded exports without importing optional backends.
    """
    cls = type(model)
    return cls.__name__ in supported and any(
        getattr(sys.modules.get(f"GenADCS.backends.{backend}.{package}"), cls.__name__, None) is cls
        for backend in ("python", "cpp", "rust")
    )


def is_builtin_dynamics_model(model: object, supported: frozenset[str]) -> bool:
    return _is_builtin_model(model, "dynamics", supported)


def is_builtin_environment_model(model: object, supported: Collection[str]) -> bool:
    return _is_builtin_model(model, "environment", supported)


def warn_if_j_gravity_unused(environment: Any, dynamics: Any, solver: Any = None) -> None:
    r"""Warn when ``environment.j_gravity`` is set but nothing applies it.

    ``Environment.j_gravity`` only supplies the zonal coefficients that a
    ``ZonalForceModel`` reads when it is built. The propagators apply zonal
    gravity only through a ``ZonalForceModel`` in ``dynamics.forces``.
    Other forces can still perturb the orbit.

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
                "so no zonal gravity is applied. Other forces still apply. j_gravity only "
                "supplies the coefficients: add ZonalForceModel(satellite.geometry, "
                "environment) to dynamics.forces.",
                UserWarning,
                stacklevel=3,
            )
            return


# Same tolerance as the propagators' step grid (helpers/math/time/_time_grid.py).
_GRID_RTOL = 4.0 * sys.float_info.epsilon


def _record_step(solver: Any) -> float | None:
    """The solver's fixed step [s] on which result rows are recorded, or None if unknown."""
    if type(solver).__name__ == "Solver":
        coupled = getattr(solver, "coupled", None)
        solver = coupled if coupled is not None else getattr(solver, "orbital", None)
    dt = getattr(getattr(solver, "propagator", None), "dt", None)
    try:
        dt = float(dt)
    except (TypeError, ValueError):
        return None
    return dt if np.isfinite(dt) and dt > 0.0 else None


def warn_if_tf_off_record_grid(solver: Any, resultsformat: Any) -> None:
    r"""Warn when the final time ``tf`` is not a recorded row.

    Results hold the rows at whole steps ``k`` of the solver step ``dt``
    with ``k`` a multiple of ``ResultsFormat.N``. The run still integrates
    to ``tf``, but when ``tf`` is not a multiple of ``dt * N`` the state at
    ``tf`` is not in the result: the last row is the last multiple of
    ``dt * N`` before it. ``tf`` counts as a whole step within the same
    relative rounding tolerance the propagators use, so ``tf = 0.3`` with
    ``dt = 0.1`` is step 3. The check runs once, at setup, and is the same
    on every backend.
    """
    dt = _record_step(solver)
    tf = getattr(solver, "tf", None)
    if type(solver).__name__ == "Solver" and getattr(solver, "coupled", None) is not None:
        tf = getattr(solver.coupled, "tf", tf)
    try:
        tf = float(tf)
    except (TypeError, ValueError):
        return
    every = getattr(resultsformat, "N", 1) if resultsformat is not None else 1
    if dt is None or not np.isfinite(tf) or tf < 0.0 or isinstance(every, bool):
        return
    try:
        every = int(every)
    except (TypeError, ValueError):
        return
    if every < 1:
        return
    steps = round(tf / dt)
    if abs(tf - steps * dt) <= _GRID_RTOL * tf and steps % every == 0:
        return
    whole = steps if abs(tf - steps * dt) <= _GRID_RTOL * tf else math.floor(tf / dt)
    last = (whole // every) * every * dt
    warnings.warn(
        f"Solver tf = {tf:.12g} s is not a multiple of the recording interval dt * N = "
        f"{dt:.12g} s x {every} = {dt * every:.12g} s. The run integrates to tf, but the "
        f"last recorded row is at {last:.12g} s and the state at tf is not in the result. "
        "Choose tf as a multiple of dt * ResultsFormat.N to record it.",
        UserWarning,
        stacklevel=3,
    )


# Largest attitude correction [rad] one gyro update may make before the MEKF's
# first-order covariance reset is no longer trusted. See the estimator guide.
MEKF_CORRECTION_LIMIT = 1.0
# Upper bound on the geomagnetic field magnitude [T] for magnetorquer authority.
_FIELD_BOUND = 1e-4


def _estimator_step(satellite: Any, solver: Any) -> float | None:
    """Seconds between attitude-estimator updates, or None if unknown."""
    if type(solver).__name__ == "Solver":
        coupled = getattr(solver, "coupled", None)
        solver = coupled if coupled is not None else getattr(solver, "attitude", None)
    propagator = getattr(solver, "propagator", None)
    dt = getattr(propagator, "dt", None)
    try:
        step = float(dt) * int(getattr(satellite.adcs, "N", 1))
    except (TypeError, ValueError):
        return None
    return step if np.isfinite(step) and step > 0.0 else None


def _constant_rate_mekfs(adcs: Any) -> list[Any]:
    """MEKFs that predict the rate as constant between updates."""
    return [
        estimator
        for estimator in run_estimators(adcs)
        if type(estimator).__name__ in ("AttitudeMEKF", "AugmentedAttitudeMEKF")
        and getattr(estimator, "propagation", None) == "constant_rate"
    ]


def _actuator_acceleration_bound(satellite: Any) -> float:
    """Largest body angular acceleration [rad/s^2] the actuators can command.

    Sums the wheel torque limits, the magnetorquer dipole limits times a
    1e-4 T field bound and each thruster's thrust times its distance from the
    body origin, divided by the smallest principal inertia.
    """
    adcs = satellite.adcs
    torque = sum(float(wheel.max_torque) for wheel in getattr(adcs, "reaction_wheels", ()) or ())
    torque += sum(
        float(mtq.max_dipole) * _FIELD_BOUND for mtq in getattr(adcs, "magnetorquers", ()) or ()
    )
    torque += sum(
        float(thruster.thrust) * float(np.linalg.norm(np.asarray(thruster.position, dtype=float)))
        for thruster in getattr(adcs, "thrusters", ()) or ()
    )
    if torque <= 0.0:
        return 0.0
    try:
        inertia = np.asarray(satellite.geometry.inertia, dtype=float).reshape(3, 3)
        smallest = float(np.linalg.eigvalsh(0.5 * (inertia + inertia.T)).min())
    except (AttributeError, TypeError, ValueError):
        return 0.0
    return torque / smallest if smallest > 0.0 else 0.0


def warn_if_initial_wheel_momentum_clipped(satellite: Any, state: Any) -> None:
    """Warn when an initial wheel momentum exceeds that wheel's ``max_momentum``.

    The run clips it to the limit at t = 0 and moves the excess into the body
    rate, so the first recorded state differs from ``state``.
    """
    wheels = getattr(getattr(satellite, "adcs", None), "reaction_wheels", ()) or ()
    internal = getattr(state, "internal", None)
    momenta = np.asarray(getattr(internal, "wheel_momentum", ()), dtype=np.float64).ravel()
    for index, (wheel, momentum) in enumerate(zip(wheels, momenta)):
        limit = float(wheel.max_momentum)
        if abs(momentum) > limit:
            warnings.warn(
                f"ReactionWheel[{index}] initial momentum {momentum:g} N m s exceeds "
                f"max_momentum {limit:g} N m s. The run clips it to the limit at t = 0 "
                "and moves the excess into the body rate.",
                UserWarning,
                stacklevel=3,
            )


def warn_if_mekf_step_unreliable(satellite: Any, solver: Any) -> None:
    r"""Warn when a constant-rate MEKF update can make rad-scale corrections.

    A constant-rate MEKF does not predict the actuator torque, so the gyro
    innovation after one estimator step ``h`` can reach ``alpha h``, where
    ``alpha`` is the largest commanded angular acceleration. The
    attitude-rate cross covariance, about ``h`` times the rate variance,
    then maps it to an attitude correction of up to about ``alpha h^2``.
    The MEKF resets its covariance with ``I + [delta]_x / 2``, whose norm is
    ``sqrt(1 + |delta|^2 / 4)``, so repeated corrections near or above
    1 rad can grow the covariance without bound. A star tracker measures all
    three attitude axes, so each update bounds the attitude covariance again
    and the growth does not accumulate: a satellite with one does not warn.
    The check runs once, at setup, and is the same on every backend.
    """
    adcs = getattr(satellite, "adcs", None)
    if adcs is None:
        return
    sensors = getattr(adcs, "sensors", ()) or ()
    if any(type(sensor).__name__ == "AutonomousStarTracker" for sensor in sensors):
        return
    filters = _constant_rate_mekfs(adcs)
    if not filters:
        return
    step = _estimator_step(satellite, solver)
    if step is None:
        return
    alpha = _actuator_acceleration_bound(satellite)
    correction = alpha * step * step
    if correction <= MEKF_CORRECTION_LIMIT:
        return
    names = ", ".join(sorted({type(f).__name__ for f in filters}))
    warnings.warn(
        f"{names} predicts the body rate as constant, but the actuators can change it "
        f"by up to {alpha:.3g} rad/s^2 x {step:.6g} s per estimator step. One gyro update "
        f"can then move the attitude estimate by up to about {correction:.3g} rad, above "
        f"{MEKF_CORRECTION_LIMIT:g} rad, and the MEKF's first-order covariance reset can "
        "make the covariance grow without bound. Use propagation='dynamics' or a shorter "
        "estimator step.",
        UserWarning,
        stacklevel=3,
    )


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
    _validate_device_settings(model_adcs)
    validate_wheel_torque(getattr(model_adcs, "reaction_wheels", ()) or (), is_model=True)
    _validate_magnetorquers(model_adcs, backend)
    _validate_thrusters(model_adcs)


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


def member_estimator_models(overrides: Any, count: int) -> list[list[tuple[Any, Any]]]:
    """Materialize each member's map once, including generators of pairs."""
    if overrides is None:
        return [[] for _ in range(count)]
    if hasattr(overrides, "items"):
        raise TypeError("fleet estimator_models needs one mapping or None per member")
    members = list(overrides)
    if len(members) != count:
        raise ValueError(f"expected {count} estimator_models entries, got {len(members)}")
    return [
        [] if item is None else list(item.items() if hasattr(item, "items") else item)
        for item in members
    ]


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


def predicts_fixed_dipole(estimator: Any) -> bool:
    """An estimated dipole replaces the fixed term, even if both were selected."""
    return (
        getattr(estimator, "propagation", None) == "dynamics"
        and "residual_dipole" in getattr(estimator, "disturbance_torques", ())
        and not getattr(estimator, "estimate_residual_dipole", False)
    )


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
