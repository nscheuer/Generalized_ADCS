"""Evaluate requested diagnostics only at recorded trajectory samples."""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from typing import Any

from .._sensor_bias import sensor_bias_width
from .resultsformat import ResultsFormat, with_orbit_record
from .satellite_configuration import from_satellite
from .simulationresult import SatelliteResult, SimulationResult, RESULT_FIELDS, SENSOR_FIELDS

ZONAL_FORCE_FIELDS = ("J2_force", "J3_force", "J4_force", "J5_force", "J6_force")
# Parts of each aggregate, in the order they are summed. Two-body central
# gravity is not a part of ``environmental_force``: it is about four orders of
# magnitude larger than the perturbing forces and would hide them. It is added
# in ``total_force`` only.
ENVIRONMENT_FORCE_FIELDS = (*ZONAL_FORCE_FIELDS, "lunisolar_force", "aerodynamic_force",
                            "solar_radiation_force", "body_fixed_force")
AOCS_FORCE_FIELDS = ("thruster_force",)
ENVIRONMENT_TORQUE_FIELDS = ("gravity_gradient_torque", "aerodynamic_torque", "solar_radiation_torque",
                             "magnetic_torque", "disturbance_torque", "body_fixed_torque")
AOCS_TORQUE_FIELDS = ("thruster_torque", "magnetorquer_torque", "reaction_wheel_torque")
ACTUATOR_LOG_FIELDS = ("commanded_wheel_torque", "commanded_magnetic_dipole", "thruster_enabled")


def _has_state_machine(satellite: Any) -> bool:
    obc = getattr(satellite, "obc", None)
    return (getattr(satellite.adcs, "state_machine", None) is not None
            or (obc is not None and getattr(obc, "state_machine", None) is not None))


def _commands_can_change(satellite: Any) -> bool:
    """Wheel and dipole commands stay zero without a controller or a state machine."""
    return getattr(satellite.adcs, "controller", None) is not None or _has_state_machine(satellite)


def actuator_logs_needed(format: Any, satellite: Any) -> set[str]:
    """Actuator logs the backend must record to rebuild the requested AOCS fields.

    A thruster's enable flag only changes through a state machine, and wheel
    and dipole commands only through a controller, so a satellite without
    them needs no log.
    """
    wanted = {name for name in RESULT_FIELDS if getattr(format, name, False)}
    adcs = satellite.adcs
    wheels = len(getattr(adcs, "reaction_wheels", ()) or ())
    mtqs = len(getattr(adcs, "magnetorquers", ()) or ())
    thrusters = len(getattr(adcs, "thrusters", ()) or ())
    torque_sum = bool(wanted & {"AOCS_torque", "total_torque"})
    wheel_torque = wheels > 0 and (torque_sum or "reaction_wheel_torque" in wanted)
    needed = set()
    if wheel_torque and _commands_can_change(satellite):
        needed.add("commanded_wheel_torque")
    # A wheel held at its momentum limit depends on every other torque.
    if mtqs and (torque_sum or wheel_torque or "magnetorquer_torque" in wanted) and _commands_can_change(satellite):
        needed.add("commanded_magnetic_dipole")
    if thrusters and _has_state_machine(satellite) and (
        torque_sum or wheel_torque
        or wanted & {"thruster_force", "thruster_torque", "AOCS_force", "total_force"}
    ):
        needed.add("thruster_enabled")
    return needed


def with_actuator_logs(format: Any, satellite: Any, environment: Any, backend: str,
                       unavailable: tuple[str, ...] = ()) -> Any:
    """Return ``format`` with the actuator logs the requested AOCS fields need.

    Call before integrating. Raises ``ValueError`` when a requested field
    could not be produced: a log named in ``unavailable`` (logs the calling
    entry point does not record), a magnetorquer torque without a magnetic
    field model, or more thrusters than the Numba state-machine trace holds.
    Pass the user's own format to :func:`drop_unrequested_fields` afterwards.
    """
    needed = actuator_logs_needed(format, satellite)
    blocked = sorted(name for name in needed if name in unavailable and not getattr(format, name))
    if blocked:
        raise ValueError(
            f"the requested AOCS force/torque fields need {', '.join(blocked)}, "
            f"which this {backend} entry point does not record"
        )
    if "commanded_magnetic_dipole" in needed and environment.magnetic_field is None:
        raise ValueError("magnetorquer torque fields require an environment magnetic model")
    if (backend == "Python" and (getattr(format, "thruster_enabled", False) or "thruster_enabled" in needed)
            and _has_state_machine(satellite) and len(satellite.adcs.thrusters) > 62):
        raise ValueError("thruster_enabled supports at most 62 thrusters with a state machine")
    extra = {name: True for name in needed if not getattr(format, name)}
    return replace(format, **extra) if extra else format


def drop_unrequested_fields(result: SimulationResult, format: Any, logged_format: Any) -> SimulationResult:
    """Remove the actuator logs that were recorded only to rebuild other fields.

    ``format`` is the user's format and ``logged_format`` the one returned by
    :func:`with_actuator_logs`.
    """
    if logged_format is format:
        return result
    for satellite in result.satellites.values():
        for name in ACTUATOR_LOG_FIELDS:
            if not getattr(format, name, False):
                satellite.fields.pop(name, None)
    return result


def static_thruster_enabled(satellite: Any, rows: int) -> np.ndarray:
    """Enable flags of a satellite without a state machine: they never change."""
    flags = [1.0 if thruster.enabled else 0.0 for thruster in satellite.adcs.thrusters]
    return np.tile(np.asarray(flags, dtype=np.float64), (rows, 1))


def _wheel_motor_torque(axes: np.ndarray, rotor_inertias: np.ndarray, limits: np.ndarray, commands: np.ndarray,
                        momenta: np.ndarray, rate: np.ndarray, inertia: np.ndarray, other_torque: np.ndarray) -> np.ndarray:
    """Torque of the wheel motors on the body, as the dynamics apply it.

    Each wheel applies ``axis * command``. A wheel at its momentum limit whose
    momentum would grow further is held, and none of its command reaches the
    body. Same iteration as ``_wheel_derivative`` in the coupled dynamics.
    """
    active = np.ones(commands.size, dtype=bool)
    if np.any(np.abs(momenta) >= limits):
        angular_momentum = inertia @ rate + axes.T @ momenta
        torque = other_torque + axes.T @ commands
        bus_inertia = inertia - (axes.T * rotor_inertias) @ axes
        acceleration = np.linalg.solve(bus_inertia, torque - np.cross(rate, angular_momentum))
        while True:
            changed = False
            for wheel in range(commands.size):
                if not active[wheel]:
                    continue
                momentum_rate = -commands[wheel] - rotor_inertias[wheel] * (axes[wheel] @ acceleration)
                if (momenta[wheel] >= limits[wheel] and momentum_rate > 0.0) or (
                        momenta[wheel] <= -limits[wheel] and momentum_rate < 0.0):
                    active[wheel] = False
                    torque = torque - axes[wheel] * commands[wheel]
                    changed = True
            if not changed:
                break
            effective = inertia - (axes[active].T * rotor_inertias[active]) @ axes[active]
            acceleration = np.linalg.solve(effective, torque - np.cross(rate, angular_momentum))
    return axes[active].T @ commands[active]


# Model types that take one instance per list. Constant torques and
# body-fixed forces are summed instead, and drag is one model of either kind.
_SINGLE_FORCE_MODELS = ("ZonalForceModel", "LunisolarForceModel", "ProjectedAreaSRPForceModel")
_SINGLE_TORQUE_MODELS = ("StaticGravityGradientModel", "StaticResidualDipoleModel",
                         "ProjectedAreaSRPTorqueModel")
_DRAG_FORCE_MODELS = ("ProjectedAreaDragForceModel", "SentmanDragForceModel")
_DRAG_TORQUE_MODELS = ("ProjectedAreaDragTorqueModel", "SentmanDragTorqueModel")


_ORBIT_ESTIMATE_FIELDS = ("estimated_position", "estimated_velocity", "estimated_orbit_covariance")
_ESTIMATE_FIELDS = frozenset({
    "estimated_attitude", "estimated_rate", "estimated_covariance",
    "estimated_attitude_covariance", "estimated_rate_covariance",
    "estimated_sensor_biases", "estimated_inertia",
    "estimated_residual_dipole", "estimated_external_torque",
    "expected_reading_missing", *_ORBIT_ESTIMATE_FIELDS,
    "measurement_innovation", "measurement_innovation_covariance",
    "normalized_innovation_squared", "normalized_estimation_error_squared",
    "measurement_residual", "kalman_gain",
})
_AUGMENTED_BLOCKS = {"estimated_sensor_biases": "estimate_bias=True on a sensor that supplies bias states",
                     "estimated_inertia": "estimate_inertia=True",
                     "estimated_residual_dipole": "estimate_residual_dipole=True",
                     "estimated_external_torque": "estimate_external_torque=True"}
_CORE_ESTIMATE_FIELDS = frozenset({
    "estimated_attitude", "estimated_rate", "estimated_covariance",
    "estimated_attitude_covariance", "estimated_rate_covariance",
})
_NO_ESTIMATOR_WIDTHS = {
    "estimated_attitude": 4, "estimated_rate": 3, "estimated_covariance": 36,
    "estimated_attitude_covariance": 9, "estimated_rate_covariance": 9,
    "measurement_innovation": 3, "measurement_innovation_covariance": 9,
    "normalized_innovation_squared": 1, "normalized_estimation_error_squared": 1,
    "measurement_residual": 3, "kalman_gain": 18,
}
_NAN_WITHOUT_ESTIMATOR = frozenset(_NO_ESTIMATOR_WIDTHS) | {"expected_reading_missing"}
_SUN_FIELDS = frozenset({"relative_sun_vector", "eclipse_state"})
_ATMOSPHERE_FIELDS = frozenset({"atmospheric_density", "relative_atmospheric_velocity"})


_AUGMENTED_FLAGS = {"estimated_inertia": "estimate_inertia",
                    "estimated_residual_dipole": "estimate_residual_dipole",
                    "estimated_external_torque": "estimate_external_torque"}


def _records_augmented_block(estimator: Any, name: str) -> bool:
    """Whether ``estimator`` can record the augmented state block ``name``.

    A filter without an augmented state (a plain MEKF or UKF) never can. An
    augmented filter records the inertia, dipole and external-torque blocks
    only when its ``estimate_*`` flag is set; the sensor-bias block depends on
    the sensors, which the filter does not list.
    """
    augmented = hasattr(estimator, "estimate_inertia") or "Augmented" in type(estimator).__name__
    if not augmented:
        return False
    flag = _AUGMENTED_FLAGS.get(name)
    return flag is None or bool(getattr(estimator, flag, True))


def _has_bias_sensor(satellite: Any) -> bool:
    """Use the same per-sensor dimensions as the augmented filter setup."""
    sensors = getattr(getattr(satellite, "adcs", None), "sensors", None) or ()
    return any(
        getattr(sensor, "estimate_bias", False) and sensor_bias_width(sensor) > 0
        for sensor in sensors
    )


def _estimators_of(satellite: Any, attribute: str) -> list:
    """The subsystem estimator and every state-machine mode estimator, ``attribute`` being
    ``"estimator"`` or ``"orbit_estimator"``."""
    adcs = getattr(satellite, "adcs", None)
    found = [getattr(adcs, attribute, None)]
    machines = [getattr(adcs, "state_machine", None)]
    machines.append(getattr(getattr(satellite, "obc", None), "state_machine", None))
    for machine in machines:
        for mode in getattr(machine, "modes", None) or ():
            found.append(getattr(mode, attribute, None))
    return [e for e in found if e is not None]


def _estimator_error(name: str) -> ValueError:
    if name in _AUGMENTED_BLOCKS:
        return ValueError(f"{name} requires an augmented estimator with {_AUGMENTED_BLOCKS[name]}")
    return ValueError(f"{name} requires an estimator")


def with_estimator_records(
    format: ResultsFormat, satellites: Sequence[Any], *, fleet: bool = False
) -> ResultsFormat:
    """Include subsystem and mode requests without changing the caller's format.

    A fleet shares attitude fields, but each member adds its own orbit fields
    separately so that other members need not have an orbit estimator.
    """
    fields = {
        name: True
        for satellite in satellites
        for estimator in _estimators_of(satellite, "estimator")
        for name in getattr(estimator, "record", ()) or ()
    }
    if fields:
        format = replace(format, **fields)
    return format if fleet else with_orbit_record(format, satellites[0])


def check_constellation_bias_request(
    format: Any, satellites: Sequence[Any], models: Sequence[Any]
) -> None:
    """The shared format may legitimately give some members zero bias columns."""
    if not getattr(format, "estimated_sensor_biases", False):
        return
    name = "estimated_sensor_biases"
    for index, sat in enumerate(satellites):
        if not any(_records_augmented_block(e, name) for e in _estimators_of(sat, "estimator")):
            raise ValueError(f"{name} requires an augmented estimator on sat_{index:03d}")
    if not any(
        _has_bias_sensor(sat if model is None else model)
        for sat, model in zip(satellites, models, strict=True)
    ):
        raise _estimator_error(name)


def check_requested_fields(
    format: Any, satellite: Any, environment: Any, dynamics: Any, *, hardware: bool = True,
    entry_models: Sequence[tuple[Any, Any]] | None = None,
) -> None:
    """Raise for a requested field that this configuration cannot record.

    ``simulate`` calls this before integrating, so a missing model, estimator
    or state machine is reported at once and not after the whole run. The
    messages are those ``record_samples`` and ``simulate`` gave afterwards.
    ``format`` may be ``None`` (the default fields). Fields listed in an
    estimator's ``record`` count as requested.

    For fleets, ``hardware=False`` checks shared fields on every member.
    Orbit estimator record requests stay local to each receiver. The fleet
    checks bias sensor availability across members before calling this.
    """
    requested = {name for name in RESULT_FIELDS if getattr(format, name, False)}
    adcs = getattr(satellite, "adcs", None)
    estimators = _estimators_of(satellite, "estimator")
    if getattr(environment, "magnetic_field", None) is None and any(
        getattr(estimator, "estimate_residual_dipole", False) for estimator in estimators
    ):
        raise ValueError("estimate_residual_dipole=True requires environment.magnetic_field")
    # A mode of either state machine can supply an estimator later in the run.
    orbit_estimators = _estimators_of(satellite, "orbit_estimator")
    if hardware:
        for source in (*estimators, *orbit_estimators):
            requested |= set(getattr(source, "record", None) or ())
    for name in RESULT_FIELDS:
        if name not in requested or name not in _ESTIMATE_FIELDS:
            continue
        pool = orbit_estimators if name in _ORBIT_ESTIMATE_FIELDS else estimators
        if not pool:
            # With no attitude estimator, a requested core estimate field
            # records NaN at the standard widths on every backend, and so do
            # the other attitude-filter diagnostics requested with it.
            if (name in _NAN_WITHOUT_ESTIMATOR and not estimators
                    and requested & _CORE_ESTIMATE_FIELDS):
                continue
            raise _estimator_error(name)
        if name in _AUGMENTED_BLOCKS and not any(_records_augmented_block(e, name) for e in pool):
            raise _estimator_error(name)
        if hardware and name == "estimated_sensor_biases":
            # A plain estimator's model cannot supply bias states for an
            # augmented estimator that uses a different model.
            entries = entry_models if entry_models is not None else [(e, None) for e in estimators]
            if not any(
                _records_augmented_block(e, name)
                and _has_bias_sensor(satellite if model is None else model)
                for e, model in entries
            ):
                raise _estimator_error(name)
    obc = getattr(satellite, "obc", None)
    obc_machine = getattr(obc, "state_machine", None)
    if "obc_mode" in requested and obc_machine is None:
        raise ValueError("obc_mode requires an OBCSubsystem with a state_machine")
    for name in ("adcs_mode", "adcs_goal"):
        if name in requested and obc_machine is None and getattr(adcs, "state_machine", None) is None:
            raise ValueError(f"{name} requires an ADCS or OBC state_machine")
    if requested & _SUN_FIELDS and getattr(environment, "ephemeris", None) is None:
        raise ValueError("Sun diagnostics require an ephemeris")
    if requested & _ATMOSPHERE_FIELDS and getattr(environment, "atmosphere", None) is None:
        raise ValueError("atmospheric diagnostics require an atmosphere")
    if "magnetic_field" in requested and getattr(environment, "magnetic_field", None) is None:
        raise ValueError("magnetic_field requires an environment magnetic model")
    check_single_models(dynamics)


def check_single_models(dynamics: Any) -> None:
    """Raise ``ValueError`` if a model type appears twice in ``dynamics``.

    The propagators apply one instance of each type and the diagnostics
    evaluate one, so a second instance would be dropped. The rule and the
    messages are those of the backends' ``_prepare``.
    """
    for label, single, drag, kind in (
        ("forces", _SINGLE_FORCE_MODELS, _DRAG_FORCE_MODELS, "force"),
        ("torques", _SINGLE_TORQUE_MODELS, _DRAG_TORQUE_MODELS, "torque"),
    ):
        names = [type(model).__name__ for model in getattr(dynamics, label, ())]
        if sum(name in drag for name in names) > 1:
            raise ValueError(f"dynamics.{label} may contain at most one drag {kind} model")
        for name in single:
            if names.count(name) > 1:
                raise ValueError(f"dynamics.{label} may contain at most one {name}")


def record_samples(
    times: Any,
    vectors: Any,
    format: Any,
    satellite: Any,
    environment: Any,
    dynamics: Any,
    epoch_jd: float,
    backend: str,
    sensor_samples: dict[str, Any] | None = None,
    *,
    seed: int = 0,
    dt: float | None = None,
    thruster_force_applied: bool = True,
) -> SimulationResult:
    """Build a result from recorded samples, evaluating diagnostics post hoc.

    ``seed`` and the plant step ``dt`` key the constant-torque and body-fixed
    force noise. The sample at elapsed time ``t`` reports the draw of plant
    step ``round(t / dt)``, the value held over the step that starts there.

    Force fields are inertial (GCRS) [N] and torque fields are body-frame
    [N m]. The actuator fields are rebuilt from the commands and thruster
    enable flags held over the step that starts at each sample, so the
    backend must supply the logs named by :func:`actuator_logs_needed`.
    ``thruster_force_applied=False`` is the split solver with
    ``ignore_thruster_force=True``: the thruster torque acts, the force does
    not, and ``thruster_force`` reports zero.
    """
    times = np.asarray(times, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64)
    requested = {name for name in RESULT_FIELDS if getattr(format, name, False)}
    fields = {}
    sensor_requested = requested & SENSOR_FIELDS
    requested -= SENSOR_FIELDS
    if sensor_requested:
        if sensor_samples is None:
            raise ValueError("sensor samples are required for requested sensor fields")
        for name in sensor_requested:
            fields[name] = np.asarray(sensor_samples[name], dtype=np.float64)
    estimate_fields = _ESTIMATE_FIELDS
    missing_attitude_filter = bool(requested & _CORE_ESTIMATE_FIELDS) and not _estimators_of(
        satellite, "estimator"
    )
    for name in requested & estimate_fields:
        if sensor_samples is None or name not in sensor_samples:
            # Fill passive histories here for both single satellites and fleets.
            # Never mask a missing log from a real attitude estimator.
            if name in _NAN_WITHOUT_ESTIMATOR and missing_attitude_filter:
                if name == "expected_reading_missing":
                    width = sum(
                        type(sensor).__name__ in ("FineSunSensor", "FineEarthSensor")
                        for sensor in satellite.adcs.sensors or ()
                    )
                else:
                    width = _NO_ESTIMATOR_WIDTHS[name]
                fields[name] = np.full((len(times), width), np.nan)
                continue
            raise _estimator_error(name)
        fields[name] = np.asarray(sensor_samples[name], dtype=np.float64)
    requested -= estimate_fields
    for name in (
        "obc_mode", "adcs_mode", "adcs_goal",
        "goal_attitude", "goal_rate",
        "feedforward_torque", "feedforward_attitude", "feedforward_rate",
        "reference_torque", "commanded_wheel_torque", "commanded_magnetic_dipole",
        "thruster_enabled",
    ):
        if name in requested:
            if sensor_samples is None or name not in sensor_samples:
                if name == "thruster_enabled" and not _has_state_machine(satellite):
                    fields[name] = static_thruster_enabled(satellite, len(times))
                    requested.remove(name)
                    continue
                raise ValueError(f"{name} was requested but not recorded by the backend")
            fields[name] = np.asarray(sensor_samples[name], dtype=np.float64)
            requested.remove(name)
    slices = {"satellite_attitude": (0, 4), "satellite_rate": (4, 7),
              "satellite_position": (7, 10), "satellite_velocity": (10, 13),
              "satellite_wheel_momenta": (13, vectors.shape[1])}
    for name, (start, stop) in slices.items():
        if name in requested:
            fields[name] = vectors[:, start:stop].copy()
    diagnostics = requested - slices.keys()
    if diagnostics:
        from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd
        from GenADCS.backends.python.environment.ephemeris import BODY_SUN, SUN_RADIUS_M, eclipse_state
        from GenADCS.backends.python.environment.atmosphere.atmospheric_model import co_rotating_atmosphere_velocity
        from GenADCS.backends.python.environment.gravity.j_gravity_model import gravity_acceleration_inertial_m_s2
        check_single_models(dynamics)
        model_by_name = {type(model).__name__: model for model in dynamics.forces + dynamics.torques}
        # Sentman drag fills the same aerodynamic fields as projected-area drag.
        for kind in ("Force", "Torque"):
            sentman = model_by_name.get(f"SentmanDrag{kind}Model")
            if sentman is not None:
                model_by_name.setdefault(f"ProjectedAreaDrag{kind}Model", sentman)
        body = environment.planetary_body
        mass = float(satellite.geometry.mass)
        mu = float(body.gravitational_parameter)
        radius = float(body.reference_radius)
        output = {name: [] for name in diagnostics}
        sun_fields = _SUN_FIELDS
        record_density = "atmospheric_density" in diagnostics
        record_velocity = "relative_atmospheric_velocity" in diagnostics
        zonal_fields = ZONAL_FORCE_FIELDS
        force_fields = {"gravity_force", *ENVIRONMENT_FORCE_FIELDS, *AOCS_FORCE_FIELDS}
        torque_fields = {*ENVIRONMENT_TORQUE_FIELDS, *AOCS_TORQUE_FIELDS}
        force_sums = {"environmental_force", "AOCS_force", "total_force"}
        torque_sums = {"environmental_torque", "AOCS_torque", "total_torque"}
        needed_forces = diagnostics & (force_fields | force_sums)
        if diagnostics & {"environmental_force", "total_force"}:
            needed_forces |= set(ENVIRONMENT_FORCE_FIELDS)
        if diagnostics & {"AOCS_force", "total_force"}:
            needed_forces |= set(AOCS_FORCE_FIELDS)
        if "total_force" in diagnostics:
            needed_forces.add("gravity_force")
        needed_torques = diagnostics & (torque_fields | torque_sums)
        if diagnostics & {"environmental_torque", "total_torque"}:
            needed_torques |= set(ENVIRONMENT_TORQUE_FIELDS)
        if diagnostics & {"AOCS_torque", "total_torque"}:
            needed_torques |= set(AOCS_TORQUE_FIELDS)
        adcs = satellite.adcs
        wheels = list(getattr(adcs, "reaction_wheels", ()) or ())
        mtqs = list(getattr(adcs, "magnetorquers", ()) or ())
        thrusters = list(getattr(adcs, "thrusters", ()) or ())
        if "reaction_wheel_torque" in needed_torques and wheels:
            # A wheel held at its momentum limit depends on every other torque.
            needed_torques |= torque_fields
        force_models = {"aerodynamic_force": "ProjectedAreaDragForceModel",
                        "solar_radiation_force": "ProjectedAreaSRPForceModel",
                        "lunisolar_force": "LunisolarForceModel"}
        torque_models = {"gravity_gradient_torque": "StaticGravityGradientModel",
                         "aerodynamic_torque": "ProjectedAreaDragTorqueModel",
                         "solar_radiation_torque": "ProjectedAreaSRPTorqueModel",
                         "magnetic_torque": "StaticResidualDipoleModel"}
        center_of_mass = np.asarray(getattr(satellite.geometry, "center_of_mass", np.zeros(3)), dtype=np.float64)
        rows = len(times)

        def actuator_log(name: str, width: int) -> np.ndarray:
            """Rows of a recorded actuator log, or zeros when it cannot change."""
            if sensor_samples is not None and name in sensor_samples:
                log = np.asarray(sensor_samples[name], dtype=np.float64)
                if log.shape != (rows, width):
                    raise ValueError(f"{name} must have one row per sample and {width} columns")
                return log
            if name == "thruster_enabled":
                if _has_state_machine(satellite):
                    raise ValueError("thruster_enabled was not recorded by the backend")
                return static_thruster_enabled(satellite, rows)
            if _commands_can_change(satellite):
                raise ValueError(f"{name} was not recorded by the backend")
            return np.zeros((rows, width))

        thruster_fields = {"thruster_force", "thruster_torque"}
        if thrusters and (needed_forces | needed_torques) & thruster_fields:
            from GenADCS.backends.python.hardware.ADCS_subsystem.actuators.thruster import (
                thruster_direction_with_misalignment,
            )
            from GenADCS.backends.python.helpers.math.frames.frames import body_to_inertial
            thruster_axes = np.array([thruster_direction_with_misalignment(t.orientation, t.misalignment)
                                      for t in thrusters])
            thruster_arms = np.array([t.position for t in thrusters], dtype=np.float64) - center_of_mass
            thruster_thrust = np.array([max(0.0, t.thrust + t.bias) for t in thrusters])
            thruster_log = actuator_log("thruster_enabled", len(thrusters))
        else:
            thrusters = []
        if mtqs and "magnetorquer_torque" in needed_torques:
            from GenADCS.backends.python.dynamics.residual_dipole_model.static import static_residual_dipole_torque
            from GenADCS.backends.python.hardware.ADCS_subsystem.actuators.magnetorquer import magnetorquer_axis
            mtq_axes = np.array([magnetorquer_axis(m.orientation) for m in mtqs])
            dipole_log = actuator_log("commanded_magnetic_dipole", len(mtqs))
        else:
            mtqs = []
        if wheels and "reaction_wheel_torque" in needed_torques:
            from GenADCS.backends.python.hardware.ADCS_subsystem.actuators.reaction_wheel import reaction_wheel_axis
            wheel_axes = np.array([reaction_wheel_axis(w.orientation) for w in wheels])
            wheel_inertias = np.array([w.rotational_inertia for w in wheels], dtype=np.float64)
            wheel_limits = np.array([w.max_momentum for w in wheels], dtype=np.float64)
            wheel_log = actuator_log("commanded_wheel_torque", len(wheels))
            inertia = np.asarray(satellite.geometry.inertia, dtype=np.float64)
        else:
            wheels = []
        body_models = [m for m in dynamics.forces if type(m).__name__ == "BodyFixedForceModel"]
        body_models += [m for m in dynamics.torques if type(m).__name__ == "ConstantTorqueModel"]
        if body_models and dt is None and any(np.any(np.asarray(m.noise_factor) != 0.0) for m in body_models):
            raise ValueError("record_samples needs dt to evaluate noisy body disturbances")
        for row, (time, vector) in enumerate(zip(times, vectors)):
            q, rate, pos, vel = vector[:4], vector[4:7], vector[7:10], vector[10:13]
            jd = epoch_jd + time / 86400.0
            values = {}
            if body_models and (needed_forces | needed_torques) & {"disturbance_torque", "body_fixed_force", "body_fixed_torque"}:
                from GenADCS.backends.python.dynamics._body_disturbances import DISTURBANCE_STREAM
                from GenADCS.backends.python.dynamics.body_fixed_force_model import body_fixed_force
                from GenADCS.backends.python.dynamics.constant_torque_model import constant_torque
                tick = int(round(time / dt)) if dt else 0
                disturbance = np.zeros(3)
                leak_force = np.zeros(3)
                leak_torque = np.zeros(3)
                for k, model in enumerate(body_models):
                    factor = np.ascontiguousarray(model.noise_factor, dtype=np.float64)
                    if type(model).__name__ == "ConstantTorqueModel":
                        disturbance += constant_torque(np.asarray(model.torque_b, dtype=np.float64), factor,
                                                       np.uint64(seed), tick, DISTURBANCE_STREAM + k)
                    else:
                        arm = np.zeros(3) if model.point_b is None else np.asarray(model.point_b, dtype=np.float64) - center_of_mass
                        force_i, torque_b = body_fixed_force(np.ascontiguousarray(q), np.asarray(model.force_b, dtype=np.float64),
                                                             arm, factor, np.uint64(seed), tick, DISTURBANCE_STREAM + k)
                        leak_force += force_i
                        leak_torque += torque_b
                values["disturbance_torque"] = disturbance
                values["body_fixed_force"] = leak_force
                values["body_fixed_torque"] = leak_torque
            else:
                values["disturbance_torque"] = np.zeros(3)
                values["body_fixed_force"] = np.zeros(3)
                values["body_fixed_torque"] = np.zeros(3)
            if "relative_earth_vector" in diagnostics:
                values["relative_earth_vector"] = -pos
            if diagnostics & sun_fields:
                if environment.ephemeris is None:
                    raise ValueError("Sun diagnostics require an ephemeris")
                sun = 1000.0 * np.asarray(environment.ephemeris.position(BODY_SUN, utc_jd_to_tdb_jd(jd)))
                values["relative_sun_vector"] = sun - pos
                if "eclipse_state" in diagnostics:
                    values["eclipse_state"] = [eclipse_state(pos, sun, radius, SUN_RADIUS_M)[0]]
            if record_density or record_velocity:
                if environment.atmosphere is None:
                    raise ValueError("atmospheric diagnostics require an atmosphere")
                if record_density:
                    values["atmospheric_density"] = [environment.atmosphere.density(pos, jd)]
                if record_velocity:
                    values["relative_atmospheric_velocity"] = vel - co_rotating_atmosphere_velocity(pos, jd)
            if "magnetic_field" in diagnostics:
                if environment.magnetic_field is None:
                    raise ValueError("magnetic_field requires an environment magnetic model")
                values["magnetic_field"] = environment.magnetic_field.field_inertial_tesla(pos, jd)
            if needed_forces:
                r = np.linalg.norm(pos)
                central = -mu * mass * pos / r**3
                if "gravity_force" in needed_forces:
                    values["gravity_force"] = central
                zonal = model_by_name.get("ZonalForceModel") if needed_forces.intersection(zonal_fields) else None
                coefficients = np.asarray(zonal.coefficients_for_radius(radius)) if zonal is not None else np.zeros(5)
                for index, name in enumerate(zonal_fields):
                    if name not in needed_forces:
                        continue
                    if coefficients[index] == 0:
                        values[name] = np.zeros(3)
                    else:
                        selected = np.zeros(5)
                        selected[index] = coefficients[index]
                        values[name] = mass * gravity_acceleration_inertial_m_s2(pos, jd, mu, radius, selected) - central
                for name, model_name in force_models.items():
                    if name not in needed_forces:
                        continue
                    model = model_by_name.get(model_name)
                    if model is None:
                        values[name] = np.zeros(3)
                    elif name == "aerodynamic_force":
                        values[name] = model.evaluate(pos, vel, q, jd, environment)
                    elif name == "solar_radiation_force":
                        values[name] = model.evaluate(pos, q, jd, environment)
                    else:
                        values[name] = model.evaluate(pos, jd)
                if "thruster_force" in needed_forces:
                    values["thruster_force"] = np.zeros(3)
                    if thrusters and thruster_force_applied:
                        firing = thruster_log[row] != 0.0
                        force_b = (thruster_thrust[firing, None] * thruster_axes[firing]).sum(axis=0)
                        values["thruster_force"] = body_to_inertial(force_b, np.ascontiguousarray(q))
                if needed_forces & {"environmental_force", "total_force"}:
                    values["environmental_force"] = sum((values[name] for name in ENVIRONMENT_FORCE_FIELDS), np.zeros(3))
                if needed_forces & {"AOCS_force", "total_force"}:
                    values["AOCS_force"] = sum((values[name] for name in AOCS_FORCE_FIELDS), np.zeros(3))
                if "total_force" in diagnostics:
                    values["total_force"] = values["gravity_force"] + values["environmental_force"] + values["AOCS_force"]
            if needed_torques:
                for name, model_name in torque_models.items():
                    if name not in needed_torques:
                        continue
                    model = model_by_name.get(model_name)
                    if model is None:
                        values[name] = np.zeros(3)
                    elif name == "gravity_gradient_torque":
                        values[name] = model.evaluate(pos, q, environment)
                    elif name == "aerodynamic_torque":
                        values[name] = model.evaluate(pos, vel, q, jd, environment)
                    else:
                        values[name] = model.evaluate(pos, q, jd, environment)
                if "thruster_torque" in needed_torques:
                    values["thruster_torque"] = np.zeros(3)
                    if thrusters:
                        firing = thruster_log[row] != 0.0
                        forces_b = thruster_thrust[firing, None] * thruster_axes[firing]
                        values["thruster_torque"] = np.cross(thruster_arms[firing], forces_b).sum(axis=0)
                if "magnetorquer_torque" in needed_torques:
                    values["magnetorquer_torque"] = np.zeros(3)
                    if mtqs and np.any(dipole_log[row] != 0.0):
                        if environment.magnetic_field is None:
                            raise ValueError("magnetorquer_torque requires an environment magnetic model")
                        field_i = np.asarray(environment.magnetic_field.field_inertial_tesla(pos, jd), dtype=np.float64)
                        values["magnetorquer_torque"] = static_residual_dipole_torque(
                            mtq_axes.T @ dipole_log[row], field_i, np.ascontiguousarray(q))
                if "reaction_wheel_torque" in needed_torques:
                    values["reaction_wheel_torque"] = np.zeros(3)
                    if wheels:
                        other = sum((values[name] for name in (*ENVIRONMENT_TORQUE_FIELDS, "thruster_torque",
                                                               "magnetorquer_torque")), np.zeros(3))
                        values["reaction_wheel_torque"] = _wheel_motor_torque(
                            wheel_axes, wheel_inertias, wheel_limits, wheel_log[row], vector[13:], rate,
                            inertia, other)
                if needed_torques & {"environmental_torque", "total_torque"}:
                    values["environmental_torque"] = sum((values[name] for name in ENVIRONMENT_TORQUE_FIELDS), np.zeros(3))
                if needed_torques & {"AOCS_torque", "total_torque"}:
                    values["AOCS_torque"] = sum((values[name] for name in AOCS_TORQUE_FIELDS), np.zeros(3))
                if "total_torque" in diagnostics:
                    values["total_torque"] = values["environmental_torque"] + values["AOCS_torque"]
            for name in diagnostics:
                output[name].append(values[name])
        fields.update({name: np.asarray(values, dtype=np.float64) for name, values in output.items()})
    sat_config = from_satellite(satellite, backend, environment)
    dipole_model = next(
        (m for m in getattr(dynamics, "torques", ()) if type(m).__name__ == "StaticResidualDipoleModel"),
        None,
    )
    if dipole_model is not None and hasattr(dipole_model, "dipole_b"):
        sat_config["residual_dipole"] = np.asarray(dipole_model.dipole_b, dtype=float).tolist()
    sat = SatelliteResult(times, fields, sat_config)
    return SimulationResult(epoch_jd, format.N, backend, {"sat_000": sat})
