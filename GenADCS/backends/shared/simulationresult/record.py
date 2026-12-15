"""Evaluate requested diagnostics only at recorded trajectory samples."""

import numpy as np
from typing import Any

from .satellite_configuration import from_satellite
from .simulationresult import SatelliteResult, SimulationResult, RESULT_FIELDS, SENSOR_FIELDS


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
_AUGMENTED_BLOCKS = {"estimated_sensor_biases": "estimate_bias=True on a sensor",
                     "estimated_inertia": "estimate_inertia=True",
                     "estimated_residual_dipole": "estimate_residual_dipole=True",
                     "estimated_external_torque": "estimate_external_torque=True"}
_CORE_ESTIMATE_FIELDS = frozenset({
    "estimated_attitude", "estimated_rate", "estimated_covariance",
    "estimated_attitude_covariance", "estimated_rate_covariance",
})
_NAN_WITHOUT_ESTIMATOR = _CORE_ESTIMATE_FIELDS | frozenset({
    "measurement_innovation", "measurement_innovation_covariance",
    "normalized_innovation_squared", "normalized_estimation_error_squared",
    "measurement_residual", "kalman_gain", "expected_reading_missing",
})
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


def check_requested_fields(
    format: Any, satellite: Any, environment: Any, dynamics: Any, *, hardware: bool = True
) -> None:
    """Raise for a requested field that this configuration cannot record.

    ``simulate`` calls this before integrating, so a missing model, estimator
    or state machine is reported at once and not after the whole run. The
    messages are those ``record_samples`` and ``simulate`` gave afterwards.
    ``format`` may be ``None`` (the default fields). Fields listed in an
    estimator's ``record`` count as requested.

    ``hardware=False`` skips checks on which hardware can record each field.
    Fleets share one format, but every member still needs the environment
    models used by its estimators.
    """
    requested = {name for name in RESULT_FIELDS if getattr(format, name, False)}
    adcs = getattr(satellite, "adcs", None)
    estimators = _estimators_of(satellite, "estimator")
    if getattr(environment, "magnetic_field", None) is None and any(
        getattr(estimator, "estimate_residual_dipole", False) for estimator in estimators
    ):
        raise ValueError("estimate_residual_dipole=True requires environment.magnetic_field")
    if hardware:
        # Any mode of an ADCS or OBC state machine may bring an estimator, and
        # until it does the estimate fields record NaN, so a field is only
        # unsatisfiable when no estimator can ever be present.
        orbit_estimators = _estimators_of(satellite, "orbit_estimator")
        for source in (*estimators, *orbit_estimators):
            requested |= set(getattr(source, "record", None) or ())
        for name in RESULT_FIELDS:
            if name not in requested or name not in _ESTIMATE_FIELDS:
                continue
            pool = orbit_estimators if name in _ORBIT_ESTIMATE_FIELDS else estimators
            if not pool:
                # With no estimator anywhere, a requested core estimate field
                # records NaN at the standard widths on every backend, and so do
                # the other attitude-filter diagnostics requested with it.
                if (name in _NAN_WITHOUT_ESTIMATOR and not estimators and not orbit_estimators
                        and requested & _CORE_ESTIMATE_FIELDS):
                    continue
                raise _estimator_error(name)
            if name in _AUGMENTED_BLOCKS and not any(_records_augmented_block(e, name) for e in pool):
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
) -> SimulationResult:
    """Build a result from recorded samples, evaluating diagnostics post hoc.

    ``seed`` and the plant step ``dt`` key the constant-torque and body-fixed
    force noise. The sample at elapsed time ``t`` reports the draw of plant
    step ``round(t / dt)``, the value held over the step that starts there.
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
    for name in requested & estimate_fields:
        if sensor_samples is None or name not in sensor_samples:
            raise _estimator_error(name)
        fields[name] = np.asarray(sensor_samples[name], dtype=np.float64)
    requested -= estimate_fields
    for name in (
        "obc_mode", "adcs_mode", "adcs_goal",
        "goal_attitude", "goal_rate",
        "feedforward_torque", "feedforward_attitude", "feedforward_rate",
        "reference_torque", "commanded_wheel_torque", "commanded_magnetic_dipole",
    ):
        if name in requested:
            if sensor_samples is None or name not in sensor_samples:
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
        zonal_fields = ("J2_force", "J3_force", "J4_force", "J5_force", "J6_force")
        force_fields = {"gravity_force", *zonal_fields, "lunisolar_force", "aerodynamic_force", "solar_radiation_force", "body_fixed_force", "total_force"}
        torque_fields = {"gravity_gradient_torque", "aerodynamic_torque", "solar_radiation_torque", "magnetic_torque",
                         "disturbance_torque", "body_fixed_torque", "total_torque"}
        needed_forces = force_fields if "total_force" in diagnostics else diagnostics & force_fields
        needed_torques = torque_fields if "total_torque" in diagnostics else diagnostics & torque_fields
        force_models = {"aerodynamic_force": "ProjectedAreaDragForceModel",
                        "solar_radiation_force": "ProjectedAreaSRPForceModel",
                        "lunisolar_force": "LunisolarForceModel"}
        torque_models = {"gravity_gradient_torque": "StaticGravityGradientModel",
                         "aerodynamic_torque": "ProjectedAreaDragTorqueModel",
                         "solar_radiation_torque": "ProjectedAreaSRPTorqueModel",
                         "magnetic_torque": "StaticResidualDipoleModel"}
        body_models = [m for m in dynamics.forces if type(m).__name__ == "BodyFixedForceModel"]
        body_models += [m for m in dynamics.torques if type(m).__name__ == "ConstantTorqueModel"]
        if body_models and dt is None and any(np.any(np.asarray(m.noise_factor) != 0.0) for m in body_models):
            raise ValueError("record_samples needs dt to evaluate noisy body disturbances")
        center_of_mass = np.asarray(getattr(satellite.geometry, "center_of_mass", np.zeros(3)), dtype=np.float64)
        for time, vector in zip(times, vectors):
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
                if "total_force" in diagnostics:
                    values["total_force"] = sum((values[name] for name in force_fields if name != "total_force"), np.zeros(3))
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
                if "total_torque" in diagnostics:
                    values["total_torque"] = sum((values[name] for name in torque_fields if name != "total_torque"), np.zeros(3))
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
