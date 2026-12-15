"""Python-facing orchestration for the compiled C++ propagators."""

import math
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, SupportsIndex

import numpy as np

from GenADCS.backends.shared._sgp4_time import start_epoch
from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult import MonteCarloResult, SimulationResult, SatelliteResult
from GenADCS.backends.shared.space_weather import warn_if_simulation_leaves_space_weather
from GenADCS.backends.shared.simulationresult.record import (
    check_requested_fields,
    drop_unrequested_fields,
    record_samples,
    with_actuator_logs,
)
from GenADCS.backends.shared.simulationresult.resultsformat import ResultsFormat
from GenADCS.backends.shared.split_solver import ignore_thruster_force, warn_thruster_force_ignored
from GenADCS.backends.shared.validation import (
    resolve_estimator_models,
    validate_simulation_config,
    warn_if_j_gravity_unused,
)


def _sensor_bias(sensor):
    """The sensor's bias model when it has one (drift, random walk or scale factor), else its constant bias."""
    model = getattr(sensor, "bias_model", None)
    if model is None or not (
        np.any(model.drift_rate) or np.any(model.std_bias) or np.any(model.scale_factor_error)
    ):
        return sensor.bias
    model = model.copy()
    model.bias = np.atleast_1d(np.array(sensor.bias, dtype=float))
    return model


def _to_cpp_sensor(sensor, sensors_mod):
    name = type(sensor).__name__
    cls = getattr(sensors_mod, name, None)
    if cls is None:
        raise TypeError(f"unsupported sensor {name!r}")
    if isinstance(sensor, cls):
        return sensor
    if name in ("Gyroscope", "Magnetometer", "Accelerometer"):
        converted = cls(
            sensor.position, sensor.orientation, sensor.misalignment,
            sensor.saturation_value, sensor.noise, _sensor_bias(sensor),
            estimate_bias=bool(getattr(sensor, "estimate_bias", False)),
        )
    elif name == "CoarseSunSensor":
        converted = cls(
            sensor.position, sensor.orientation, sensor.misalignment,
            sensor.normal, sensor.sensitivity, sensor.saturation_value,
            sensor.noise_variance, _sensor_bias(sensor), sensor.fov_half_angle,
            estimate_bias=bool(getattr(sensor, "estimate_bias", False)),
            albedo=float(getattr(sensor, "albedo", 0.0)),
            earth_radius=float(getattr(sensor, "earth_radius", 6378137.0)),
        )
    elif name in ("FineSunSensor", "FineEarthSensor"):
        converted = cls(
            sensor.position, sensor.orientation, sensor.misalignment,
            sensor.noise, _sensor_bias(sensor), sensor.fov_half_angles,
            estimate_bias=bool(getattr(sensor, "estimate_bias", False)),
        )
    elif name == "GNSS":
        converted = cls(
            sensor.noise, _sensor_bias(sensor),
            estimate_bias=bool(getattr(sensor, "estimate_bias", False)),
        )
    elif name == "AutonomousStarTracker":
        converted = cls(
            sensor.position, sensor.orientation, sensor.misalignment,
            sensor.saturation_value, sensor.noise, _sensor_bias(sensor),
            fov_half_angle=sensor.fov_half_angle,
            estimate_bias=bool(getattr(sensor, "estimate_bias", False)),
            earth_limb_margin=getattr(sensor, "earth_limb_margin", 0.0),
            min_stars=int(getattr(sensor, "min_stars", 0)),
            star_fov_half_angle=getattr(sensor, "star_fov_half_angle", np.deg2rad(10.0)),
            star_catalogue=(None if getattr(sensor, "use_environment_catalogue", False)
                            else getattr(sensor, "star_catalogue", None)),
            moon_exclusion_half_angle=getattr(sensor, "moon_exclusion_half_angle", 0.0),
        )
    else:
        raise TypeError(f"unsupported sensor {name!r}")
    if not getattr(sensor, "enabled", True):
        converted.enabled = False
    return converted


_PLAIN_ESTIMATORS = (
    "AttitudeMEKF",
    "AttitudeEKF",
    "AttitudeSequentialUKF",
    "AttitudeBatchedUKF",
    "AttitudeSequentialSRUKF",
)


def _propagation_kwargs(estimator, adcs):
    """Plain-filter propagation options; ``control_noise=None`` means each
    actuator's ``noise``, resolved here because the native runtime has no
    actuator noise."""
    noise = estimator.control_noise
    if noise is None and adcs is not None:
        noise = [float(w.noise) for w in getattr(adcs, "reaction_wheels", ())] + [
            float(m.noise) for m in getattr(adcs, "magnetorquers", ())
        ]
    return dict(
        propagation=estimator.propagation,
        inertia=estimator.inertia,
        disturbance_torques=list(estimator.disturbance_torques),
        control_noise=None if noise is None else np.asarray(noise, dtype=np.float64),
    )


def _check_estimator_environment(estimator, environment):
    """Reject dynamics-model disturbance torques the environment cannot supply."""
    if type(estimator).__name__ not in _PLAIN_ESTIMATORS:
        return
    if estimator.propagation != "dynamics":
        return
    names = tuple(estimator.disturbance_torques)
    if "srp" in names and getattr(environment, "ephemeris", None) is None:
        raise ValueError("the srp disturbance torque requires environment.ephemeris=DE421()")
    if "residual_dipole" in names and getattr(environment, "magnetic_field", None) is None:
        raise ValueError(
            "the residual_dipole disturbance torque requires a magnetic field model"
        )


def _check_adcs_estimators(adcs, environment):
    """Check the subsystem estimator and every mode estimator against the environment.

    Each estimator carries its own disturbance-torque model, so each is
    checked on its own.
    """
    _check_estimator_environment(getattr(adcs, "estimator", None), environment)
    machine = getattr(adcs, "state_machine", None)
    for mode in getattr(machine, "modes", ()):
        _check_estimator_environment(getattr(mode, "estimator", None), environment)


def _to_cpp_estimator(estimator, est_mod, adcs=None):
    if estimator is None:
        return None
    name = type(estimator).__name__
    cls = getattr(est_mod, name, None)
    if cls is None:
        raise TypeError(f"unsupported estimator {name!r}")
    if isinstance(estimator, cls) and (
        name not in _PLAIN_ESTIMATORS or estimator.control_noise is not None
    ):
        return estimator
    record = set(getattr(estimator, "record", ()))
    if name == "AttitudeQUEST":
        return cls(weights=estimator.weights, record=record)
    if name == "AttitudeTRIAD":
        return cls(record=record)
    if name == "AttitudeREQUEST":
        return cls(rho=estimator.rho, weights=estimator.weights, record=record)
    if name in ("AttitudeMEKF", "AttitudeEKF"):
        return cls(
            estimator.quaternion, estimator.rate, estimator.covariance,
            estimator.acceleration_psd, record=record,
            **_propagation_kwargs(estimator, adcs),
        )
    if name in ("AttitudeSequentialUKF", "AttitudeBatchedUKF", "AttitudeSequentialSRUKF"):
        kwargs = dict(alpha=estimator.alpha, beta=estimator.beta, kappa=estimator.kappa)
        if name != "AttitudeBatchedUKF":
            kwargs["fine_sensor_underweighting"] = estimator.fine_sensor_underweighting
            kwargs["fine_sensor_no_reading_update"] = estimator.fine_sensor_no_reading_update
        return cls(
            estimator.quaternion, estimator.rate, estimator.covariance,
            estimator.acceleration_psd, record=record, **kwargs,
            **_propagation_kwargs(estimator, adcs),
        )
    if name in ("AugmentedAttitudeMEKF", "AugmentedAttitudeUKF", "AugmentedAttitudeSRUKF"):
        kwargs = dict(
            sensor_bias_psd=estimator.sensor_bias_psd,
            initial_sensor_bias=estimator.initial_sensor_bias,
            estimate_inertia=estimator.estimate_inertia,
            initial_inertia=estimator.initial_inertia if estimator.estimate_inertia else None,
            inertia_psd=estimator.inertia_psd,
            estimate_residual_dipole=estimator.estimate_residual_dipole,
            initial_residual_dipole=estimator.initial_residual_dipole,
            residual_dipole_psd=estimator.residual_dipole_psd,
            estimate_external_torque=estimator.estimate_external_torque,
            initial_external_torque=estimator.initial_external_torque,
            external_torque_psd=estimator.external_torque_psd,
            inertia=estimator.inertia,
            record=record,
        )
        if name != "AugmentedAttitudeMEKF":
            kwargs.update(alpha=estimator.alpha, beta=estimator.beta, kappa=estimator.kappa)
        return cls(
            estimator.quaternion, estimator.rate, estimator.covariance,
            estimator.acceleration_psd, **kwargs,
        )
    raise TypeError(f"unsupported estimator {name!r}")


def _to_cpp_orbit_estimator(estimator, orbit_mod):
    if estimator is None:
        return None
    name = type(estimator).__name__
    cls = getattr(orbit_mod, name, None)
    if cls is None or name == "OrbitEstimator":
        raise TypeError(f"unsupported orbit estimator {name!r}")
    if isinstance(estimator, cls):
        return estimator
    record = set(getattr(estimator, "record", ()))
    frame = estimator.measurement_noise_frame
    if name == "OrbitGNSS":
        return cls(measurement_noise_frame=frame, record=record)
    return cls(
        estimator.position, estimator.velocity, estimator.covariance,
        estimator.process_noise, gravity_degree=estimator.gravity_degree,
        measurement_noise_frame=frame, record=record,
    )


def _as_cpp_adcs(adcs, estimator_adcs=None, native_estimators=None):
    """Native view of ``adcs``.

    ``estimator_adcs`` maps ``id(estimator)`` to the ADCS of that estimator's
    model satellite: its actuators' ``noise`` is the estimator's default
    control noise. ``native_estimators``, when given, is filled with
    ``id(estimator) -> native estimator`` for every estimator converted.
    """
    from .hardware.ADCS_subsystem import sensors as sensors_mod
    from .hardware.ADCS_subsystem.estimator import attitude_estimator as est_mod
    from .hardware.ADCS_subsystem.estimator import orbit_estimator as orbit_mod

    # The native loop detects estimator changes by pointer. Reuse the same
    # conversion across this subsystem and its modes so REQUEST keeps its history.
    converted = {}

    def convert_estimator(source):
        key = id(source)
        if key not in converted:
            owner = (estimator_adcs or {}).get(key, adcs)
            converted[key] = _to_cpp_estimator(source, est_mod, owner)
            if native_estimators is not None and source is not None:
                native_estimators[key] = converted[key]
        return converted[key]

    def convert_orbit_estimator(source):
        key = id(source)
        if key not in converted:
            converted[key] = _to_cpp_orbit_estimator(source, orbit_mod)
        return converted[key]

    sensors = tuple(_to_cpp_sensor(s, sensors_mod) for s in getattr(adcs, "sensors", ()))
    estimator = convert_estimator(getattr(adcs, "estimator", None))
    orbit_estimator = convert_orbit_estimator(getattr(adcs, "orbit_estimator", None))
    sm = getattr(adcs, "state_machine", None)
    sm_changed = False
    if sm is not None:
        new_modes = []
        for m in getattr(sm, "modes", ()):
            m_est = getattr(m, "estimator", None)
            cpp_m_est = convert_estimator(m_est)
            if cpp_m_est is not m_est:
                sm_changed = True
                new_modes.append(
                    SimpleNamespace(
                        name=m.name,
                        goal=m.goal,
                        controller=m.controller,
                        estimator=cpp_m_est,
                        reset_estimator=getattr(m, "reset_estimator", False),
                        sensors=m.sensors,
                        actuators=m.actuators,
                    )
                )
            else:
                new_modes.append(m)
        if sm_changed:
            sm = SimpleNamespace(
                initial=sm.initial,
                modes=new_modes,
                timeline=sm.timeline,
            )
    if (
        sensors == tuple(getattr(adcs, "sensors", ()))
        and estimator is getattr(adcs, "estimator", None)
        and orbit_estimator is getattr(adcs, "orbit_estimator", None)
        and not sm_changed
    ):
        return adcs
    return SimpleNamespace(
        N=adcs.N,
        sensors=sensors,
        # The user's sensors: device-mask keys (objects, classes, names) are
        # resolved against these, not against the converted copies.
        source_sensors=tuple(getattr(adcs, "sensors", ())),
        reaction_wheels=adcs.reaction_wheels,
        magnetorquers=adcs.magnetorquers,
        thrusters=getattr(adcs, "thrusters", ()),
        estimator=estimator,
        controller=getattr(adcs, "controller", None),
        state_machine=sm,
        orbit_estimator=orbit_estimator,
        use_estimated_orbit=bool(getattr(adcs, "use_estimated_orbit", True)),
    )


def _prepare_model(satellite, model_satellite, environment):
    """Prepared hardware and native ADCS of a model satellite, or ``(None, None)``.

    The model's own dynamics are not prepared: only its geometry and devices
    are read, so it is not checked against the truth dynamics models.
    """
    if model_satellite is None or model_satellite is satellite:
        return None, None
    from .propagation.coupled_propagators._coupled_dynamics import _prepare

    hardware = _prepare(model_satellite, environment, SimpleNamespace(forces=(), torques=()))
    adcs = model_satellite.adcs
    # Only the devices are read: the model's own flight software is ignored.
    devices = SimpleNamespace(
        N=adcs.N,
        sensors=adcs.sensors,
        reaction_wheels=adcs.reaction_wheels,
        magnetorquers=adcs.magnetorquers,
        thrusters=getattr(adcs, "thrusters", ()),
        estimator=None,
        controller=None,
        state_machine=None,
        orbit_estimator=None,
        use_estimated_orbit=True,
    )
    return hardware, _as_cpp_adcs(devices)


def _native_models(satellite, model_satellite, entries, environment):
    """The native ADCS and the keyword arguments that carry the models.

    Returns ``(native_adcs, kwargs)``. ``kwargs`` is empty without a model,
    so the default call is the one made before model satellites existed.
    Each estimator owns its model: ``estimator_models`` in ``kwargs`` holds
    one ``(native estimator, model hardware, model ADCS)`` triple per
    estimator with a model.
    """
    if model_satellite is satellite:
        model_satellite = None
    if model_satellite is None and all(model is None for _, model in entries):
        return _as_cpp_adcs(satellite.adcs), {}
    native_estimators = {}
    native_adcs = _as_cpp_adcs(
        satellite.adcs,
        {id(e): model.adcs for e, model in entries if model is not None},
        native_estimators,
    )
    prepared = {}

    def prepare(model):
        if id(model) not in prepared:
            prepared[id(model)] = _prepare_model(satellite, model, environment)
        return prepared[id(model)]

    model_runtime, model_adcs = (
        prepare(model_satellite) if model_satellite is not None else (None, None)
    )
    triples = [
        (native_estimators[id(e)], *prepare(model))
        for e, model in entries
        if model is not None
    ]
    return native_adcs, dict(
        model_runtime=model_runtime, model_adcs=model_adcs, estimator_models=triples
    )


@records_configuration()
def simulate(satellite, environment, dynamics, state, solver, backend="C", resultsformat=None, seed=0,
             model_satellite=None, estimator_models=None):
    """Integrate with the C++ propagator and assemble the sampled result in Python.

    ``model_satellite`` is the hardware the controllers and estimators assume
    and ``estimator_models`` gives single estimators their own model; see the
    Python backend's ``simulate``.
    """
    backend = normalize_backend(backend)  # "C" or "cpp"; case-sensitive
    if backend != "C":
        raise NotImplementedError(f"backend {backend!r} is not implemented for GenADCS C++")
    validate_simulation_config(satellite, backend, solver, dynamics)
    entry_models = resolve_estimator_models(satellite, model_satellite, estimator_models, backend)
    return _simulate_validated(
        satellite, environment, dynamics, state, solver, backend, resultsformat, seed,
        model_satellite, entry_models,
    )


def _simulate_validated(
    satellite: Any,
    environment: Any,
    dynamics: Any,
    state: Any,
    solver: Any,
    backend: str,
    resultsformat: ResultsFormat | None,
    seed: SupportsIndex,
    model_satellite: Any,
    entry_models: list[tuple[Any, Any]],
) -> SimulationResult:
    """Run with the configuration and model overrides checked at the public entry point."""
    warn_if_simulation_leaves_space_weather(environment, dynamics, state, solver)
    warn_if_j_gravity_unused(environment, dynamics, solver)
    from .solver import CoupledSolver, Solver
    from .state import State as CppState

    is_duck_state = (
        type(state).__name__ == "State"
        and hasattr(state, "attitude")
        and hasattr(state, "orbit")
        and hasattr(state, "internal")
    )
    if not (isinstance(state, CppState) or is_duck_state):
        raise TypeError("state must be a GenADCS State")
    if resultsformat is None:
        resultsformat = ResultsFormat()
    if not isinstance(resultsformat, ResultsFormat):
        raise TypeError("resultsformat must be a ResultsFormat")
    _check_adcs_estimators(satellite.adcs, environment)
    if isinstance(resultsformat.N, bool) or not isinstance(resultsformat.N, int) or resultsformat.N < 1:
        raise ValueError("ResultsFormat.N must be a positive integer")
    adcs = getattr(satellite, "adcs", None)
    estimator = getattr(adcs, "estimator", None)
    if estimator is not None and estimator.record:
        resultsformat = replace(resultsformat, **{name: True for name in estimator.record})
    orbit_estimator = getattr(adcs, "orbit_estimator", None)
    if orbit_estimator is not None and orbit_estimator.record:
        resultsformat = replace(resultsformat, **{name: True for name in orbit_estimator.record})
    # The AOCS force and torque fields are rebuilt from the actuator logs.
    requested_format = resultsformat
    resultsformat = with_actuator_logs(resultsformat, satellite, environment, "C")
    sensors = getattr(adcs, "sensors", ())
    sensor_every = getattr(adcs, "N", 1)
    if isinstance(sensor_every, bool) or sensor_every < 1:
        raise ValueError("ADCSSubsystem.N must be positive")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= int(seed) < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    seed = int(seed)
    if any(type(s).__name__ in ("CoarseSunSensor", "FineSunSensor", "AutonomousStarTracker") for s in sensors) and environment.ephemeris is None:
        raise ValueError("Sun and star tracker sensors require an ephemeris")
    # Before integrating: a field that cannot be recorded must not cost a run.
    check_requested_fields(resultsformat, satellite, environment, dynamics)

    is_solver = isinstance(solver, Solver) or type(solver).__name__ == "Solver"
    separate = is_solver and getattr(solver, "coupled", None) is None
    propagator = None
    sensor_rows = None
    diagnostic_fields = {
        name for name in (
            "estimated_attitude", "estimated_rate", "estimated_covariance",
            "estimated_attitude_covariance", "estimated_rate_covariance",
            "estimated_sensor_biases", "estimated_inertia",
            "estimated_residual_dipole", "estimated_external_torque",
            "estimated_position", "estimated_velocity", "estimated_orbit_covariance",
            "measurement_innovation", "measurement_innovation_covariance",
            "normalized_innovation_squared", "normalized_estimation_error_squared",
            "measurement_residual", "kalman_gain", "expected_reading_missing",
            "obc_mode", "adcs_mode", "adcs_goal",
            "goal_attitude", "goal_rate",
            "feedforward_torque", "feedforward_attitude", "feedforward_rate",
            "reference_torque", "commanded_wheel_torque", "commanded_magnetic_dipole",
            "thruster_enabled",
        ) if getattr(resultsformat, name)
    }
    if separate:
        if getattr(solver, "orbital", None) is None or getattr(solver, "attitude", None) is None:
            raise TypeError("separate Solver requires orbital and attitude solvers")
        orbital_source = solver.orbital.propagator
        attitude_source = solver.attitude.propagator
        tf = float(solver.tf)
        dt = float(orbital_source.dt)
        if not math.isfinite(tf) or tf < 0:
            raise ValueError("separate solvers require a finite nonnegative tf")
        if float(attitude_source.dt) != dt:
            raise ValueError("separate propagators require matching dt")
        ignore_force = ignore_thruster_force(solver)
        if ignore_force:
            warn_thruster_force_ignored(satellite)
        from .propagation.orbital_propagators import KeplerianOrbitalPropagator
        from .propagation.attitude_propagators import (
            RK4AttitudePropagator,
            ReferenceAttitudePropagator,
        )

        from .propagation.orbital_propagators import SGP4OrbitalPropagator

        sgp4_source = None
        if type(orbital_source).__name__ == "KeplerianOrbitalPropagator" and not isinstance(orbital_source, KeplerianOrbitalPropagator):
            orbital = KeplerianOrbitalPropagator(dt)
        elif isinstance(orbital_source, KeplerianOrbitalPropagator):
            orbital = orbital_source
        elif type(orbital_source).__name__ == "SGP4OrbitalPropagator":
            # A Python- or Rust-backend instance works too: only its TLE and
            # fit settings cross over, and the fitted TLE is written back.
            sgp4_source = orbital_source
            orbital = orbital_source
        else:
            raise TypeError("C++ separate simulation requires a Keplerian or SGP4 orbit propagator")

        if type(attitude_source).__name__ == "RK4AttitudePropagator":
            attitude = RK4AttitudePropagator(dt)
        elif type(attitude_source).__name__ == "ReferenceAttitudePropagator":
            from .propagation.attitude_propagators.reference_attitude_propagator import ReferenceAttitudePropagator as NativeReference
            mode_names = {0: "nadir", 1: "along-track", 2: "sun"}
            raw_mode = getattr(attitude_source, "mode", "sun")
            if isinstance(raw_mode, str):
                mode = raw_mode
            else:
                mode = mode_names[int(raw_mode)]
            attitude = NativeReference(dt, mode)
        elif isinstance(attitude_source, (RK4AttitudePropagator, ReferenceAttitudePropagator)):
            attitude = attitude_source
        else:
            raise TypeError("C++ separate simulation requires RK4 or reference attitude propagation")

        from .propagation._separate import (
            simulate_uncoupled,
        )
        from .propagation.coupled_propagators._state_layout import pack_state
        initial = pack_state(state, state.internal.wheel_momentum.size)
        mu = float(environment.planetary_body.gravitational_parameter)
        epoch = state.orbit.julian_date
        if isinstance(attitude, RK4AttitudePropagator):
            attitude_mode = "rk4"
        else:
            if attitude.mode == 2 and environment.ephemeris is None:
                raise ValueError("Sun-pointing reference attitude requires an ephemeris")
            attitude_mode = {0: "nadir", 1: "along-track", 2: "sun"}[attitude.mode]
        from .propagation.coupled_propagators._coupled_dynamics import _prepare
        runtime = _prepare(satellite, environment, dynamics)
        native_adcs, model_kwargs = _native_models(
            satellite, model_satellite, entry_models, environment
        )
        sgp4_tle = None
        sgp4_residual_s = 0.0
        if sgp4_source is not None:
            epoch, sgp4_residual_s = start_epoch(state.orbit)
            sgp4_tle = _bind_sgp4(sgp4_source, state.orbit, runtime)
        times, vectors, sensor_rows = simulate_uncoupled(
            initial, mu, epoch, dt, tf, resultsformat.N, runtime,
            native_adcs, seed, diagnostic_fields, attitude_mode,
            solver.progress, solver.progress_chunk_steps,
            getattr(satellite, "obc", None), ignore_force, sgp4_tle, sgp4_residual_s,
            **model_kwargs,
        )
        dt = orbital.dt
    else:
        solver = solver.coupled if is_solver else solver
        if not (isinstance(solver, CoupledSolver) or type(solver).__name__ == "CoupledSolver"):
            raise TypeError("solver must be a CoupledSolver or a Solver containing one")
        propagator = solver.propagator
        dt = propagator.dt
        from .propagation._separate import simulate_coupled
        from .propagation.coupled_propagators._coupled_dynamics import _prepare
        from .propagation.coupled_propagators._state_layout import pack_state
        prop_name = type(propagator).__name__
        if prop_name not in ("CoupledRK4Propagator", "CoupledDOP853Propagator"):
            raise TypeError("native coupled simulation requires RK4 or DOP853")
        adaptive = prop_name == "CoupledDOP853Propagator"
        runtime = _prepare(satellite, environment, dynamics)
        native_adcs, model_kwargs = _native_models(
            satellite, model_satellite, entry_models, environment
        )
        initial = pack_state(state, runtime.wheel_commands.size)
        atol = (np.array([propagator.atol[0]]) if propagator._scalar_atol else propagator.atol) if adaptive else np.array([1e-12])
        times, vectors, sensor_rows = simulate_coupled(
            initial, state.orbit.julian_date, dt, float(solver.tf), resultsformat.N,
            runtime, native_adcs, seed, diagnostic_fields, adaptive,
            propagator.rtol if adaptive else 1e-9, atol,
            propagator.max_step if adaptive else dt,
            propagator.min_step if adaptive else 1e-6,
            solver.progress, solver.progress_chunk_steps,
            getattr(satellite, "obc", None),
            **model_kwargs,
        )
    times = np.asarray(times, dtype=float)
    vectors = np.asarray(vectors, dtype=float)
    if times.ndim != 1 or times.size < 1:
        raise ValueError("propagator.integrate must return at least one sample")
    if vectors.ndim != 2 or vectors.shape[0] != times.size or vectors.shape[1] < 13:
        raise ValueError("state vectors must have matching rows and at least 13 columns")

    from .propagation._separate import recorded_rows
    on_grid = recorded_rows(times, dt, resultsformat.N)
    if sensor_rows is not None:
        sensor_rows = {name: values[on_grid] for name, values in sensor_rows.items()}
    record_args = (times[on_grid], vectors[on_grid], resultsformat,
                   satellite, environment, dynamics, state.orbit.julian_date, "C")
    record_kwargs = dict(seed=seed, dt=float(dt), thruster_force_applied=not (separate and ignore_force))
    if sensor_rows is None:
        result = record_samples(*record_args, **record_kwargs)
    else:
        result = record_samples(*record_args, sensor_rows, **record_kwargs)
    return drop_unrequested_fields(result, requested_format, resultsformat)


def _bind_sgp4(propagator, orbit, runtime):
    """Fit or reuse the propagator's TLE; B* comes from a drag force or torque if any."""
    from .propagation.orbital_propagators import average_bstar

    bstar = None
    if bool(runtime.drag_force) or bool(runtime.drag_torque):
        bstar = average_bstar(runtime.areas, runtime.drag_coefficients, runtime.mass)
    propagator.bind(orbit, bstar)
    return tuple(propagator.tle)


__all__ = ["MonteCarloResult", "ResultsFormat", "SatelliteResult", "SimulationResult", "simulate"]
