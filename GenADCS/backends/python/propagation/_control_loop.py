"""Shared Numba control-loop and state-machine helpers for uncoupled and coupled propagators."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import cast

import numpy as np
from numba import njit
from numba.extending import register_jitable

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import (
    BODY_SUN,
    SUN_RADIUS_M,
    eclipse_state,
    ephemeris_position,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.controller import (
    CTRL_ATTITUDE,
    CTRL_BCROSS,
    CTRL_BDOT,
    CTRL_CUSTOM,
    CTRL_LOVERA,
    CTRL_MAGSPIN,
    CTRL_NONE,
    CTRL_WISNIEWSKI,
    CTRL_WISNIEWSKI_PD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import (
    ControllerRuntime,
    ControllerTable,
    init_controller_work,
    prepare_controllers,
    step_controller,
    step_controller_py,
    sync_actuator_enable,
    validate_desaturation_targets,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    OrbitRuntime,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    EST_QUEST,
    EST_REQUEST,
    EST_TRIAD,
    FAULT_AGE,
    GYRO_VALID,
    HOLD_COMMAND,
    TERMINAL,
    UNAVAILABLE,
    EstimatorRuntime,
    EstimatorTable,
    build_estimator_table,
    end_actuator_interval,
    snapshot_thrusters,
    thruster_history,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    SensorConfig,
    prepare_sensors,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    GOAL_ANGULAR_RATE,
    GOAL_NONE,
    GOAL_QUATERNION,
    GOAL_SUN,
    GOAL_TWO_VECTOR,
    GOAL_VECTOR,
    ADCSSMRuntime,
    GoalTable,
    apply_hw_mask,
    enabled_bitmask,
    evaluate_goal,
    goal_pointing_axis,
    init_adcs_work,
    pointing_roll,
    prepare_adcs_sm,
    require_goal_field_model,
    step_adcs_sm,
)
from GenADCS.backends.python.hardware.OBC_subsystem.runtime import (
    OBCRuntime,
    PendingReadings,
    _merge_adcs_command,
    _rate_norm,
    _step_obc_core,
    init_obc_work,
    prepare_obc,
    unavailable_signal,
)
from GenADCS.backends.python.hardware.satellite import Satellite
from GenADCS.backends.python.helpers.math.dynamics import bus_inertia_excluding_rotors
from GenADCS.backends.python.helpers.math.time._time_grid import time_reached
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    RuntimeParameters,
    prepare_runtime,
)
from GenADCS.backends.shared import _runtime_spec as layout
from GenADCS.backends.shared._runtime_spec import (
    ESTIMATOR_FAILED_SLOT,
    SENSOR_GYROSCOPE,
    UNAVAILABLE_SLOT,
)
from GenADCS.backends.shared.simulationresult import control_log as ctrl

# A model satellite only describes hardware: its own dynamics models are not
# prepared, so they are not checked against its geometry.
_NO_DYNAMICS = SimpleNamespace(forces=(), torques=())


def prepare_model(
    satellite: Satellite,
    model_satellite: Satellite | None,
    runtime: RuntimeParameters,
    sensor_config: SensorConfig,
    environment: Environment,
) -> tuple[RuntimeParameters, SensorConfig]:
    """Return the runtime and sensor arrays one model satellite describes.

    Without a model satellite these are the truth ``runtime`` and
    ``sensor_config`` objects themselves. With one, the inertia, wheel and
    magnetorquer geometry and limits, and every sensor parameter come from
    the model. The views share the environment and sensor enable flags.
    The controller allocates against its model before the plant enforces
    its own actuator limits.
    """
    if model_satellite is None or model_satellite is satellite:
        return runtime, sensor_config
    hardware = prepare_runtime(model_satellite, environment, _NO_DYNAMICS, is_model=True)
    dipole = getattr(model_satellite, "model_residual_dipole", None)
    model_runtime = runtime._replace(
        normals=hardware.normals,
        arms=hardware.arms,
        areas=hardware.areas,
        drag_coefficients=hardware.drag_coefficients,
        optical_coefficients=hardware.optical_coefficients,
        dipole=runtime.dipole if dipole is None else dipole,
        thruster_axes=hardware.thruster_axes,
        thruster_arms=hardware.thruster_arms,
        thruster_thrust=hardware.thruster_thrust,
        inertia=hardware.inertia,
        inverse_inertia=hardware.inverse_inertia,
        wheel_axes=hardware.wheel_axes,
        wheel_inertias=hardware.wheel_inertias,
        wheel_max_torque=hardware.wheel_max_torque,
        inverse_bus_inertia=hardware.inverse_bus_inertia,
        wheel_max_momentum=hardware.wheel_max_momentum,
        mtq_axes=hardware.mtq_axes,
        mtq_max_dipole=hardware.mtq_max_dipole,
    )
    model_config = prepare_sensors(
        model_satellite.adcs.sensors if sensor_config[0].size else [], environment
    )
    return model_runtime, model_config._replace(enabled=sensor_config.enabled)


def model_bus_inertia(model_runtime: RuntimeParameters) -> np.ndarray:
    """Inertia without the wheel rotors' spin-axis inertia."""
    return bus_inertia_excluding_rotors(
        model_runtime.inertia, model_runtime.wheel_axes, model_runtime.wheel_inertias
    )


def prepare_control_loop(
    satellite: Satellite,
    runtime: RuntimeParameters,
    wheel_torque_limits: np.ndarray,
    bus_inertia: np.ndarray,
    sensor_config: SensorConfig | None = None,
    environment: Environment | None = None,
    model_satellite: Satellite | None = None,
    estimator_models: list[tuple[object, Satellite | None]] | None = None,
    member: int = 0,
) -> tuple[
    ControllerRuntime,
    ADCSSMRuntime,
    OBCRuntime,
    int,
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    EstimatorRuntime,
    int,
    EstimatorTable,
    RuntimeParameters,
]:
    """Prepare ADCS state machine, controllers, estimators, and OBC runtime.

    The last two entries are the estimator table's index of the subsystem
    estimator and the ``EstimatorTable`` itself (for the live buffers and the
    recorded layout).

    ``model_satellite`` is the hardware the controllers assume (``None``: the
    satellite, with the given ``wheel_torque_limits`` and ``bus_inertia``).
    ``estimator_models`` holds one ``(estimator, model satellite or None)``
    pair per estimator (``resolve_estimator_models``): each estimator-table
    row gets its own sensor models, inertia and actuator axes from its pair.
    Both need the truth ``sensor_config`` and the ``environment``.
    """
    goal_table = GoalTable()
    ctrl_table = ControllerTable()
    if sensor_config is None:
        if model_satellite is not None or estimator_models is not None:
            raise ValueError("a model satellite needs the truth sensor configuration")
        sensor_config = prepare_sensors([], environment) if environment is not None else None
    # What the controllers assume.
    ctrl_runtime = runtime
    ctrl_sensors = satellite.adcs.sensors
    ctrl_orientation = None
    if model_satellite is not None and model_satellite is not satellite:
        ctrl_runtime, ctrl_config = prepare_model(
            satellite, model_satellite, runtime, sensor_config, environment
        )
        ctrl_sensors = model_satellite.adcs.sensors
        ctrl_orientation = ctrl_config[1]
        wheel_torque_limits = ctrl_runtime.wheel_max_torque
        if np.any(wheel_torque_limits > runtime.wheel_max_torque) or np.any(
            ctrl_runtime.mtq_max_dipole > runtime.mtq_max_dipole
        ):
            runtime = runtime._replace(
                requested_wheel=runtime.wheel_commands.copy(),
                requested_dipole=runtime.dipole_commands.copy(),
                limit_commands=True,
            )
        # Preserve the solver's own rounding when the bus is unchanged.
        # Split propagation recovers J_bus from its precomputed inverse.
        if not np.array_equal(ctrl_runtime.inverse_bus_inertia, runtime.inverse_bus_inertia):
            bus_inertia = model_bus_inertia(ctrl_runtime)
    # One table row per estimator (subsystem and modes), each with its own
    # covariance size and its own model satellite; prepare_adcs_sm looks the
    # mode estimators up again.
    est_table, est_inherit = build_estimator_table(
        satellite.adcs, runtime.inertia, estimator_models
    )
    adcs_sm_runtime = prepare_adcs_sm(
        satellite.adcs.state_machine,
        goal_table,
        ctrl_table,
        sensors=satellite.adcs.sensors,
        reaction_wheels=satellite.adcs.reaction_wheels,
        magnetorquers=satellite.adcs.magnetorquers,
        thrusters=satellite.adcs.thrusters,
        estimator_table=est_table,
        estimator_inherit=est_inherit,
    )
    default_ctrl_idx = (
        ctrl_table.register(satellite.adcs.controller) if not adcs_sm_runtime.enabled else 0
    )
    ctrl_rt = prepare_controllers(
        (),
        ctrl_sensors,
        ctrl_runtime.mtq_axes,
        ctrl_runtime.mtq_max_dipole,
        ctrl_table,
        wheel_axes=ctrl_runtime.wheel_axes,
        wheel_max_torque=wheel_torque_limits,
        total_inertia=ctrl_runtime.inertia,
        bus_inertia=bus_inertia,
        sensor_orientation=ctrl_orientation,
    )
    # The controller plans against its model. The plant enforces its own limits.
    validate_desaturation_targets(ctrl_rt, ctrl_runtime.wheel_max_momentum)
    obc_runtime = prepare_obc(
        satellite.obc,
        adcs_sm_runtime,
        goal_table,
        sensors=satellite.adcs.sensors,
        reaction_wheels=satellite.adcs.reaction_wheels,
        magnetorquers=satellite.adcs.magnetorquers,
        thrusters=satellite.adcs.thrusters,
    )
    if obc_runtime.enabled:
        from GenADCS.backends.shared.session import _claim_session

        # Guards and FDIR use the controller's assumed capacity. Keep the
        # physical wheels for device masks and momentum saturation.
        obc_runtime = obc_runtime._replace(
            rw_max_momentum=ctrl_runtime.wheel_max_momentum, reference_radius_m=runtime.radius
        )

        if _claim_session(member) is not None:
            obc_runtime = obc_runtime._replace(session_times=np.array([0.0, np.inf]))
    g_kinds, g_params, g_names = goal_table.to_arrays()
    adcs_sm_runtime = adcs_sm_runtime._replace(
        goal_kinds=g_kinds, goal_params=g_params, goal_names=g_names
    )
    require_goal_field_model(g_kinds, runtime.magnetic_kind)
    # Mirror the C++/Rust backends: an eclipse/Sun-angle OBC condition or a
    # Sun goal falls back to the bundled DE421 kernel when the environment
    # carries no ephemeris, so the Sun-dependent triggers still fire.
    if (
        obc_runtime.has_eclipse_cond
        or obc_runtime.has_sun_cond
        or bool(np.any(g_kinds == GOAL_SUN))
    ) and runtime.ephemeris_segments.shape[0] == 0:
        from GenADCS.backends.python.environment.ephemeris import DE421

        ephemeris = DE421()
        runtime = runtime._replace(
            ephemeris_segments=ephemeris._segments,
            ephemeris_times=ephemeris._times,
            ephemeris_data=ephemeris._data,
        )
    rw_enabled = np.asarray([w.enabled for w in satellite.adcs.reaction_wheels], dtype=np.bool_)
    mtq_enabled = np.asarray([m.enabled for m in satellite.adcs.magnetorquers], dtype=np.bool_)
    base_wheel_max = ctrl_rt.wheel_max_torque.copy()
    base_mtq_max = ctrl_rt.mtq_max_dipole.copy()
    obc_every = int(satellite.obc.N) if satellite.obc is not None and obc_runtime.enabled else 0
    # An OBC binds goals even without an ADCS state machine, so the ADCS side
    # steps whenever either exists (as the split solver, C++ and Rust do).
    adcs_sm_every = int(satellite.adcs.N) if (adcs_sm_runtime.enabled or obc_every > 0) else 0
    return (
        ctrl_rt,
        adcs_sm_runtime,
        obc_runtime,
        default_ctrl_idx,
        obc_every,
        adcs_sm_every,
        rw_enabled,
        mtq_enabled,
        base_wheel_max,
        base_mtq_max,
        _estimator_runtime(est_table, satellite, runtime, sensor_config, environment, obc_every),
        est_inherit,
        est_table,
        runtime,
    )


def _estimator_runtime(
    est_table: EstimatorTable,
    satellite: Satellite,
    runtime: RuntimeParameters,
    sensor_config: SensorConfig | None,
    environment: Environment | None,
    obc_every: int,
) -> EstimatorRuntime:
    """Flatten the estimator table with each row's own model satellite.

    A row without a model holds the truth runtime's actuator axes and the
    truth sensor configuration, with its own policy for saturated readings.
    """
    views: dict[int, tuple[RuntimeParameters, SensorConfig]] = {}
    model_runtimes: list[RuntimeParameters | None] = []
    sensor_models: list[SensorConfig | None] = []
    for model in est_table.model_satellites:
        if model is None or sensor_config is None or environment is None:
            model_runtimes.append(None)
            sensor_models.append(sensor_config)
            continue
        if id(model) not in views:
            views[id(model)] = prepare_model(
                satellite, cast(Satellite, model), runtime, sensor_config, environment
            )
        model_runtimes.append(views[id(model)][0])
        sensor_models.append(views[id(model)][1])
    from GenADCS.backends.shared._runtime_spec import SENSOR_GYROSCOPE, SENSOR_MAGNETOMETER

    from ..hardware.ADCS_subsystem.estimator.attitude_estimator.base import saturation_settings

    for row, estimator in enumerate(est_table.objects):
        config = sensor_models[row]
        if config is None or estimator is None or not hasattr(estimator, "saturation_policy"):
            continue
        # Model devices can be shared across modes with different policies.
        # Only estimator-owned gyro/magnetometer rows use these two slots.
        policy = saturation_settings(estimator.saturation_policy, estimator.saturation_inflation)
        scalars = config.scalars.copy()
        vector_sensor = (config.code == SENSOR_GYROSCOPE) | (config.code == SENSOR_MAGNETOMETER)
        scalars[vector_sensor, 1:3] = policy
        sensor_models[row] = config._replace(scalars=scalars)
    models = est_table.build_models(satellite, runtime, model_runtimes)
    return est_table.to_runtime(
        models,
        thruster_changes=thruster_history(models, runtime, satellite.adcs.N, obc_every),
        sensor_models=None if sensor_config is None else tuple(sensor_models),
        wheel_axes=np.stack([(runtime if m is None else m).wheel_axes for m in model_runtimes]),
        mtq_axes=np.stack([(runtime if m is None else m).mtq_axes for m in model_runtimes]),
    )


@njit(cache=True, nogil=True)
def _obc_sun_position_km(
    cur_jd: float, segments: np.ndarray, times: np.ndarray, data: np.ndarray
) -> np.ndarray:
    """Report the failing OBC tick even in a compiled propagation loop."""
    try:
        return ephemeris_position(BODY_SUN, utc_jd_to_tdb_jd(cur_jd), segments, times, data)
    except Exception:  # noqa: BLE001, S110 - Numba allows only Exception (see below)
        # Numba only catches Exception and must leave the handler before
        # raising a new exception with the dynamic Julian date.
        pass
    raise ValueError("OBC Sun position unavailable at UTC JD", cur_jd)


@njit(cache=True, nogil=True)
def _pointing_state(
    state: np.ndarray,
    estimator_kind: int,
    estimate_q: np.ndarray,
    machine: ADCSSMRuntime,
    goal: int,
) -> np.ndarray:
    """Resolve the free roll from the same attitude the feedback law sees."""
    if estimator_kind > 0 and pointing_roll(goal, machine.goal_kinds, machine.goal_params) == 0:
        # Retain the caller's orbit and leave both the plant and the log reference intact.
        state = state.copy()
        state[layout.QUATERNION] = estimate_q
    return state


@njit(cache=True, nogil=True)
def _orbital_goal(goal: int) -> bool:
    return goal not in (GOAL_NONE, GOAL_QUATERNION, GOAL_ANGULAR_RATE, GOAL_VECTOR, GOAL_TWO_VECTOR)


@njit(cache=True, nogil=True)
def check_obc_inputs(
    rules: OBCRuntime, work: np.ndarray, mode: int, time: float, orbit: OrbitRuntime | None
) -> None:
    if orbit is not None and orbit.sources.strict and work[UNAVAILABLE_SLOT] != 0:
        raise ValueError(
            "OBC condition needs "
            + unavailable_signal(rules, int(work[UNAVAILABLE_SLOT]))
            + ". satellite, mode, t=, condition",
            orbit.sources.member,
            mode,
            time,
            int(work[UNAVAILABLE_SLOT]),
        )


@njit(cache=True, nogil=True)
def compute_obc_cond_inputs(
    obc_runtime: OBCRuntime,
    adcs_sm_runtime: ADCSSMRuntime,
    goal_idx: int,
    y: np.ndarray,
    cur_jd: float,
    runtime: RuntimeParameters,
    estimator_kind: int,
    estimate_q: np.ndarray,
    estimate_w: np.ndarray,
    estimate_p: np.ndarray,
    unavailable: bool = False,
    failed: bool = False,
    gyro_valid: bool = False,
    orbit: OrbitRuntime | None = None,
    before_sampling: bool = False,
    has_gyro: bool = False,
):
    """Resolve OBC comparisons from the selected prior or last completed update."""
    ace_rad = np.nan
    rate_err = np.nan
    has_goal_rate = False
    cold = estimate_p.size > 0 and estimator_kind in (EST_QUEST, EST_TRIAD, EST_REQUEST)
    est_valid = (
        not unavailable
        and not cold
        and (not estimator_kind or (np.all(np.isfinite(estimate_q)) and np.any(estimate_q != 0.0)))
    )
    # A valid gyro observation and a two-direction fix are independent.
    determination = estimator_kind in (EST_QUEST, EST_TRIAD, EST_REQUEST)
    rate_valid = not failed and (gyro_valid if determination else est_valid)
    rate = estimate_w if estimator_kind else y[layout.RATES]
    onboard = y
    q = estimate_q if estimator_kind else y[layout.QUATERNION]
    attitude_valid = est_valid
    has_orbit = True
    if orbit is not None and orbit.sources.selected:
        # OBC precedes sampling. Read the prior or previous solution without
        # altering either the state seen by sensors or the interactive log.
        onboard = y.copy()
        if orbit.wheels.speed.size:
            # The initial OBC tick precedes acquisition. A partial vector is
            # insufficient for aggregate wheel conditions and fault monitors.
            if np.all(np.isfinite(orbit.wheels.momentum)):
                onboard[13:] = orbit.wheels.momentum
            else:
                onboard[13:] = np.nan
        est_valid = est_valid and estimator_kind > 0
        attitude_valid = orbit.sources.ideal_attitude or est_valid
        if orbit.sources.ideal_attitude:
            q = y[layout.QUATERNION]
        if attitude_valid:
            onboard[layout.QUATERNION] = q
        else:
            onboard[layout.QUATERNION] = np.nan
        if orbit.sources.ideal_rate:
            rate = y[layout.RATES]
            rate_valid = True
        elif not estimator_kind:
            rate_valid = False
        if rate_valid:
            onboard[layout.RATES] = rate
        else:
            onboard[layout.RATES] = np.nan
        if orbit.use_estimated:
            has_orbit = orbit.status[0] != 0
            if has_orbit:
                onboard[layout.ORBIT] = orbit.x
            else:
                onboard[layout.ORBIT] = np.nan
    body_rate = _rate_norm(rate[0], rate[1], rate[2]) if rate_valid else np.nan
    # A moving direction needs a roll reference to express its rate in body axes.
    if (
        (obc_runtime.has_ace_cond or obc_runtime.has_rate_err_cond)
        and 0 < goal_idx < adcs_sm_runtime.goal_kinds.size
        and (has_orbit or not _orbital_goal(adcs_sm_runtime.goal_kinds[goal_idx]))
        and (
            attitude_valid
            or pointing_roll(goal_idx, adcs_sm_runtime.goal_kinds, adcs_sm_runtime.goal_params) != 0
            or adcs_sm_runtime.goal_kinds[goal_idx] == GOAL_VECTOR
        )
    ):
        q_g_ace, w_g_ref = evaluate_goal(
            goal_idx,
            adcs_sm_runtime.goal_kinds,
            adcs_sm_runtime.goal_params,
            _pointing_state(onboard, estimator_kind, q, adcs_sm_runtime, goal_idx),
            cur_jd,
            runtime,
        )
        if obc_runtime.has_ace_cond and attitude_valid and not np.isnan(q_g_ace[0]):
            cq = q
            dot_q = abs(
                cq[0] * q_g_ace[0] + cq[1] * q_g_ace[1] + cq[2] * q_g_ace[2] + cq[3] * q_g_ace[3]
            )
            dot_q = min(dot_q, 1.0)
            ace_rad = 2.0 * math.acos(dot_q)
        has_goal_rate = obc_runtime.has_rate_err_cond and np.all(np.isfinite(w_g_ref))
        if has_goal_rate and rate_valid:
            dw0 = rate[0] - w_g_ref[0]
            dw1 = rate[1] - w_g_ref[1]
            dw2 = rate[2] - w_g_ref[2]
            rate_err = _rate_norm(dw0, dw1, dw2)
    cov_trace = np.trace(estimate_p) if estimator_kind else np.nan
    in_eclipse = False
    sun_x = np.nan
    sun_y = np.nan
    sun_z = np.nan
    if has_orbit and (obc_runtime.has_eclipse_cond or obc_runtime.has_sun_cond):
        sun_pos = 1000.0 * _obc_sun_position_km(
            cur_jd,
            runtime.ephemeris_segments,
            runtime.ephemeris_times,
            runtime.ephemeris_data,
        )
        sun_x = sun_pos[0]
        sun_y = sun_pos[1]
        sun_z = sun_pos[2]
        if obc_runtime.has_eclipse_cond:
            _, in_u, in_p = eclipse_state(
                onboard[layout.POSITION], sun_pos, runtime.radius, SUN_RADIUS_M
            )
            in_eclipse = in_u or in_p
    if not est_valid:
        cov_trace = np.nan
    # A determination reads its gyro directly. No startup exemption for a
    # missing estimator, navigation solution, goal or uninstalled device.
    gyro = before_sampling and determination and has_gyro and not rate_valid
    wheels = before_sampling and orbit is not None and orbit.wheels.speed.size > 0
    return (
        ace_rad,
        cov_trace,
        in_eclipse,
        rate_err,
        sun_x,
        sun_y,
        sun_z,
        bool(est_valid),
        body_rate,
        onboard,
        PendingReadings(wheels, gyro, gyro and bool(has_goal_rate)),
    )


@register_jitable
def initial_obc_inputs(
    obc_runtime: OBCRuntime,
    adcs_sm_runtime: ADCSSMRuntime,
    adcs_work: np.ndarray,
    cmd_mode: int,
    cmd_goal: int,
    y: np.ndarray,
    initial_jd: float,
    runtime: RuntimeParameters,
    est_rt: EstimatorRuntime,
    est_inherit: int,
    sensor_config: SensorConfig,
    orbit_rt: OrbitRuntime | None = None,
):
    """Preview the goal and estimator together before the first OBC decision.

    The initial OBC binding and any ADCS timeline commands due at zero select
    the prior. Preview on a copy so the actual OBC transition can still change
    the mode before the first sample. Never hand off the preview's prior.
    """
    mode, goal = step_adcs_sm(0.0, adcs_sm_runtime, adcs_work.copy(), cmd_mode, cmd_goal)
    idx = adcs_sm_runtime.mode_default_estimator[mode] if adcs_sm_runtime.enabled else est_inherit
    n = est_rt.p_dims[idx]
    return compute_obc_cond_inputs(
        obc_runtime,
        adcs_sm_runtime,
        goal,
        y,
        initial_jd,
        runtime,
        est_rt.kinds[idx],
        est_rt.quaternions[idx],
        est_rt.rates[idx],
        est_rt.covariances[idx, : n * n].reshape((n, n)),
        orbit=orbit_rt,
        before_sampling=True,
        has_gyro=bool(np.any(sensor_config.code == SENSOR_GYROSCOPE)),
    )


@njit(cache=True, nogil=True)
def discard_fault_timeline(
    now: float,
    obc: OBCRuntime,
    obc_work: np.ndarray,
    adcs: ADCSSMRuntime,
    adcs_work: np.ndarray,
    was_latched: bool,
) -> None:
    """Consume through the releasing OBC poll, even between slower ADCS ticks."""
    if obc.inhibit_adcs_timeline and (was_latched or obc_work[3] != 0.0):
        while time_reached(now, float(adcs.tl_times[int(adcs_work[2])])):
            adcs_work[2] += 1


def init_control_loop_state(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    runtime: RuntimeParameters,
    sensor_config: SensorConfig,
    ctrl_rt: ControllerRuntime,
    adcs_sm_runtime: ADCSSMRuntime,
    obc_runtime: OBCRuntime,
    obc_every: int,
    adcs_sm_every: int,
    rw_enabled: np.ndarray,
    mtq_enabled: np.ndarray,
    base_wheel_max: np.ndarray,
    base_mtq_max: np.ndarray,
    est_rt: EstimatorRuntime,
    est_inherit: int,
    orbit_rt: OrbitRuntime | None = None,
):
    """Initialize OBC, ADCS SM, and controller work arrays and apply t=0 masks.

    The t=0 order is the one every tick uses: the OBC steps first (its
    initial-state masks, then the masks of a state or telecommand entered at
    t=0), then the ADCS state machine takes the OBC's command and applies its
    mode masks. The t=0 sensor sample and controller call come after this.
    """
    obc_work = init_obc_work(obc_runtime)
    adcs_work = init_adcs_work(adcs_sm_runtime)
    ctrl_work = init_controller_work(ctrl_rt)
    active_obc_mode = int(obc_work[0]) if obc_every > 0 else -1
    active_adcs_mode = int(adcs_work[0]) if adcs_sm_every > 0 else -1
    active_adcs_goal = int(adcs_work[1]) if adcs_sm_every > 0 else 0
    pending_cmd_mode = -1
    pending_cmd_goal = -1
    if obc_every > 0:
        init_obc_state = int(obc_work[0])
        pending_cmd_mode = int(obc_runtime.state_adcs_mode[init_obc_state])
        pending_cmd_goal = int(obc_runtime.state_adcs_goal[init_obc_state])
        apply_hw_mask(obc_runtime.state_sensor_mask[init_obc_state], sensor_config[8])
        apply_hw_mask(obc_runtime.state_rw_mask[init_obc_state], rw_enabled)
        apply_hw_mask(obc_runtime.state_mtq_mask[init_obc_state], mtq_enabled)
        apply_hw_mask(obc_runtime.state_thruster_mask[init_obc_state], runtime.thruster_enabled)
        (
            init_ace,
            init_cov,
            init_ecl,
            init_rerr,
            init_sx,
            init_sy,
            init_sz,
            init_ev,
            init_speed,
            init_onboard,
            pending,
        ) = initial_obc_inputs(
            obc_runtime,
            adcs_sm_runtime,
            adcs_work,
            pending_cmd_mode,
            pending_cmd_goal,
            y,
            initial_jd,
            runtime,
            est_rt,
            est_inherit,
            sensor_config,
            orbit_rt,
        )
        active_obc_mode, cmd_m_0, cmd_g_0, _, _ = _step_obc_core(
            y,
            0.0,
            initial_jd,
            dt * obc_every,
            obc_runtime,
            obc_work,
            init_ace,
            init_cov,
            init_ecl,
            init_rerr,
            init_sx,
            init_sy,
            init_sz,
            init_ev,
            init_speed,
            init_onboard,
            pending,
            (sensor_config[8], rw_enabled, mtq_enabled, runtime.thruster_enabled),
        )
        check_obc_inputs(obc_runtime, obc_work, init_obc_state, 0.0, orbit_rt)
        pending_cmd_mode, pending_cmd_goal = _merge_adcs_command(
            pending_cmd_mode, pending_cmd_goal, cmd_m_0, cmd_g_0
        )
    if adcs_sm_every > 0:
        discard_fault_timeline(0.0, obc_runtime, obc_work, adcs_sm_runtime, adcs_work, False)
        active_adcs_mode, active_adcs_goal = step_adcs_sm(
            0.0, adcs_sm_runtime, adcs_work, pending_cmd_mode, pending_cmd_goal
        )
        pending_cmd_mode = -1
        pending_cmd_goal = -1
        apply_hw_mask(adcs_sm_runtime.mode_sensor_mask[active_adcs_mode], sensor_config[8])
        apply_hw_mask(adcs_sm_runtime.mode_rw_mask[active_adcs_mode], rw_enabled)
        apply_hw_mask(adcs_sm_runtime.mode_mtq_mask[active_adcs_mode], mtq_enabled)
        apply_hw_mask(
            adcs_sm_runtime.mode_thruster_mask[active_adcs_mode], runtime.thruster_enabled
        )
    sync_actuator_enable(
        rw_enabled,
        mtq_enabled,
        base_wheel_max,
        base_mtq_max,
        ctrl_rt,
        runtime.requested_wheel,
        runtime.requested_dipole,
    )
    apply_plant_limits(runtime)
    return (
        obc_work,
        adcs_work,
        ctrl_work,
        active_obc_mode,
        active_adcs_mode,
        active_adcs_goal,
        pending_cmd_mode,
        pending_cmd_goal,
    )


@njit(cache=True, nogil=True)
def step_obc_and_sm(
    y: np.ndarray,
    elapsed_s: float,
    cur_jd: float,
    dt_obc: float,
    on_obc: bool,
    on_adcs_sm: bool,
    runtime: RuntimeParameters,
    sensor_config: SensorConfig,
    adcs_sm_runtime: ADCSSMRuntime,
    obc_runtime: OBCRuntime,
    obc_work: np.ndarray,
    adcs_work: np.ndarray,
    estimator_kind: int,
    estimate_q: np.ndarray,
    estimate_w: np.ndarray,
    active_obc_mode: int,
    active_adcs_mode: int,
    active_adcs_goal: int,
    pending_cmd_mode: int,
    pending_cmd_goal: int,
    rw_enabled: np.ndarray,
    mtq_enabled: np.ndarray,
    base_wheel_max: np.ndarray,
    base_mtq_max: np.ndarray,
    ctrl_rt: ControllerRuntime,
    thruster_changes: np.ndarray,
    cov_trace: float = -1.0,
    est_work: np.ndarray | None = None,
    orbit_rt: OrbitRuntime | None = None,
):
    """Step the OBC clock, the ADCS state machine, and the hardware masks.

    Runs before the tick's sensor sample and estimator update, so the OBC
    condition inputs see the pre-update estimator state, and the mode decided
    here drives the estimator switch, the sensor masks, and the controller
    that follow. Returns the updated mode/goal bookkeeping.
    """
    if cov_trace < 0.0:
        cov_trace = np.nan
    old_thrusters = snapshot_thrusters(thruster_changes, runtime)
    hw_dirty = False
    was_latched = obc_work[3] != 0.0
    if on_obc:
        (
            ace_rad,
            _cov_ignored,
            in_eclipse,
            rate_err,
            sun_x,
            sun_y,
            sun_z,
            est_valid,
            body_rate,
            onboard,
            pending,
        ) = compute_obc_cond_inputs(
            obc_runtime,
            adcs_sm_runtime,
            active_adcs_goal,
            y,
            cur_jd,
            runtime,
            estimator_kind,
            estimate_q,
            estimate_w,
            np.empty((0, 0)),
            est_work is not None and est_work[UNAVAILABLE] != 0.0,
            est_work is not None and est_work[FAULT_AGE] > 0,
            est_work is not None and est_work[GYRO_VALID] != 0,
            orbit_rt,
        )
        if est_work is not None:
            obc_work[ESTIMATOR_FAILED_SLOT] = 1.0 if est_work[FAULT_AGE] > 0 else 0.0
            if est_work[UNAVAILABLE]:
                cov_trace = np.nan
        previous_obc_mode = active_obc_mode
        active_obc_mode, cmd_m, cmd_g, entered_s, _ = _step_obc_core(
            y,
            elapsed_s,
            cur_jd,
            dt_obc,
            obc_runtime,
            obc_work,
            ace_rad,
            cov_trace,
            in_eclipse,
            rate_err,
            sun_x,
            sun_y,
            sun_z,
            est_valid,
            body_rate,
            onboard,
            pending,
            (sensor_config[8], rw_enabled, mtq_enabled, runtime.thruster_enabled),
        )
        check_obc_inputs(obc_runtime, obc_work, previous_obc_mode, elapsed_s, orbit_rt)
        hw_dirty = entered_s >= 0
        pending_cmd_mode, pending_cmd_goal = _merge_adcs_command(
            pending_cmd_mode, pending_cmd_goal, cmd_m, cmd_g
        )

    discard_fault_timeline(
        elapsed_s, obc_runtime, obc_work, adcs_sm_runtime, adcs_work, was_latched
    )
    if on_adcs_sm:
        prev_am = active_adcs_mode
        active_adcs_mode, active_adcs_goal = step_adcs_sm(
            elapsed_s, adcs_sm_runtime, adcs_work, pending_cmd_mode, pending_cmd_goal
        )
        pending_cmd_mode = -1
        pending_cmd_goal = -1
        if active_adcs_mode != prev_am:
            apply_hw_mask(adcs_sm_runtime.mode_sensor_mask[active_adcs_mode], sensor_config[8])
            apply_hw_mask(adcs_sm_runtime.mode_rw_mask[active_adcs_mode], rw_enabled)
            apply_hw_mask(adcs_sm_runtime.mode_mtq_mask[active_adcs_mode], mtq_enabled)
            apply_hw_mask(
                adcs_sm_runtime.mode_thruster_mask[active_adcs_mode], runtime.thruster_enabled
            )
            hw_dirty = True

    if hw_dirty:
        navigation = None
        if orbit_rt is not None and orbit_rt.use_estimated:
            if orbit_rt.status[0]:
                navigation = orbit_rt.x
            elif orbit_rt.sources.selected:
                navigation = np.full(6, np.nan)
        measured = orbit_rt.wheels.speed if orbit_rt is not None else None
        end_actuator_interval(
            thruster_changes,
            old_thrusters,
            rw_enabled,
            mtq_enabled,
            elapsed_s,
            y,
            runtime,
            navigation,
            measured,
        )
        sync_actuator_enable(
            rw_enabled,
            mtq_enabled,
            base_wheel_max,
            base_mtq_max,
            ctrl_rt,
            runtime.requested_wheel,
            runtime.requested_dipole,
        )
        apply_plant_limits(runtime)

    return (
        active_obc_mode,
        active_adcs_mode,
        active_adcs_goal,
        pending_cmd_mode,
        pending_cmd_goal,
    )


@njit(cache=True, nogil=True, inline="always")
def apply_plant_limits(runtime: RuntimeParameters) -> None:
    """Limit the held physical inputs without changing the flight software's requests."""
    if runtime.limit_commands:
        applied_wheel = runtime.wheel_commands
        applied_dipole = runtime.dipole_commands
        for i in range(applied_wheel.size):
            limit = runtime.wheel_max_torque[i]
            applied_wheel[i] = min(max(runtime.requested_wheel[i], -limit), limit)
        for i in range(applied_dipole.size):
            limit = runtime.mtq_max_dipole[i]
            applied_dipole[i] = min(max(runtime.requested_dipole[i], -limit), limit)


@njit(cache=True, nogil=True)
def controller_goal(
    kind: int,
    goal: int,
    machine: ADCSSMRuntime,
    state: np.ndarray,
    epoch_jd: float,
    runtime: object,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], int]:
    """Evaluate the active goal on every control tick, independent of recording."""
    if (
        kind == CTRL_MAGSPIN
        and 0 <= goal < machine.goal_kinds.size
        and machine.goal_kinds[goal] == GOAL_QUATERNION
    ):
        raise ValueError(
            "MagSpin is a vector-pointing controller and cannot be used with QuaternionGoal"
        )
    q_goal, w_goal = evaluate_goal(
        goal, machine.goal_kinds, machine.goal_params, state, epoch_jd, runtime
    )
    axis = (0.0, 0.0, 1.0)
    roll = -1
    if kind == CTRL_MAGSPIN or kind == CTRL_CUSTOM:
        axis = goal_pointing_axis(goal, machine.goal_params)
    if kind == CTRL_CUSTOM:
        roll = pointing_roll(goal, machine.goal_kinds, machine.goal_params)
    return q_goal, w_goal, axis, roll


@njit(cache=True, nogil=True)
def step_ctrl(
    y: np.ndarray,
    elapsed_s: float,
    cur_jd: float,
    dt_ctrl: float,
    on_ctrl: bool,
    runtime: RuntimeParameters,
    sensor_config: SensorConfig,
    reading_row: np.ndarray,
    estimator_kind: int,
    estimate_q: np.ndarray,
    estimate_w: np.ndarray,
    ctrl_rt: ControllerRuntime,
    adcs_sm_runtime: ADCSSMRuntime,
    ctrl_work: np.ndarray,
    default_ctrl_idx: int,
    prev_ctrl_idx: int,
    active_adcs_mode: int,
    active_adcs_goal: int,
    last_ff_torque: np.ndarray,
    last_ff_q: np.ndarray,
    last_ff_w: np.ndarray,
    last_ref_torque: np.ndarray,
    goal_y: np.ndarray | None = None,
    orbit_missing: bool = False,
    orbit_rt: OrbitRuntime | None = None,
    est_work: np.ndarray | None = None,
    loaded_kind: int = 0,
):
    """Step the controller with the post-update estimate and the current mode.

    Runs after the tick's sensor sample and estimator update. Returns the
    (possibly reset) controller work index and the feedforward/reference
    outputs to remember for the next tick.

    ``goal_y`` is the state the controller's goal is evaluated on. It differs
    from ``y`` only in ``[7:13]`` when an orbit estimate replaces the true
    orbit; ``None`` means ``y``.
    """
    if on_ctrl and ctrl_rt.enabled:
        ctrl_idx = (
            adcs_sm_runtime.mode_default_controller[active_adcs_mode]
            if adcs_sm_runtime.enabled
            else default_ctrl_idx
        )
        changed = ctrl_idx != prev_ctrl_idx
        if changed:
            ctrl_work[:] = 0.0
            prev_ctrl_idx = ctrl_idx
        law = ctrl_rt.kinds[ctrl_idx]
        independent = law in (CTRL_NONE, CTRL_BDOT, CTRL_BCROSS)
        selected = orbit_rt is not None and orbit_rt.sources.selected
        target = adcs_sm_runtime.goal_kinds[active_adcs_goal] if active_adcs_goal > 0 else GOAL_NONE
        ctrl_q = estimate_q if estimator_kind else y[layout.QUATERNION]
        ctrl_w = estimate_w if estimator_kind else y[layout.RATES]
        wheel_momentum = y[layout.WHEEL_MOMENTUM]
        inhibit = estimator_kind < 0
        uses_estimate = True
        if orbit_rt is not None and selected and not independent:
            options = orbit_rt.sources
            if orbit_rt.wheels.speed.size:
                wheel_momentum = orbit_rt.wheels.momentum
            uses_wheels = law in (CTRL_ATTITUDE, CTRL_CUSTOM) or (
                law in (CTRL_LOVERA, CTRL_WISNIEWSKI, CTRL_WISNIEWSKI_PD)
                and ctrl_rt.params[ctrl_idx, 1] != 0.0
            )
            needs_attitude = target not in (GOAL_NONE, GOAL_ANGULAR_RATE) or law == CTRL_CUSTOM
            if options.ideal_attitude:
                ctrl_q = y[layout.QUATERNION]
            elif estimator_kind <= 0 and not needs_attitude:
                ctrl_q = np.array([1.0, 0.0, 0.0, 0.0])
            if options.ideal_rate:
                ctrl_w = y[layout.RATES]
            rate_valid = estimator_kind > 0
            if loaded_kind in (EST_QUEST, EST_TRIAD, EST_REQUEST):
                rate_valid = est_work is not None and est_work[GYRO_VALID] != 0
            missing = ""
            if needs_attitude and not options.ideal_attitude and estimator_kind <= 0:
                missing = "attitude"
            elif not options.ideal_rate and not rate_valid:
                missing = "angular_rate"
            elif orbit_missing and _orbital_goal(target):
                missing = "orbit"
            elif uses_wheels and not np.all(np.isfinite(wheel_momentum)):
                missing = "wheel_momentum"
            # A lost determination affects only feedback that uses it. A
            # terminal numerical failure keeps its own latched recovery policy.
            uses_estimate = not options.ideal_rate or (
                needs_attitude and not options.ideal_attitude
            )
            if (
                est_work is None
                or not est_work[FAULT_AGE]
                or (not uses_estimate and not est_work[TERMINAL])
            ):
                inhibit = len(missing) > 0
                if inhibit and options.strict:
                    raise ValueError(
                        "Controller needs " + missing + ". satellite, ADCS mode, t=",
                        options.member,
                        active_adcs_mode,
                        elapsed_s,
                    )
        if inhibit and not independent:
            # Keep applying plant limits and masks during a bounded hold.
            if (
                changed
                or estimator_kind != HOLD_COMMAND
                or (
                    selected
                    and not uses_estimate
                    and est_work is not None
                    and not est_work[TERMINAL]
                )
            ):
                runtime.requested_wheel[:] = 0.0
                runtime.requested_dipole[:] = 0.0
            apply_plant_limits(runtime)
            return (
                prev_ctrl_idx,
                np.full(3, np.nan),
                np.full(4, np.nan),
                np.full(3, np.nan),
                np.full(3, np.nan),
            )
        # Check the active goal only after the receiver update. Passive
        # modes and controllers driven solely by sensors need no orbit.
        if (
            orbit_missing
            and not selected
            and not independent
            and active_adcs_goal > 0
            and _orbital_goal(target)
        ):
            raise ValueError(
                "Controller goal requires an orbit estimate before the first GNSS fix. "
                "Enable GNSS or supply an OrbitEKF prior. ADCS mode and time (s)",
                active_adcs_mode,
                elapsed_s,
            )
        reference = _pointing_state(
            y if goal_y is None else goal_y,
            1 if selected else estimator_kind,
            ctrl_q,
            adcs_sm_runtime,
            active_adcs_goal,
        )
        q_g, w_g, goal_axis, roll = controller_goal(
            law,
            0 if selected and independent else active_adcs_goal,
            adcs_sm_runtime,
            reference,
            cur_jd,
            runtime,
        )
        output = step_controller(
            ctrl_idx,
            dt_ctrl,
            ctrl_q,
            ctrl_w,
            q_g,
            w_g,
            wheel_momentum,
            reading_row,
            sensor_config,
            ctrl_rt,
            ctrl_work,
            runtime.requested_wheel,
            runtime.requested_dipole,
            elapsed_s,
            goal_axis,
            roll,
        )
        last_ff_torque = output.feedforward_torque
        last_ff_q = output.feedforward_attitude
        last_ff_w = output.feedforward_rate
        last_ref_torque = output.reference_torque
        apply_plant_limits(runtime)
    return (
        prev_ctrl_idx,
        last_ff_torque,
        last_ff_q,
        last_ff_w,
        last_ref_torque,
    )


@register_jitable
def allocate_control_logs(
    rows: int, wheel_count: int, dipole_count: int, has_sm: bool, ctrl_log_flags: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mode trace and the requested control logs, ``rows`` long (empty when off)."""
    sm_trace = (
        np.full((rows, 4), -1, dtype=np.int64) if has_sm else np.empty((0, 4), dtype=np.int64)
    )
    ctrl_log = (
        np.full((rows, 20), np.nan, dtype=np.float64)
        if (ctrl_log_flags & ctrl.FIXED)
        else np.empty((0, 20), dtype=np.float64)
    )
    cmd_wheel_log = (
        np.full((rows, wheel_count), np.nan, dtype=np.float64)
        if (ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE)
        else np.empty((0, 0), dtype=np.float64)
    )
    cmd_dipole_log = (
        np.full((rows, dipole_count), np.nan, dtype=np.float64)
        if (ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE)
        else np.empty((0, 0), dtype=np.float64)
    )
    return sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log


@njit(cache=True, nogil=True)
def record_control_row(
    rec_idx: int,
    y: np.ndarray,
    cur_jd: float,
    runtime: RuntimeParameters,
    adcs_sm_runtime: ADCSSMRuntime,
    obc_every: int,
    adcs_sm_every: int,
    active_obc_mode: int,
    active_adcs_mode: int,
    active_adcs_goal: int,
    ctrl_log_flags: int,
    sm_trace: np.ndarray,
    ctrl_log: np.ndarray,
    cmd_wheel_log: np.ndarray,
    cmd_dipole_log: np.ndarray,
    last_ff_torque: np.ndarray,
    last_ff_q: np.ndarray,
    last_ff_w: np.ndarray,
    last_ref_torque: np.ndarray,
) -> None:
    """Record state-machine trace and controller logs for one output row."""
    if obc_every > 0:
        sm_trace[rec_idx, 0] = active_obc_mode
    if adcs_sm_every > 0:
        sm_trace[rec_idx, 1] = active_adcs_mode
        sm_trace[rec_idx, 2] = active_adcs_goal
    if obc_every > 0 or adcs_sm_every > 0:
        sm_trace[rec_idx, 3] = enabled_bitmask(runtime.thruster_enabled)
    if ctrl_log_flags:
        if ctrl_log_flags & ctrl.GOAL:
            gq, gw = evaluate_goal(
                active_adcs_goal,
                adcs_sm_runtime.goal_kinds,
                adcs_sm_runtime.goal_params,
                y,
                cur_jd,
                runtime,
            )
            ctrl_log[rec_idx, 0:4] = gq
            ctrl_log[rec_idx, 4:7] = gw
        if ctrl_log_flags & ctrl.FEEDFORWARD_TORQUE:
            ctrl_log[rec_idx, 7:10] = last_ff_torque
        if ctrl_log_flags & ctrl.FEEDFORWARD_ATTITUDE:
            ctrl_log[rec_idx, 10:14] = last_ff_q
        if ctrl_log_flags & ctrl.FEEDFORWARD_RATE:
            ctrl_log[rec_idx, 14:17] = last_ff_w
        if ctrl_log_flags & ctrl.REFERENCE_TORQUE:
            ctrl_log[rec_idx, 17:20] = last_ref_torque
        if (ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE) and runtime.requested_wheel.size > 0:
            cmd_wheel_log[rec_idx, :] = runtime.requested_wheel
        if (ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE) and runtime.requested_dipole.size > 0:
            cmd_dipole_log[rec_idx, :] = runtime.requested_dipole


# ---------------------------------------------------------------------------
# Python dispatchers for control loop (compile only active subsystems/laws)
# ---------------------------------------------------------------------------


def step_obc_and_sm_py(
    y: np.ndarray,
    elapsed_s: float,
    cur_jd: float,
    dt_obc: float,
    on_obc: bool,
    on_adcs_sm: bool,
    runtime: RuntimeParameters,
    sensor_config: SensorConfig,
    adcs_sm_runtime: ADCSSMRuntime,
    obc_runtime: OBCRuntime,
    obc_work: np.ndarray,
    adcs_work: np.ndarray,
    estimator_kind: int,
    estimate_q: np.ndarray,
    estimate_w: np.ndarray,
    active_obc_mode: int,
    active_adcs_mode: int,
    active_adcs_goal: int,
    pending_cmd_mode: int,
    pending_cmd_goal: int,
    rw_enabled: np.ndarray,
    mtq_enabled: np.ndarray,
    base_wheel_max: np.ndarray,
    base_mtq_max: np.ndarray,
    ctrl_rt: ControllerRuntime,
    thruster_changes: np.ndarray,
    cov_trace: float = -1.0,
    est_work: np.ndarray | None = None,
    orbit_rt: OrbitRuntime | None = None,
):
    """Python counterpart of ``step_obc_and_sm`` compiling only active SMs."""
    if cov_trace < 0.0:
        cov_trace = np.nan
    old_thrusters = snapshot_thrusters(thruster_changes, runtime)
    hw_dirty = False
    was_latched = obc_work[3] != 0.0
    if on_obc:
        (
            ace_rad,
            _cov_ignored,
            in_eclipse,
            rate_err,
            sun_x,
            sun_y,
            sun_z,
            est_valid,
            body_rate,
            onboard,
            pending,
        ) = compute_obc_cond_inputs(
            obc_runtime,
            adcs_sm_runtime,
            active_adcs_goal,
            y,
            cur_jd,
            runtime,
            estimator_kind,
            estimate_q,
            estimate_w,
            np.empty((0, 0)),
            bool(est_work is not None and est_work[UNAVAILABLE] != 0.0),
            bool(est_work is not None and est_work[FAULT_AGE] > 0),
            bool(est_work is not None and est_work[GYRO_VALID] != 0),
            orbit_rt,
        )
        if est_work is not None:
            obc_work[ESTIMATOR_FAILED_SLOT] = 1.0 if est_work[FAULT_AGE] > 0 else 0.0
            if est_work[UNAVAILABLE]:
                cov_trace = np.nan
        previous_obc_mode = active_obc_mode
        active_obc_mode, cmd_m, cmd_g, entered_s, _ = _step_obc_core(
            y,
            elapsed_s,
            cur_jd,
            dt_obc,
            obc_runtime,
            obc_work,
            ace_rad,
            cov_trace,
            in_eclipse,
            rate_err,
            sun_x,
            sun_y,
            sun_z,
            est_valid,
            body_rate,
            onboard,
            pending,
            (sensor_config[8], rw_enabled, mtq_enabled, runtime.thruster_enabled),
        )
        check_obc_inputs(obc_runtime, obc_work, previous_obc_mode, elapsed_s, orbit_rt)
        hw_dirty = entered_s >= 0
        pending_cmd_mode, pending_cmd_goal = _merge_adcs_command(
            pending_cmd_mode, pending_cmd_goal, cmd_m, cmd_g
        )

    if on_obc or on_adcs_sm or was_latched:
        discard_fault_timeline(
            elapsed_s, obc_runtime, obc_work, adcs_sm_runtime, adcs_work, was_latched
        )
    if on_adcs_sm:
        prev_am = active_adcs_mode
        active_adcs_mode, active_adcs_goal = step_adcs_sm(
            elapsed_s, adcs_sm_runtime, adcs_work, pending_cmd_mode, pending_cmd_goal
        )
        pending_cmd_mode = -1
        pending_cmd_goal = -1
        if active_adcs_mode != prev_am:
            apply_hw_mask(adcs_sm_runtime.mode_sensor_mask[active_adcs_mode], sensor_config[8])
            apply_hw_mask(adcs_sm_runtime.mode_rw_mask[active_adcs_mode], rw_enabled)
            apply_hw_mask(adcs_sm_runtime.mode_mtq_mask[active_adcs_mode], mtq_enabled)
            apply_hw_mask(
                adcs_sm_runtime.mode_thruster_mask[active_adcs_mode], runtime.thruster_enabled
            )
            hw_dirty = True

    if hw_dirty:
        navigation = None
        if orbit_rt is not None and orbit_rt.use_estimated:
            if orbit_rt.status[0]:
                navigation = orbit_rt.x
            elif orbit_rt.sources.selected:
                navigation = np.full(6, np.nan)
        measured = orbit_rt.wheels.speed if orbit_rt is not None else None
        end_actuator_interval(
            thruster_changes,
            old_thrusters,
            rw_enabled,
            mtq_enabled,
            elapsed_s,
            y,
            runtime,
            navigation,
            measured,
        )
        sync_actuator_enable(
            rw_enabled,
            mtq_enabled,
            base_wheel_max,
            base_mtq_max,
            ctrl_rt,
            runtime.requested_wheel,
            runtime.requested_dipole,
        )
        apply_plant_limits(runtime)

    return (
        int(active_obc_mode),
        int(active_adcs_mode),
        int(active_adcs_goal),
        int(pending_cmd_mode),
        int(pending_cmd_goal),
    )


def step_ctrl_py(
    y: np.ndarray,
    elapsed_s: float,
    cur_jd: float,
    dt_ctrl: float,
    on_ctrl: bool,
    runtime: RuntimeParameters,
    sensor_config: SensorConfig,
    reading_row: np.ndarray,
    estimator_kind: int,
    estimate_q: np.ndarray,
    estimate_w: np.ndarray,
    ctrl_rt: ControllerRuntime,
    adcs_sm_runtime: ADCSSMRuntime,
    ctrl_work: np.ndarray,
    default_ctrl_idx: int,
    prev_ctrl_idx: int,
    active_adcs_mode: int,
    active_adcs_goal: int,
    last_ff_torque: np.ndarray,
    last_ff_q: np.ndarray,
    last_ff_w: np.ndarray,
    last_ref_torque: np.ndarray,
    goal_y: np.ndarray | None = None,
    orbit_missing: bool = False,
    orbit_rt: OrbitRuntime | None = None,
    est_work: np.ndarray | None = None,
    loaded_kind: int = 0,
):
    """Python counterpart of ``step_ctrl`` compiling only the active controller."""
    if on_ctrl and ctrl_rt.enabled:
        ctrl_idx = (
            int(adcs_sm_runtime.mode_default_controller[active_adcs_mode])
            if adcs_sm_runtime.enabled
            else int(default_ctrl_idx)
        )
        changed = ctrl_idx != prev_ctrl_idx
        if changed:
            ctrl_work[:] = 0.0
            prev_ctrl_idx = ctrl_idx
        law = int(ctrl_rt.kinds[ctrl_idx])
        independent = law in (CTRL_NONE, CTRL_BDOT, CTRL_BCROSS)
        selected = orbit_rt is not None and orbit_rt.sources.selected
        target = (
            int(adcs_sm_runtime.goal_kinds[active_adcs_goal]) if active_adcs_goal > 0 else GOAL_NONE
        )
        ctrl_q = estimate_q if estimator_kind else y[layout.QUATERNION]
        ctrl_w = estimate_w if estimator_kind else y[layout.RATES]
        wheel_momentum = y[layout.WHEEL_MOMENTUM]
        inhibit = estimator_kind < 0
        uses_estimate = True
        if orbit_rt is not None and selected and not independent:
            options = orbit_rt.sources
            if orbit_rt.wheels.speed.size:
                wheel_momentum = orbit_rt.wheels.momentum
            uses_wheels = law in (CTRL_ATTITUDE, CTRL_CUSTOM) or (
                law in (CTRL_LOVERA, CTRL_WISNIEWSKI, CTRL_WISNIEWSKI_PD)
                and ctrl_rt.params[ctrl_idx, 1] != 0.0
            )
            needs_attitude = target not in (GOAL_NONE, GOAL_ANGULAR_RATE) or law == CTRL_CUSTOM
            if options.ideal_attitude:
                ctrl_q = y[layout.QUATERNION]
            elif estimator_kind <= 0 and not needs_attitude:
                ctrl_q = np.array([1.0, 0.0, 0.0, 0.0])
            if options.ideal_rate:
                ctrl_w = y[layout.RATES]
            rate_valid = estimator_kind > 0
            if loaded_kind in (EST_QUEST, EST_TRIAD, EST_REQUEST):
                rate_valid = est_work is not None and est_work[GYRO_VALID] != 0
            missing = ""
            if needs_attitude and not options.ideal_attitude and estimator_kind <= 0:
                missing = "attitude"
            elif not options.ideal_rate and not rate_valid:
                missing = "angular_rate"
            elif orbit_missing and target not in (
                GOAL_NONE,
                GOAL_QUATERNION,
                GOAL_ANGULAR_RATE,
                GOAL_VECTOR,
                GOAL_TWO_VECTOR,
            ):
                missing = "orbit"
            elif uses_wheels and not np.all(np.isfinite(wheel_momentum)):
                missing = "wheel_momentum"
            uses_estimate = not options.ideal_rate or (
                needs_attitude and not options.ideal_attitude
            )
            if (
                est_work is None
                or not est_work[FAULT_AGE]
                or (not uses_estimate and not est_work[TERMINAL])
            ):
                inhibit = len(missing) > 0
                if inhibit and options.strict:
                    raise ValueError(
                        "Controller needs " + missing + ". satellite, ADCS mode, t=",
                        options.member,
                        active_adcs_mode,
                        elapsed_s,
                    )
        if inhibit and not independent:
            if (
                changed
                or estimator_kind != HOLD_COMMAND
                or (
                    selected
                    and not uses_estimate
                    and est_work is not None
                    and not est_work[TERMINAL]
                )
            ):
                runtime.requested_wheel[:] = 0.0
                runtime.requested_dipole[:] = 0.0
            apply_plant_limits(runtime)
            return (
                prev_ctrl_idx,
                np.full(3, np.nan),
                np.full(4, np.nan),
                np.full(3, np.nan),
                np.full(3, np.nan),
            )
        if (
            orbit_missing
            and not selected
            and not independent
            and active_adcs_goal > 0
            and target
            not in (GOAL_NONE, GOAL_QUATERNION, GOAL_ANGULAR_RATE, GOAL_VECTOR, GOAL_TWO_VECTOR)
        ):
            raise ValueError(
                "Controller goal requires an orbit estimate before the first GNSS fix. "
                "Enable GNSS or supply an OrbitEKF prior. ADCS mode and time (s)",
                active_adcs_mode,
                elapsed_s,
            )
        reference = _pointing_state(
            y if goal_y is None else goal_y,
            1 if selected else estimator_kind,
            ctrl_q,
            adcs_sm_runtime,
            active_adcs_goal,
        )
        q_g, w_g, goal_axis, roll = controller_goal(
            law,
            0 if selected and independent else active_adcs_goal,
            adcs_sm_runtime,
            reference,
            cur_jd,
            runtime,
        )
        output = step_controller_py(
            ctrl_idx,
            dt_ctrl,
            ctrl_q,
            ctrl_w,
            q_g,
            w_g,
            wheel_momentum,
            reading_row,
            sensor_config,
            ctrl_rt,
            ctrl_work,
            runtime.requested_wheel,
            runtime.requested_dipole,
            elapsed_s,
            goal_axis,
            roll,
        )
        last_ff_torque = output.feedforward_torque
        last_ff_q = output.feedforward_attitude
        last_ff_w = output.feedforward_rate
        last_ref_torque = output.reference_torque
        apply_plant_limits(runtime)
    return (
        prev_ctrl_idx,
        last_ff_torque,
        last_ff_q,
        last_ff_w,
        last_ref_torque,
    )


def record_control_row_py(
    rec_idx: int,
    y: np.ndarray,
    cur_jd: float,
    runtime: RuntimeParameters,
    adcs_sm_runtime: ADCSSMRuntime,
    obc_every: int,
    adcs_sm_every: int,
    active_obc_mode: int,
    active_adcs_mode: int,
    active_adcs_goal: int,
    ctrl_log_flags: int,
    sm_trace: np.ndarray,
    ctrl_log: np.ndarray,
    cmd_wheel_log: np.ndarray,
    cmd_dipole_log: np.ndarray,
    last_ff_torque: np.ndarray,
    last_ff_q: np.ndarray,
    last_ff_w: np.ndarray,
    last_ref_torque: np.ndarray,
) -> None:
    """Python counterpart of ``record_control_row`` skipping unused goal/log compiles."""
    if obc_every > 0:
        sm_trace[rec_idx, 0] = active_obc_mode
    if adcs_sm_every > 0:
        sm_trace[rec_idx, 1] = active_adcs_mode
        sm_trace[rec_idx, 2] = active_adcs_goal
    if obc_every > 0 or adcs_sm_every > 0:
        sm_trace[rec_idx, 3] = enabled_bitmask(runtime.thruster_enabled)
    if ctrl_log_flags:
        if ctrl_log_flags & ctrl.GOAL:
            gq, gw = evaluate_goal(
                active_adcs_goal,
                adcs_sm_runtime.goal_kinds,
                adcs_sm_runtime.goal_params,
                y,
                cur_jd,
                runtime,
            )
            ctrl_log[rec_idx, 0:4] = gq
            ctrl_log[rec_idx, 4:7] = gw
        if ctrl_log_flags & ctrl.FEEDFORWARD_TORQUE:
            ctrl_log[rec_idx, 7:10] = last_ff_torque
        if ctrl_log_flags & ctrl.FEEDFORWARD_ATTITUDE:
            ctrl_log[rec_idx, 10:14] = last_ff_q
        if ctrl_log_flags & ctrl.FEEDFORWARD_RATE:
            ctrl_log[rec_idx, 14:17] = last_ff_w
        if ctrl_log_flags & ctrl.REFERENCE_TORQUE:
            ctrl_log[rec_idx, 17:20] = last_ref_torque
        if (ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE) and runtime.requested_wheel.size > 0:
            cmd_wheel_log[rec_idx, :] = runtime.requested_wheel
        if (ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE) and runtime.requested_dipole.size > 0:
            cmd_dipole_log[rec_idx, :] = runtime.requested_dipole
