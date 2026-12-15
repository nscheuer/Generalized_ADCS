"""Shared Numba control-loop and state-machine helpers for uncoupled and coupled propagators."""

from __future__ import annotations

import math
import numpy as np
from numba import njit

from GenADCS.backends.python.environment.ephemeris import (
    BODY_SUN,
    SUN_RADIUS_M,
    eclipse_state,
    ephemeris_position,
)
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd

from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.controller import (
    CTRL_ATTITUDE,
    CTRL_CUSTOM,
    CTRL_LOVERA,
    CTRL_MAGSPIN,
    CTRL_WISNIEWSKI,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import (
    ControllerRuntime,
    ControllerTable,
    init_controller_work,
    prepare_controllers,
    step_controller,
    sync_actuator_enable,
    validate_desaturation_targets,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    build_estimator_table,
    end_thruster_interval,
    snapshot_thrusters,
    thruster_history,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    SensorConfig,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    GOAL_SUN,
    ADCSSMRuntime,
    GoalTable,
    apply_hw_mask,
    enabled_bitmask,
    evaluate_goal,
    init_adcs_work,
    prepare_adcs_sm,
    require_goal_field_model,
    step_adcs_sm,
)
from GenADCS.backends.python.hardware.OBC_subsystem.runtime import (
    OBCRuntime,
    _merge_adcs_command,
    _step_obc_core,
    init_obc_work,
    prepare_obc,
)
from GenADCS.backends.python.hardware.satellite import Satellite
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    SECONDS_PER_DAY,
)


def prepare_control_loop(
    satellite: Satellite,
    runtime,
    wheel_torque_limits: np.ndarray,
    bus_inertia: np.ndarray,
):
    """Prepare ADCS state machine, controllers, estimators, and OBC runtime.

    The last two entries are the estimator table's index of the subsystem
    estimator and the ``EstimatorTable`` itself (for the live buffers and the
    recorded layout).
    """
    goal_table = GoalTable()
    ctrl_table = ControllerTable()
    # One table row per estimator (subsystem and modes), each with its own
    # covariance size; prepare_adcs_sm looks the mode estimators up again.
    est_table, est_inherit = build_estimator_table(satellite.adcs, runtime.inertia)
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
        ctrl_table.register(satellite.adcs.controller)
        if not adcs_sm_runtime.enabled
        else 0
    )
    ctrl_rt = prepare_controllers(
        (),
        satellite.adcs.sensors,
        runtime.mtq_axes,
        runtime.mtq_max_dipole,
        ctrl_table,
        wheel_axes=runtime.wheel_axes,
        wheel_max_torque=wheel_torque_limits,
        total_inertia=runtime.inertia,
        bus_inertia=bus_inertia,
    )
    validate_desaturation_targets(ctrl_rt, runtime.wheel_max_momentum)
    obc_runtime = prepare_obc(
        satellite.obc,
        adcs_sm_runtime,
        goal_table,
        sensors=satellite.adcs.sensors,
        reaction_wheels=satellite.adcs.reaction_wheels,
        magnetorquers=satellite.adcs.magnetorquers,
        thrusters=satellite.adcs.thrusters,
    )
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
    rw_enabled = np.asarray(
        [w.enabled for w in satellite.adcs.reaction_wheels], dtype=np.bool_
    )
    mtq_enabled = np.asarray(
        [m.enabled for m in satellite.adcs.magnetorquers], dtype=np.bool_
    )
    base_wheel_max = ctrl_rt.wheel_max_torque.copy()
    base_mtq_max = ctrl_rt.mtq_max_dipole.copy()
    obc_every = (
        int(satellite.obc.N)
        if satellite.obc is not None and obc_runtime.enabled
        else 0
    )
    # An OBC binds goals even without an ADCS state machine, so the ADCS side
    # steps whenever either exists (as the split solver, C++ and Rust do).
    adcs_sm_every = (
        int(satellite.adcs.N) if (adcs_sm_runtime.enabled or obc_every > 0) else 0
    )
    models = est_table.build_models(satellite, runtime)
    changes = thruster_history(models, runtime, satellite.adcs.N, obc_every)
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
        est_table.to_runtime(models, changes),
        est_inherit,
        est_table,
        runtime,
    )


@njit(cache=True, nogil=True)
def compute_obc_cond_inputs(
    obc_runtime,
    adcs_sm_runtime,
    goal_idx: int,
    y: np.ndarray,
    cur_jd: float,
    runtime,
    estimator_kind: int,
    estimate_q: np.ndarray,
    estimate_p: np.ndarray,
):
    """Compute (ace_rad, cov_trace, in_eclipse, rate_err, sun_x, sun_y, sun_z, est_valid) for OBC."""
    ace_rad = np.nan
    rate_err = np.nan
    if (obc_runtime.has_ace_cond or obc_runtime.has_rate_err_cond) and goal_idx > 0:
        q_g_ace, w_g_ref = evaluate_goal(
            goal_idx,
            adcs_sm_runtime.goal_kinds,
            adcs_sm_runtime.goal_params,
            y,
            cur_jd,
            runtime,
        )
        if obc_runtime.has_ace_cond and not np.isnan(q_g_ace[0]):
            cq = estimate_q if estimator_kind else y[0:4]
            dot_q = abs(
                cq[0] * q_g_ace[0]
                + cq[1] * q_g_ace[1]
                + cq[2] * q_g_ace[2]
                + cq[3] * q_g_ace[3]
            )
            if dot_q > 1.0:
                dot_q = 1.0
            ace_rad = 2.0 * math.acos(dot_q)
        if obc_runtime.has_rate_err_cond and not np.isnan(w_g_ref[0]):
            dw0 = y[4] - w_g_ref[0]
            dw1 = y[5] - w_g_ref[1]
            dw2 = y[6] - w_g_ref[2]
            rate_err = math.sqrt(dw0 * dw0 + dw1 * dw1 + dw2 * dw2)
    cov_trace = np.trace(estimate_p) if estimator_kind else np.nan
    in_eclipse = False
    sun_x = np.nan
    sun_y = np.nan
    sun_z = np.nan
    if (
        (obc_runtime.has_eclipse_cond or obc_runtime.has_sun_cond)
        and runtime.ephemeris_segments.shape[0] > 0
    ):
        sun_pos = 1000.0 * ephemeris_position(
            BODY_SUN,
            utc_jd_to_tdb_jd(cur_jd),
            runtime.ephemeris_segments,
            runtime.ephemeris_times,
            runtime.ephemeris_data,
        )
        sun_x = sun_pos[0]
        sun_y = sun_pos[1]
        sun_z = sun_pos[2]
        if obc_runtime.has_eclipse_cond:
            _, in_u, in_p = eclipse_state(y[7:10], sun_pos, runtime.radius, SUN_RADIUS_M)
            in_eclipse = in_u or in_p
    est_valid = True if not estimator_kind else (not np.isnan(estimate_q[0]))
    return ace_rad, cov_trace, in_eclipse, rate_err, sun_x, sun_y, sun_z, est_valid


def init_control_loop_state(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    runtime,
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
    estimator_kind: int = 0,
    estimate_q: np.ndarray | None = None,
    estimate_p: np.ndarray | None = None,
):
    """Initialize OBC, ADCS SM, and controller work arrays and apply t=0 masks.

    The t=0 order is the one every tick uses: the OBC steps first (its
    initial-state masks, then the masks of a state or telecommand entered at
    t=0), then the ADCS state machine takes the OBC's command and applies its
    mode masks. The t=0 sensor sample and controller call come after this.
    OBC conditions see the initial estimate and the goal the ADCS tracks once
    it takes the OBC's initial command (a dry run of the ADCS state machine).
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
        init_goal = active_adcs_goal
        if adcs_sm_every > 0:
            _, init_goal = step_adcs_sm(
                0.0, adcs_sm_runtime, adcs_work.copy(), pending_cmd_mode, pending_cmd_goal
            )
        init_ace, init_cov, init_ecl, init_rerr, init_sx, init_sy, init_sz, init_ev = compute_obc_cond_inputs(
            obc_runtime,
            adcs_sm_runtime,
            init_goal,
            y,
            initial_jd,
            runtime,
            estimator_kind,
            y[0:4] if estimate_q is None else estimate_q,
            np.empty((0, 0)) if estimate_p is None else estimate_p,
        )
        active_obc_mode, cmd_m_0, cmd_g_0, entered_0, fired_tc_0 = _step_obc_core(
            y, 0.0, initial_jd, dt * obc_every, obc_runtime, obc_work,
            init_ace, init_cov, init_ecl, init_rerr, init_sx, init_sy, init_sz, init_ev,
        )
        if entered_0 >= 0:
            apply_hw_mask(obc_runtime.state_sensor_mask[entered_0], sensor_config[8])
            apply_hw_mask(obc_runtime.state_rw_mask[entered_0], rw_enabled)
            apply_hw_mask(obc_runtime.state_mtq_mask[entered_0], mtq_enabled)
            apply_hw_mask(obc_runtime.state_thruster_mask[entered_0], runtime.thruster_enabled)
        if fired_tc_0 >= 0:
            apply_hw_mask(obc_runtime.tc_trans_sensor_mask[fired_tc_0], sensor_config[8])
            apply_hw_mask(obc_runtime.tc_trans_rw_mask[fired_tc_0], rw_enabled)
            apply_hw_mask(obc_runtime.tc_trans_mtq_mask[fired_tc_0], mtq_enabled)
            apply_hw_mask(obc_runtime.tc_trans_thruster_mask[fired_tc_0], runtime.thruster_enabled)
        pending_cmd_mode, pending_cmd_goal = _merge_adcs_command(
            pending_cmd_mode, pending_cmd_goal, cmd_m_0, cmd_g_0
        )
    if adcs_sm_every > 0:
        active_adcs_mode, active_adcs_goal = step_adcs_sm(
            0.0, adcs_sm_runtime, adcs_work, pending_cmd_mode, pending_cmd_goal
        )
        pending_cmd_mode = -1
        pending_cmd_goal = -1
        apply_hw_mask(adcs_sm_runtime.mode_sensor_mask[active_adcs_mode], sensor_config[8])
        apply_hw_mask(adcs_sm_runtime.mode_rw_mask[active_adcs_mode], rw_enabled)
        apply_hw_mask(adcs_sm_runtime.mode_mtq_mask[active_adcs_mode], mtq_enabled)
        apply_hw_mask(adcs_sm_runtime.mode_thruster_mask[active_adcs_mode], runtime.thruster_enabled)
    sync_actuator_enable(
        rw_enabled,
        mtq_enabled,
        base_wheel_max,
        base_mtq_max,
        ctrl_rt,
        runtime.wheel_commands,
        runtime.dipole_commands,
    )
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
    runtime,
    sensor_config: SensorConfig,
    adcs_sm_runtime: ADCSSMRuntime,
    obc_runtime: OBCRuntime,
    obc_work: np.ndarray,
    adcs_work: np.ndarray,
    estimator_kind: int,
    estimate_q: np.ndarray,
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
):
    """Step the OBC clock, the ADCS state machine, and the hardware masks.

    Runs before the tick's sensor sample and estimator update, so the OBC
    condition inputs see the pre-update estimator state, and the mode decided
    here drives the estimator switch, the sensor masks, and the controller
    that follow. Returns the updated mode/goal bookkeeping.
    """
    if cov_trace < 0.0:
        cov_trace = np.nan
    old_torque = snapshot_thrusters(thruster_changes, runtime)
    hw_dirty = False
    if on_obc:
        ace_rad, _cov_ignored, in_eclipse, rate_err, sun_x, sun_y, sun_z, est_valid = compute_obc_cond_inputs(
            obc_runtime,
            adcs_sm_runtime,
            active_adcs_goal,
            y,
            cur_jd,
            runtime,
            estimator_kind,
            estimate_q,
            np.empty((0, 0)),
        )
        active_obc_mode, cmd_m, cmd_g, entered_s, fired_tc = _step_obc_core(
            y, elapsed_s, cur_jd, dt_obc, obc_runtime, obc_work,
            ace_rad, cov_trace, in_eclipse, rate_err, sun_x, sun_y, sun_z, est_valid,
        )
        if entered_s >= 0:
            apply_hw_mask(obc_runtime.state_sensor_mask[entered_s], sensor_config[8])
            apply_hw_mask(obc_runtime.state_rw_mask[entered_s], rw_enabled)
            apply_hw_mask(obc_runtime.state_mtq_mask[entered_s], mtq_enabled)
            apply_hw_mask(obc_runtime.state_thruster_mask[entered_s], runtime.thruster_enabled)
            hw_dirty = True
        if fired_tc >= 0:
            apply_hw_mask(obc_runtime.tc_trans_sensor_mask[fired_tc], sensor_config[8])
            apply_hw_mask(obc_runtime.tc_trans_rw_mask[fired_tc], rw_enabled)
            apply_hw_mask(obc_runtime.tc_trans_mtq_mask[fired_tc], mtq_enabled)
            apply_hw_mask(obc_runtime.tc_trans_thruster_mask[fired_tc], runtime.thruster_enabled)
            hw_dirty = True
        pending_cmd_mode, pending_cmd_goal = _merge_adcs_command(
            pending_cmd_mode, pending_cmd_goal, cmd_m, cmd_g
        )

    if on_adcs_sm:
        prev_am = active_adcs_mode
        active_adcs_mode, active_adcs_goal = step_adcs_sm(
            elapsed_s, adcs_sm_runtime, adcs_work, pending_cmd_mode, pending_cmd_goal
        )
        pending_cmd_mode = -1
        pending_cmd_goal = -1
        if active_adcs_mode != prev_am:
            apply_hw_mask(
                adcs_sm_runtime.mode_sensor_mask[active_adcs_mode], sensor_config[8]
            )
            apply_hw_mask(adcs_sm_runtime.mode_rw_mask[active_adcs_mode], rw_enabled)
            apply_hw_mask(adcs_sm_runtime.mode_mtq_mask[active_adcs_mode], mtq_enabled)
            apply_hw_mask(adcs_sm_runtime.mode_thruster_mask[active_adcs_mode], runtime.thruster_enabled)
            hw_dirty = True

    if hw_dirty:
        end_thruster_interval(thruster_changes, old_torque, elapsed_s, y, runtime)
        sync_actuator_enable(
            rw_enabled,
            mtq_enabled,
            base_wheel_max,
            base_mtq_max,
            ctrl_rt,
            runtime.wheel_commands,
            runtime.dipole_commands,
        )

    return (
        active_obc_mode,
        active_adcs_mode,
        active_adcs_goal,
        pending_cmd_mode,
        pending_cmd_goal,
    )


@njit(cache=True, nogil=True)
def step_ctrl(
    y: np.ndarray,
    elapsed_s: float,
    cur_jd: float,
    dt_ctrl: float,
    on_ctrl: bool,
    runtime,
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
    goal_y=None,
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
        if ctrl_idx != prev_ctrl_idx:
            ctrl_work[:] = 0.0
            prev_ctrl_idx = ctrl_idx
        if ctrl_rt.kinds[ctrl_idx] in (CTRL_ATTITUDE, CTRL_LOVERA, CTRL_WISNIEWSKI, CTRL_MAGSPIN, CTRL_CUSTOM):
            if (
                ctrl_rt.kinds[ctrl_idx] == CTRL_MAGSPIN
                and adcs_sm_runtime.goal_kinds[active_adcs_goal] == 9
            ):
                raise ValueError(
                    "MagSpin is a vector-pointing controller and cannot be used with QuaternionGoal"
                )
            if goal_y is None:
                q_g, w_g = evaluate_goal(
                    active_adcs_goal,
                    adcs_sm_runtime.goal_kinds,
                    adcs_sm_runtime.goal_params,
                    y,
                    cur_jd,
                    runtime,
                )
            else:
                q_g, w_g = evaluate_goal(
                    active_adcs_goal,
                    adcs_sm_runtime.goal_kinds,
                    adcs_sm_runtime.goal_params,
                    goal_y,
                    cur_jd,
                    runtime,
                )
        else:
            q_g = np.full(4, np.nan, dtype=np.float64)
            w_g = np.full(3, np.nan, dtype=np.float64)
        ctrl_q = estimate_q if estimator_kind else y[0:4]
        ctrl_w = estimate_w if estimator_kind else y[4:7]
        last_ff_torque, last_ff_q, last_ff_w, last_ref_torque = step_controller(
            ctrl_idx,
            dt_ctrl,
            ctrl_q,
            ctrl_w,
            q_g,
            w_g,
            y[13:],
            reading_row,
            sensor_config,
            ctrl_rt,
            ctrl_work,
            runtime.wheel_commands,
            runtime.dipole_commands,
            elapsed_s,
        )
    return (
        prev_ctrl_idx,
        last_ff_torque,
        last_ff_q,
        last_ff_w,
        last_ref_torque,
    )


@njit(cache=True, nogil=True)
def record_control_row(
    rec_idx: int,
    y: np.ndarray,
    cur_jd: float,
    runtime,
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
        if ctrl_log_flags & 1:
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
        if ctrl_log_flags & 2:
            ctrl_log[rec_idx, 7:10] = last_ff_torque
        if ctrl_log_flags & 4:
            ctrl_log[rec_idx, 10:14] = last_ff_q
        if ctrl_log_flags & 8:
            ctrl_log[rec_idx, 14:17] = last_ff_w
        if ctrl_log_flags & 16:
            ctrl_log[rec_idx, 17:20] = last_ref_torque
        if (ctrl_log_flags & 32) and runtime.wheel_commands.size > 0:
            cmd_wheel_log[rec_idx, :] = runtime.wheel_commands
        if (ctrl_log_flags & 64) and runtime.dipole_commands.size > 0:
            cmd_dipole_log[rec_idx, :] = runtime.dipole_commands
