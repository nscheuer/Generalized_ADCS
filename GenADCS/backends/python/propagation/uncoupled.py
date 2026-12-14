"""Numba coordinator for uncoupled Keplerian orbit and attitude propagation."""

import math

import numpy as np
from numba import njit

from GenADCS.backends.shared._sgp4_time import start_epoch
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    prepare_augmented_estimator,
    prepare_determination_weights,
    prepare_estimator,
    prepare_ukf_params,
    update_augmented_estimator,
    update_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    OrbitRuntime,
    goal_state,
    orbit_record_width,
    orbit_tick,
    prepare_orbit_runtime,
)
from GenADCS.backends.python.helpers.math.time._time_grid import split_duration
from GenADCS.backends.python.propagation.coupled_propagators.coupled_rk4_propagator import (
    _estimator_actuator_state,
    _estimator_references,
)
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
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    EXPECTED_READING_FLAG,
    SensorConfig,
    SensorErrors,
    prepare_sensor_errors,
    prepare_sensors,
    sample_sensors,
    attitude_references,
    count_missing_expected_readings,
    expected_reading_width,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    GOAL_SUN,
    ADCSSMRuntime,
    GoalTable,
    apply_hw_mask,
    evaluate_goal,
    init_adcs_work,
    prepare_adcs_sm,
    require_goal_field_model,
    step_adcs_sm,
)
from GenADCS.backends.python.hardware.OBC_subsystem.runtime import (
    OBCRuntime,
    _step_obc_core,
    init_obc_work,
    prepare_obc,
)
from ._control_loop import (
    compute_obc_cond_inputs,
    record_control_row,
    step_ctrl,
)
from GenADCS.backends.python.propagation.attitude_propagators.rk4_attitude_propagator import (
    _rk4_attitude_step_on_orbit,
)
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    SECONDS_PER_DAY,
    RuntimeParameters,
    prepare_runtime,
    project_wheel_momentum,
    refresh_body_disturbances,
    refresh_runtime_in_place,
    runtime_key,
    runtime_type_key,
)
from GenADCS.backends.python.propagation.coupled_propagators._state_layout import (
    pack_state,
)
from GenADCS.backends.python.propagation.orbital_propagators.keplerian_orbital_propagator import (
    keplerian_step,
)
from GenADCS.backends.python.propagation.orbital_propagators._sgp4_kernel import (
    EPOCH_JD,
    error_message,
    sgp4_gcrf_tsince,
)
from GenADCS.backends.python.state import State
from GenADCS.backends.python.propagation.attitude_propagators.reference_attitude_propagator import set_reference_attitude


@njit(cache=True, nogil=True)
def _init_uncoupled_step0(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    runtime: RuntimeParameters,
    sensor_every: int,
    sensor_config: SensorConfig,
    clean: np.ndarray,
    reading: np.ndarray,
    seed: int,
    estimator_kind: int,
    estimate_q: np.ndarray,
    estimate_w: np.ndarray,
    estimate_p: np.ndarray,
    acceleration_psd: np.ndarray,
    estimates: np.ndarray,
    estimator_flags: int,
    obc_every: int,
    obc_runtime: OBCRuntime,
    obc_work: np.ndarray,
    adcs_sm_every: int,
    adcs_sm_runtime: ADCSSMRuntime,
    adcs_work: np.ndarray,
    sm_trace: np.ndarray,
    ctrl_rt: ControllerRuntime,
    ctrl_work: np.ndarray,
    default_ctrl_idx: int,
    ctrl_log_flags: int,
    ctrl_log: np.ndarray,
    cmd_wheel_log: np.ndarray,
    cmd_dipole_log: np.ndarray,
    rw_enabled: np.ndarray,
    mtq_enabled: np.ndarray,
    base_wheel_max: np.ndarray,
    base_mtq_max: np.ndarray,
    sm_scalars: np.ndarray,
    last_ff_torque: np.ndarray,
    last_ff_q: np.ndarray,
    last_ff_w: np.ndarray,
    last_ref_torque: np.ndarray,
    aug_state: np.ndarray,
    aug_psd: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
    nom_inertia: np.ndarray,
    ukf_params: np.ndarray,
    weights: np.ndarray,
    sensor_errors: SensorErrors,
    orbit_rt: OrbitRuntime,
) -> None:
    """Evaluate initial step-0 state machines, hardware masks, sensors, controller, and logs."""
    active_obc_mode = int(obc_work[0])
    active_adcs_mode = int(adcs_work[0])
    active_adcs_goal = int(adcs_work[1])
    pending_cmd_mode = -1
    pending_cmd_goal = -1
    entered_obc_0 = -1
    fired_tc_0 = -1
    if obc_every > 0:
        init_state = int(obc_work[0])
        pending_cmd_mode = obc_runtime.state_adcs_mode[init_state]
        pending_cmd_goal = obc_runtime.state_adcs_goal[init_state]
        # The t=0 conditions see the goal the ADCS tracks once it takes the
        # OBC's initial command (a dry run of the ADCS state machine); the ADCS
        # itself steps after the OBC, as on every tick.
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
            estimate_q,
            estimate_p,
        )
        active_obc_mode, cm, cg, entered_obc_0, fired_tc_0 = _step_obc_core(
            y, 0.0, initial_jd, dt * obc_every, obc_runtime, obc_work,
            init_ace, init_cov, init_ecl, init_rerr, init_sx, init_sy, init_sz, init_ev,
        )
        if entered_obc_0 < 0:
            entered_obc_0 = init_state
        if cm >= 0:
            pending_cmd_mode = cm
        if cg >= 0:
            pending_cmd_goal = cg
        sm_trace[0, 0] = active_obc_mode
    if adcs_sm_every > 0:
        active_adcs_mode, active_adcs_goal = step_adcs_sm(
            0.0, adcs_sm_runtime, adcs_work, pending_cmd_mode, pending_cmd_goal
        )
        pending_cmd_mode = -1
        pending_cmd_goal = -1
        sm_trace[0, 1] = active_adcs_mode
        sm_trace[0, 2] = active_adcs_goal
        if adcs_sm_runtime.enabled:
            apply_hw_mask(adcs_sm_runtime.mode_sensor_mask[active_adcs_mode], sensor_config[8])
            apply_hw_mask(adcs_sm_runtime.mode_rw_mask[active_adcs_mode], rw_enabled)
            apply_hw_mask(adcs_sm_runtime.mode_mtq_mask[active_adcs_mode], mtq_enabled)
    if obc_every > 0:
        if entered_obc_0 >= 0:
            apply_hw_mask(obc_runtime.state_sensor_mask[entered_obc_0], sensor_config[8])
            apply_hw_mask(obc_runtime.state_rw_mask[entered_obc_0], rw_enabled)
            apply_hw_mask(obc_runtime.state_mtq_mask[entered_obc_0], mtq_enabled)
        if fired_tc_0 >= 0:
            apply_hw_mask(obc_runtime.tc_trans_sensor_mask[fired_tc_0], sensor_config[8])
            apply_hw_mask(obc_runtime.tc_trans_rw_mask[fired_tc_0], rw_enabled)
            apply_hw_mask(obc_runtime.tc_trans_mtq_mask[fired_tc_0], mtq_enabled)
    sync_actuator_enable(
        rw_enabled,
        mtq_enabled,
        base_wheel_max,
        base_mtq_max,
        ctrl_rt,
        runtime.wheel_commands,
        runtime.dipole_commands,
    )
    prev_ctrl_idx = -1
    if sensor_every:
        sample_sensors(
            y,
            initial_jd,
            runtime,
            sensor_config,
            clean[0],
            reading[0],
            seed,
            0,
            sensor_errors,
        )
        orbit = orbit_tick(
            orbit_rt, y, initial_jd, 0.0, reading[0], sensor_config, estimates[0]
        )
        if estimator_kind in (6, 7, 8):
            refs = _estimator_references(
                orbit[0:3], initial_jd, runtime, sensor_config, aug_meta
            )
            applied_t, wheel_h = _estimator_actuator_state(y, estimate_q, runtime, refs)
            update_augmented_estimator(
                estimate_q,
                estimate_w,
                aug_state,
                estimate_p,
                acceleration_psd,
                aug_psd,
                aug_meta,
                sensor_bias_map,
                nom_inertia,
                applied_t,
                wheel_h,
                0.0,
                reading[0],
                sensor_config,
                references=refs,
                estimator_kind=estimator_kind,
                ukf_params=ukf_params,
            )
            if estimator_flags & 1:
                estimates[0, :4] = estimate_q
            if estimator_flags & 2:
                estimates[0, 4:7] = estimate_w
            if estimator_flags & 1024:
                estimates[0, 7:43] = estimate_p[:6, :6].ravel()
                cov_start = 96 + aug_state.size
                estimates[0, cov_start : cov_start + estimate_p.size] = estimate_p.ravel()
            if estimator_flags & 4:
                estimates[0, 78:87] = estimate_p[:3, :3].ravel()
            if estimator_flags & 8:
                estimates[0, 87:96] = estimate_p[3:6, 3:6].ravel()
            if aug_state.size > 0:
                estimates[0, 96 : 96 + aug_state.size] = aug_state
        elif estimator_kind:
            update_estimator(
                estimator_kind,
                estimate_q,
                estimate_w,
                estimate_p,
                acceleration_psd,
                0.0,
                reading[0],
                sensor_config,
                estimator_flags,
                y[:4],
                y[4:7],
                estimates[0, 43:],
                references=attitude_references(orbit[0:3], initial_jd, runtime, sensor_config),
                ukf_params=ukf_params,
                weights=weights,
            )
            if estimator_flags & 1:
                estimates[0, :4] = estimate_q
            if estimator_flags & 2:
                estimates[0, 4:7] = estimate_w
            if estimator_flags & 1024:
                if estimator_kind == 2:
                    estimates[0, 96:145] = estimate_p.ravel()
                else:
                    estimates[0, 7:43] = estimate_p.ravel()
        if estimator_kind and estimator_flags & EXPECTED_READING_FLAG:
            count_missing_expected_readings(
                estimator_kind,
                estimate_q,
                estimate_p,
                reading[0],
                orbit[0:3],
                initial_jd,
                runtime,
                sensor_config,
                # The orbit estimate keeps the last columns.
                estimates[:, : estimates.shape[1] - orbit_record_width(orbit_rt)],
                0,
            )
        if ctrl_rt.enabled:
            # Command the first ADCS period from the t=0 state, as the
            # coupled propagators do; the loop only re-runs control on ticks.
            (
                prev_ctrl_idx,
                ff_t,
                ff_q,
                ff_w,
                ref_t,
            ) = step_ctrl(
                y,
                0.0,
                initial_jd,
                dt * sensor_every,
                True,
                runtime,
                sensor_config,
                reading[0],
                estimator_kind,
                estimate_q,
                estimate_w,
                ctrl_rt,
                adcs_sm_runtime,
                ctrl_work,
                default_ctrl_idx,
                prev_ctrl_idx,
                active_adcs_mode,
                active_adcs_goal,
                last_ff_torque,
                last_ff_q,
                last_ff_w,
                last_ref_torque,
                goal_y=goal_state(y, orbit),
            )
            last_ff_torque[:] = ff_t
            last_ff_q[:] = ff_q
            last_ff_w[:] = ff_w
            last_ref_torque[:] = ref_t
    if ctrl_log_flags:
        record_control_row(
            0,
            y,
            initial_jd,
            runtime,
            adcs_sm_runtime,
            obc_every,
            adcs_sm_every,
            active_obc_mode,
            active_adcs_mode,
            active_adcs_goal,
            ctrl_log_flags,
            sm_trace,
            ctrl_log,
            cmd_wheel_log,
            cmd_dipole_log,
            last_ff_torque,
            last_ff_q,
            last_ff_w,
            last_ref_torque,
        )
    sm_scalars[0] = active_obc_mode
    sm_scalars[1] = active_adcs_mode
    sm_scalars[2] = active_adcs_goal
    sm_scalars[3] = prev_ctrl_idx
    sm_scalars[4] = pending_cmd_mode
    sm_scalars[5] = pending_cmd_goal


@njit(cache=True, nogil=True)
def _raise_sgp4_error(code: int) -> None:
    if code == 1:
        raise ValueError("SGP4 error 1: mean eccentricity is outside 0 <= e < 1")
    if code == 2:
        raise ValueError("SGP4 error 2: mean motion is not positive")
    if code == 3:
        raise ValueError("SGP4 error 3: perturbed eccentricity is outside 0 <= e <= 1")
    if code == 4:
        raise ValueError("SGP4 error 4: semi-latus rectum is negative")
    if code == 6:
        raise ValueError("SGP4 error 6: satellite has decayed")
    raise ValueError("SGP4 error: unknown code")


@njit(cache=True, nogil=True)
def _orbit_after(
    y: np.ndarray,
    mu: float,
    sgp4_record: np.ndarray,
    initial_jd: float,
    elapsed: float,
    step_dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Orbit ``step_dt`` seconds after the state ``y`` at ``elapsed`` seconds.

    An empty ``sgp4_record`` selects the Keplerian two-body step; otherwise
    SGP4 is evaluated at the absolute time, so steps do not accumulate error.
    """
    if sgp4_record.size == 0:
        return keplerian_step(y[7:10], y[10:13], mu, step_dt)
    t = elapsed + step_dt
    code, position, velocity = sgp4_gcrf_tsince(
        sgp4_record,
        (initial_jd - sgp4_record[EPOCH_JD]) * 1440.0 + t / 60.0,
        initial_jd + t / SECONDS_PER_DAY,
    )
    if code != 0:
        _raise_sgp4_error(code)
    return position, velocity


_UNCOUPLED_LOOP_CACHE: dict = {}


def _make_simulate_uncoupled_loop(runtime: RuntimeParameters):
    """Build the uncoupled loop with the runtime captured by reference.

    Passing the runtime by value copies a 62-field struct at every call
    boundary; the closure reads the fields through its environment and the
    inlined attitude chain flows straight through.
    """
    key = runtime_type_key(runtime)
    entry = _UNCOUPLED_LOOP_CACHE.get(key)
    if entry is not None:
        cached_p, cached = entry
        if cached_p is not runtime and runtime_key(cached_p) != runtime_key(runtime):
            refresh_runtime_in_place(cached_p, runtime)
        return cached

    @njit(cache=True, nogil=True)
    def simulate_uncoupled_loop(
        y: np.ndarray,
        initial_jd: float,
        dt: float,
        full_steps: int,
        remainder: float,
        output: np.ndarray,
        start: int,
        count: int,
        record_every: int,
        sensor_every: int,
        sensor_config: SensorConfig,
        clean: np.ndarray,
        reading: np.ndarray,
        seed: int,
        estimator_kind: int,
        estimate_q: np.ndarray,
        estimate_w: np.ndarray,
        estimate_p: np.ndarray,
        acceleration_psd: np.ndarray,
        estimates: np.ndarray,
        estimator_flags: int,
        reference_mode: int,
        obc_every: int,
        obc_runtime: OBCRuntime,
        obc_work: np.ndarray,
        adcs_sm_every: int,
        adcs_sm_runtime: ADCSSMRuntime,
        adcs_work: np.ndarray,
        sm_trace: np.ndarray,
        ctrl_rt: ControllerRuntime,
        ctrl_work: np.ndarray,
        default_ctrl_idx: int,
        ctrl_log_flags: int,
        ctrl_log: np.ndarray,
        cmd_wheel_log: np.ndarray,
        cmd_dipole_log: np.ndarray,
        rw_enabled: np.ndarray,
        mtq_enabled: np.ndarray,
        base_wheel_max: np.ndarray,
        base_mtq_max: np.ndarray,
        sm_scalars: np.ndarray,
        last_ff_torque: np.ndarray,
        last_ff_q: np.ndarray,
        last_ff_w: np.ndarray,
        last_ref_torque: np.ndarray,
        aug_state: np.ndarray,
        aug_psd: np.ndarray,
        aug_meta: np.ndarray,
        sensor_bias_map: np.ndarray,
        nom_inertia: np.ndarray,
        ukf_params: np.ndarray,
        weights: np.ndarray,
        sensor_errors: SensorErrors,
        orbit_rt: OrbitRuntime,
        sgp4_record: np.ndarray,
        sgp4_residual_s: float,
    ) -> np.ndarray:
        """Advance consecutive uncoupled steps without returning to Python between them.

        ``sgp4_record`` is empty for the Keplerian orbit, or an SGP4 record.
        """
        total_steps = full_steps + int(remainder > 0.0)
        active_obc_mode = int(sm_scalars[0])
        active_adcs_mode = int(sm_scalars[1])
        active_adcs_goal = int(sm_scalars[2])
        prev_ctrl_idx = int(sm_scalars[3])
        pending_cmd_mode = int(sm_scalars[4])
        pending_cmd_goal = int(sm_scalars[5])

        for row in range(start, start + count):
            elapsed = row * dt
            orbit_elapsed = sgp4_residual_s + elapsed
            step_dt = remainder if row == full_steps else dt
            epoch_jd = initial_jd + elapsed / SECONDS_PER_DAY
            refresh_body_disturbances(runtime, seed, row)
            # The orbit advances using its independent Keplerian or SGP4 model.
            # Each attitude RK4 stage sees that orbit at its own stage time.
            position, velocity = _orbit_after(
                y, runtime.mu, sgp4_record, initial_jd, orbit_elapsed, step_dt
            )
            if reference_mode < 0:
                mid_position, mid_velocity = _orbit_after(
                    y, runtime.mu, sgp4_record, initial_jd, orbit_elapsed, 0.5 * step_dt
                )
                y = _rk4_attitude_step_on_orbit(
                    y,
                    epoch_jd,
                    step_dt,
                    runtime,
                    mid_position,
                    mid_velocity,
                    position,
                    velocity,
                )
            y[7:10] = position
            y[10:13] = velocity
            if reference_mode >= 0:
                set_reference_attitude(y, epoch_jd + step_dt / SECONDS_PER_DAY, reference_mode, runtime)
            completed = row + 1
            entered_obc = -1
            fired_tc = -1
            hw_changed = False
            if obc_every > 0 and completed <= full_steps and completed % obc_every == 0:
                elapsed_now = completed * dt
                cur_jd_obc = initial_jd + elapsed_now / SECONDS_PER_DAY
                ace_rad, cov_tr, in_ecl, rate_err, sun_x, sun_y, sun_z, est_valid = compute_obc_cond_inputs(
                    obc_runtime,
                    adcs_sm_runtime,
                    active_adcs_goal,
                    y,
                    cur_jd_obc,
                    runtime,
                    estimator_kind,
                    estimate_q,
                    estimate_p,
                )
                active_obc_mode, cm, cg, entered_obc, fired_tc = _step_obc_core(
                    y,
                    elapsed_now,
                    cur_jd_obc,
                    dt * obc_every,
                    obc_runtime,
                    obc_work,
                    ace_rad,
                    cov_tr,
                    in_ecl,
                    rate_err,
                    sun_x,
                    sun_y,
                    sun_z,
                    est_valid,
                )
                if cm >= 0:
                    pending_cmd_mode = cm
                if cg >= 0:
                    pending_cmd_goal = cg
            if adcs_sm_every > 0 and completed <= full_steps and completed % adcs_sm_every == 0:
                prev_adcs_mode = active_adcs_mode
                active_adcs_mode, active_adcs_goal = step_adcs_sm(
                    completed * dt,
                    adcs_sm_runtime,
                    adcs_work,
                    pending_cmd_mode,
                    pending_cmd_goal,
                )
                pending_cmd_mode = -1
                pending_cmd_goal = -1
                if adcs_sm_runtime.enabled and active_adcs_mode != prev_adcs_mode:
                    apply_hw_mask(adcs_sm_runtime.mode_sensor_mask[active_adcs_mode], sensor_config[8])
                    apply_hw_mask(adcs_sm_runtime.mode_rw_mask[active_adcs_mode], rw_enabled)
                    apply_hw_mask(adcs_sm_runtime.mode_mtq_mask[active_adcs_mode], mtq_enabled)
                    hw_changed = True
            if entered_obc >= 0:
                apply_hw_mask(obc_runtime.state_sensor_mask[entered_obc], sensor_config[8])
                apply_hw_mask(obc_runtime.state_rw_mask[entered_obc], rw_enabled)
                apply_hw_mask(obc_runtime.state_mtq_mask[entered_obc], mtq_enabled)
                hw_changed = True
            if fired_tc >= 0:
                apply_hw_mask(obc_runtime.tc_trans_sensor_mask[fired_tc], sensor_config[8])
                apply_hw_mask(obc_runtime.tc_trans_rw_mask[fired_tc], rw_enabled)
                apply_hw_mask(obc_runtime.tc_trans_mtq_mask[fired_tc], mtq_enabled)
                hw_changed = True
            if hw_changed:
                sync_actuator_enable(
                    rw_enabled,
                    mtq_enabled,
                    base_wheel_max,
                    base_mtq_max,
                    ctrl_rt,
                    runtime.wheel_commands,
                    runtime.dipole_commands,
                )
            if (
                sensor_every > 0
                and completed <= full_steps
                and completed % sensor_every == 0
            ):
                index = completed // sensor_every
                sample_sensors(
                    y,
                    initial_jd + completed * dt / SECONDS_PER_DAY,
                    runtime,
                    sensor_config,
                    clean[index],
                    reading[index],
                    seed,
                    index,
                    sensor_errors,
                )
                orbit = orbit_tick(
                    orbit_rt,
                    y,
                    initial_jd + completed * dt / SECONDS_PER_DAY,
                    dt * sensor_every,
                    reading[index],
                    sensor_config,
                    estimates[index],
                )
                if estimator_kind in (6, 7, 8):
                    refs = _estimator_references(
                        orbit[0:3],
                        initial_jd + completed * dt / SECONDS_PER_DAY,
                        runtime,
                        sensor_config,
                        aug_meta,
                    )
                    applied_t, wheel_h = _estimator_actuator_state(y, estimate_q, runtime, refs)
                    update_augmented_estimator(
                        estimate_q,
                        estimate_w,
                        aug_state,
                        estimate_p,
                        acceleration_psd,
                        aug_psd,
                        aug_meta,
                        sensor_bias_map,
                        nom_inertia,
                        applied_t,
                        wheel_h,
                        dt * sensor_every,
                        reading[index],
                        sensor_config,
                        references=refs,
                        estimator_kind=estimator_kind,
                        ukf_params=ukf_params,
                    )
                    if estimator_flags & 1:
                        estimates[index, :4] = estimate_q
                    if estimator_flags & 2:
                        estimates[index, 4:7] = estimate_w
                    if estimator_flags & 1024:
                        estimates[index, 7:43] = estimate_p[:6, :6].ravel()
                        cov_start = 96 + aug_state.size
                        estimates[index, cov_start : cov_start + estimate_p.size] = estimate_p.ravel()
                    if estimator_flags & 4:
                        estimates[index, 78:87] = estimate_p[:3, :3].ravel()
                    if estimator_flags & 8:
                        estimates[index, 87:96] = estimate_p[3:6, 3:6].ravel()
                    if aug_state.size > 0:
                        estimates[index, 96 : 96 + aug_state.size] = aug_state
                elif estimator_kind:
                    update_estimator(
                        estimator_kind,
                        estimate_q,
                        estimate_w,
                        estimate_p,
                        acceleration_psd,
                        dt * sensor_every,
                        reading[index],
                        sensor_config,
                        estimator_flags,
                        y[:4],
                        y[4:7],
                        estimates[index, 43:],
                        references=attitude_references(orbit[0:3], initial_jd + completed * dt / SECONDS_PER_DAY, runtime, sensor_config),
                        ukf_params=ukf_params,
                        weights=weights,
                    )
                    if estimator_flags & 1:
                        estimates[index, :4] = estimate_q
                    if estimator_flags & 2:
                        estimates[index, 4:7] = estimate_w
                    if estimator_flags & 1024:
                        if estimator_kind == 2:
                            estimates[index, 96:145] = estimate_p.ravel()
                        else:
                            estimates[index, 7:43] = estimate_p.ravel()
                if estimator_kind and estimator_flags & EXPECTED_READING_FLAG:
                    count_missing_expected_readings(
                        estimator_kind,
                        estimate_q,
                        estimate_p,
                        reading[index],
                        orbit[0:3],
                        initial_jd + completed * dt / SECONDS_PER_DAY,
                        runtime,
                        sensor_config,
                        # The orbit estimate keeps the last columns.
                        estimates[:, : estimates.shape[1] - orbit_record_width(orbit_rt)],
                        index,
                    )
                if ctrl_rt.enabled:
                    ctrl_idx = (
                        adcs_sm_runtime.mode_default_controller[active_adcs_mode]
                        if adcs_sm_runtime.enabled
                        else default_ctrl_idx
                    )
                    if ctrl_idx != prev_ctrl_idx:
                        ctrl_work[:] = 0.0
                        prev_ctrl_idx = ctrl_idx
                    cur_jd_ctrl = initial_jd + completed * dt / SECONDS_PER_DAY
                    if ctrl_rt.kinds[ctrl_idx] in (CTRL_ATTITUDE, CTRL_LOVERA, CTRL_WISNIEWSKI, CTRL_MAGSPIN, CTRL_CUSTOM):
                        if (
                            ctrl_rt.kinds[ctrl_idx] == CTRL_MAGSPIN
                            and adcs_sm_runtime.goal_kinds[active_adcs_goal] == 9
                        ):
                            raise ValueError(
                                "MagSpin is a vector-pointing controller and cannot be used with QuaternionGoal"
                            )
                        q_g, w_g = evaluate_goal(
                            active_adcs_goal,
                            adcs_sm_runtime.goal_kinds,
                            adcs_sm_runtime.goal_params,
                            goal_state(y, orbit),
                            cur_jd_ctrl,
                            runtime,
                        )
                    else:
                        q_g = np.full(4, np.nan, dtype=np.float64)
                        w_g = np.full(3, np.nan, dtype=np.float64)
                    ctrl_q = estimate_q if estimator_kind else y[0:4]
                    ctrl_w = estimate_w if estimator_kind else y[4:7]
                    wc_cmd = runtime.wheel_commands
                    dc_cmd = runtime.dipole_commands
                    ff_t, ff_q, ff_w, ref_t = step_controller(
                        ctrl_idx,
                        dt * sensor_every,
                        ctrl_q,
                        ctrl_w,
                        q_g,
                        w_g,
                        y[13:],
                        reading[index],
                        sensor_config,
                        ctrl_rt,
                        ctrl_work,
                        wc_cmd,
                        dc_cmd,
                        completed * dt,
                    )
                    last_ff_torque[:] = ff_t
                    last_ff_q[:] = ff_q
                    last_ff_w[:] = ff_w
                    last_ref_torque[:] = ref_t
            if completed % record_every == 0:
                rec_idx = completed // record_every
                output[rec_idx] = y
                if obc_every > 0:
                    sm_trace[rec_idx, 0] = active_obc_mode
                if adcs_sm_every > 0:
                    sm_trace[rec_idx, 1] = active_adcs_mode
                    sm_trace[rec_idx, 2] = active_adcs_goal
                if ctrl_log_flags:
                    if ctrl_log_flags & 1:
                        cur_jd = initial_jd + min(completed * dt, full_steps * dt + remainder) / SECONDS_PER_DAY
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
            elif completed == total_steps:
                output[-1] = y
                if obc_every > 0:
                    sm_trace[-1, 0] = active_obc_mode
                if adcs_sm_every > 0:
                    sm_trace[-1, 1] = active_adcs_mode
                    sm_trace[-1, 2] = active_adcs_goal
                if ctrl_log_flags:
                    if ctrl_log_flags & 1:
                        cur_jd = initial_jd + (full_steps * dt + remainder) / SECONDS_PER_DAY
                        gq, gw = evaluate_goal(
                            active_adcs_goal,
                            adcs_sm_runtime.goal_kinds,
                            adcs_sm_runtime.goal_params,
                            y,
                            cur_jd,
                            runtime,
                        )
                        ctrl_log[-1, 0:4] = gq
                        ctrl_log[-1, 4:7] = gw
                    if ctrl_log_flags & 2:
                        ctrl_log[-1, 7:10] = last_ff_torque
                    if ctrl_log_flags & 4:
                        ctrl_log[-1, 10:14] = last_ff_q
                    if ctrl_log_flags & 8:
                        ctrl_log[-1, 14:17] = last_ff_w
                    if ctrl_log_flags & 16:
                        ctrl_log[-1, 17:20] = last_ref_torque
                    if (ctrl_log_flags & 32) and runtime.wheel_commands.size > 0:
                        cmd_wheel_log[-1, :] = runtime.wheel_commands
                    if (ctrl_log_flags & 64) and runtime.dipole_commands.size > 0:
                        cmd_dipole_log[-1, :] = runtime.dipole_commands
        sm_scalars[0] = active_obc_mode
        sm_scalars[1] = active_adcs_mode
        sm_scalars[2] = active_adcs_goal
        sm_scalars[3] = prev_ctrl_idx
        sm_scalars[4] = pending_cmd_mode
        sm_scalars[5] = pending_cmd_goal
        return y


    _UNCOUPLED_LOOP_CACHE[key] = (runtime, simulate_uncoupled_loop)
    return simulate_uncoupled_loop


def _simulate_uncoupled_loop(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    runtime: RuntimeParameters,
    output: np.ndarray,
    start: int,
    count: int,
    record_every: int,
    sensor_every: int,
    sensor_config: SensorConfig,
    clean: np.ndarray,
    reading: np.ndarray,
    seed: int,
    estimator_kind: int,
    estimate_q: np.ndarray,
    estimate_w: np.ndarray,
    estimate_p: np.ndarray,
    acceleration_psd: np.ndarray,
    estimates: np.ndarray,
    estimator_flags: int,
    reference_mode: int,
    obc_every: int,
    obc_runtime: OBCRuntime,
    obc_work: np.ndarray,
    adcs_sm_every: int,
    adcs_sm_runtime: ADCSSMRuntime,
    adcs_work: np.ndarray,
    sm_trace: np.ndarray,
    ctrl_rt: ControllerRuntime,
    ctrl_work: np.ndarray,
    default_ctrl_idx: int,
    ctrl_log_flags: int,
    ctrl_log: np.ndarray,
    cmd_wheel_log: np.ndarray,
    cmd_dipole_log: np.ndarray,
    rw_enabled: np.ndarray,
    mtq_enabled: np.ndarray,
    base_wheel_max: np.ndarray,
    base_mtq_max: np.ndarray,
    sm_scalars: np.ndarray,
    last_ff_torque: np.ndarray,
    last_ff_q: np.ndarray,
    last_ff_w: np.ndarray,
    last_ref_torque: np.ndarray,
    aug_state: np.ndarray,
    aug_psd: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
    nom_inertia: np.ndarray,
    ukf_params: np.ndarray,
    weights: np.ndarray,
    sensor_errors: SensorErrors,
    orbit_rt: OrbitRuntime,
    sgp4_record: np.ndarray,
    sgp4_residual_s: float,
) -> np.ndarray:
    """Delegate to the by-reference uncoupled loop built for ``runtime``."""
    return _make_simulate_uncoupled_loop(runtime)(
        y,
        initial_jd,
        dt,
        full_steps,
        remainder,
        output,
        start,
        count,
        record_every,
        sensor_every,
        sensor_config,
        clean,
        reading,
        seed,
        estimator_kind,
        estimate_q,
        estimate_w,
        estimate_p,
        acceleration_psd,
        estimates,
        estimator_flags,
        reference_mode,
        obc_every,
        obc_runtime,
        obc_work,
        adcs_sm_every,
        adcs_sm_runtime,
        adcs_work,
        sm_trace,
        ctrl_rt,
        ctrl_work,
        default_ctrl_idx,
        ctrl_log_flags,
        ctrl_log,
        cmd_wheel_log,
        cmd_dipole_log,
        rw_enabled,
        mtq_enabled,
        base_wheel_max,
        base_mtq_max,
        sm_scalars,
        last_ff_torque,
        last_ff_q,
        last_ff_w,
        last_ref_torque,
        aug_state,
        aug_psd,
        aug_meta,
        sensor_bias_map,
        nom_inertia,
        ukf_params,
        weights,
        sensor_errors,
        orbit_rt,
        sgp4_record,
        sgp4_residual_s,
    )

def require_sgp4_orbit(
    runtime: RuntimeParameters, ignore_thruster_force: bool = False
) -> None:
    """Reject orbit forces that SGP4 cannot apply.

    SGP4 has its own WGS-72 J2-J4 gravity and B* drag.  A drag force or torque
    model is the source of B*; torque models are unaffected.

    :param ignore_thruster_force: Accept thrusters of non-zero thrust; their
        torque still acts on the attitude, their force is not applied.
    :raises ValueError: For zonal gravity terms, an SRP or third-body force,
        or (unless ``ignore_thruster_force``) a thruster with non-zero thrust.
    """
    hint = ""
    if np.any(runtime.zonals != 0.0):
        dropped = "zonal gravity terms"
    elif runtime.srp_force:
        dropped = "an SRP force"
    elif runtime.third_body:
        dropped = "a third-body force"
    elif not ignore_thruster_force and np.any(runtime.thruster_thrust != 0.0):
        dropped = "thruster thrust"
        hint = (
            ", or set Solver(ignore_thruster_force=True) to apply thruster "
            "torque only"
        )
    else:
        return
    raise ValueError(
        "SGP4 includes its own WGS-72 J2-J4 gravity and B* drag; it cannot apply "
        f"{dropped}{hint}"
    )


def require_two_body_orbit(runtime, ignore_thruster_force: bool = False) -> None:
    """Reject a runtime whose orbit forces or thrust the split solver would drop.

    The split solver advances the orbit with the two-body Keplerian step only.
    Torque models are unaffected. Force models are rejected by presence:
    whether they act depends on the run, so nothing confirms in advance that
    they stay zero.

    :param ignore_thruster_force: Accept thrusters of non-zero thrust; their
        torque still acts on the attitude, their force is not applied.
    :raises ValueError: If the runtime holds zonal gravity terms, a drag, SRP
        or third-body force, or (unless ``ignore_thruster_force``) a thruster
        with non-zero thrust.
    """
    hint = ""
    if np.any(runtime.zonals != 0.0):
        dropped = "zonal gravity terms"
    elif runtime.drag_force:
        dropped = "a drag force"
    elif runtime.srp_force:
        dropped = "an SRP force"
    elif runtime.third_body:
        dropped = "a third-body force"
    elif not ignore_thruster_force and np.any(runtime.thruster_thrust != 0.0):
        dropped = "thruster thrust"
        hint = (
            ", or set Solver(ignore_thruster_force=True) to apply thruster "
            "torque only"
        )
    else:
        return
    raise ValueError(
        "the split (Keplerian) solver flies a two-body orbit and cannot apply "
        f"{dropped}; use a CoupledSolver{hint}"
    )


def simulate_uncoupled(
    state: State,
    satellite: Satellite,
    environment: Environment,
    dynamics: DynamicsConfig,
    dt: float,
    tf: float,
    record_every: int,
    sensor_every: int,
    seed: int,
    estimator_flags: int,
    progress: bool = False,
    progress_chunk_steps: int = 500,
    reference_mode: int = -1,
    ctrl_log_flags: int = 0,
    ignore_thruster_force: bool = False,
    sgp4_record: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    r"""Run an uncoupled orbital + attitude simulation in JIT chunks.

    :param state: Initial simulation state.
    :type state: State
    :param satellite: Satellite configuration.
    :type satellite: Satellite
    :param environment: Environment configuration.
    :type environment: Environment
    :param dynamics: Dynamics configuration.
    :type dynamics: DynamicsConfig
    :param dt: Integration time step in seconds.
    :type dt: float
    :param tf: Final simulation time in seconds.
    :type tf: float
    :param record_every: Record trajectory every N steps.
    :type record_every: int
    :param sensor_every: Sample sensors every N steps.
    :type sensor_every: int
    :param seed: Random seed for sensor noise.
    :type seed: int
    :param estimator_flags: Bitmask selecting attitude estimator outputs.
    :type estimator_flags: int
    :param progress: Whether to yield progress updates in chunks.
    :type progress: bool
    :param progress_chunk_steps: Number of steps per progress chunk.
    :type progress_chunk_steps: int
    :param reference_mode: Reference attitude mode index (``-1`` for none).
    :type reference_mode: int
    :param ctrl_log_flags: Bitmask for control-loop logging.
    :type ctrl_log_flags: int
    :param ignore_thruster_force: Accept thrusters of non-zero thrust and apply
        only their torque; the two-body orbit ignores their force.
    :type ignore_thruster_force: bool
    :param sgp4_record: SGP4 record from the bound
        :class:`SGP4OrbitalPropagator`, or ``None`` for the Keplerian orbit.
        With SGP4 the initial orbit is replaced by SGP4 at the initial epoch.
    :type sgp4_record: np.ndarray | None
    :return: Tuple of elapsed times, state matrix, and optional sensor/control arrays.
    :rtype: tuple[np.ndarray, ...]

    """
    tf = float(tf)
    if not math.isfinite(tf) or tf < 0:
        raise ValueError("tf must be finite and nonnegative seconds")
    if isinstance(record_every, bool) or record_every < 1:
        raise ValueError("record_every must be a positive integer")
    if (
        isinstance(progress_chunk_steps, bool)
        or not isinstance(progress_chunk_steps, int)
        or progress_chunk_steps < 1
    ):
        raise ValueError("progress_chunk_steps must be a positive integer")
    runtime = prepare_runtime(satellite, environment, dynamics)
    y = pack_state(state, runtime.wheel_commands.size)
    sgp4_residual_s = 0.0
    if sgp4_record is None:
        require_two_body_orbit(runtime, ignore_thruster_force)
        sgp4_record = np.empty(0, dtype=np.float64)
    else:
        require_sgp4_orbit(runtime, ignore_thruster_force)
        sgp4_record = np.ascontiguousarray(sgp4_record, dtype=np.float64)
        jd, sgp4_residual_s = start_epoch(state.orbit)
        code, y[7:10], y[10:13] = sgp4_gcrf_tsince(
            sgp4_record, (jd - sgp4_record[EPOCH_JD]) * 1440.0 + sgp4_residual_s / 60.0, jd
        )
        if code:
            raise ValueError(error_message(code))
    if runtime.wheel_commands.size:
        project_wheel_momentum(y, runtime)
    if runtime.body_fixed_force:
        raise ValueError(
            "the split (Keplerian) solver flies a two-body orbit and cannot "
            "apply a body-fixed force; use a CoupledSolver, or a "
            "ConstantTorqueModel for its torque alone"
        )
    full_steps, remainder = split_duration(tf, dt)
    total_steps = full_steps + int(remainder > 0.0)
    sampled_steps = np.arange(0, total_steps + 1, record_every, dtype=np.int64)
    elapsed = np.minimum(sampled_steps.astype(np.float64) * dt, tf)
    if sampled_steps[-1] != total_steps:
        elapsed = np.append(elapsed, tf)
    else:
        elapsed[-1] = tf
    output = np.empty((elapsed.size, y.size), dtype=np.float64)
    if reference_mode >= 0:
        set_reference_attitude(y, state.orbit.julian_date, reference_mode, runtime)
    output[0] = y
    sensor_config = prepare_sensors(
        satellite.adcs.sensors if sensor_every else [], environment
    )
    sensor_errors = prepare_sensor_errors(
        satellite.adcs.sensors if sensor_every else [], dt * sensor_every, environment
    )
    width = max(1, int(np.sum(sensor_config[-2])))
    sensor_rows = full_steps // sensor_every + 1 if sensor_every else 1
    clean = np.full((sensor_rows, width), np.nan)
    reading = np.full_like(clean, np.nan)
    estimator_kind, estimate_q, estimate_w, estimate_p, acceleration_psd = (
        prepare_estimator(satellite.adcs.estimator)
    )
    aug_state, aug_psd, aug_meta, sensor_bias_map, nom_inertia = (
        prepare_augmented_estimator(
            satellite.adcs.estimator, satellite.adcs.sensors, runtime.inertia
        )
    )
    ukf_params = prepare_ukf_params(satellite.adcs.estimator)
    determination_weights = prepare_determination_weights(
        satellite.adcs.estimator, len(satellite.adcs.sensors)
    )
    cov_extra = estimate_p.size if estimator_kind in (2, 6, 7, 8) else 0
    orbit_rt = prepare_orbit_runtime(
        getattr(satellite.adcs, "orbit_estimator", None),
        getattr(satellite.adcs, "use_estimated_orbit", True),
        satellite.adcs.sensors,
    )
    # One column per fine Sun or Earth sensor when recorded, then the orbit
    # estimate, which always takes the last columns.
    expected_width = (
        expected_reading_width(sensor_config)
        if estimator_flags & EXPECTED_READING_FLAG
        else 0
    )
    estimates = np.full(
        (
            sensor_rows,
            96 + aug_state.size + cov_extra + expected_width + orbit_record_width(orbit_rt),
        ),
        np.nan,
    )
    has_estimates = bool(estimator_kind or orbit_rt.kind)
    goal_table = GoalTable()
    ctrl_table = ControllerTable()
    default_ctrl_idx = ctrl_table.register(satellite.adcs.controller)
    adcs_sm_runtime = prepare_adcs_sm(
        satellite.adcs.state_machine,
        goal_table,
        ctrl_table,
        sensors=satellite.adcs.sensors,
        reaction_wheels=satellite.adcs.reaction_wheels,
        magnetorquers=satellite.adcs.magnetorquers,
    )
    wheel_torque_limits = np.asarray(
        [w.max_torque for w in satellite.adcs.reaction_wheels], dtype=np.float64
    )
    bus_inertia = np.linalg.inv(runtime.inverse_bus_inertia) if runtime.wheel_axes.shape[0] > 0 else runtime.inertia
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
    ctrl_work = init_controller_work(ctrl_rt)
    obc_runtime = prepare_obc(
        satellite.obc,
        adcs_sm_runtime,
        goal_table,
        sensors=satellite.adcs.sensors,
        reaction_wheels=satellite.adcs.reaction_wheels,
        magnetorquers=satellite.adcs.magnetorquers,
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
    obc_every = satellite.obc.N if obc_runtime.enabled and satellite.obc is not None else 0
    adcs_sm_every = satellite.adcs.N if (adcs_sm_runtime.enabled or obc_every > 0) else 0
    obc_work = init_obc_work(obc_runtime)
    adcs_work = init_adcs_work(adcs_sm_runtime)
    sm_trace = np.full((elapsed.size, 3), -1, dtype=np.int64)
    ctrl_log = (
        np.full((elapsed.size, 20), np.nan, dtype=np.float64)
        if (ctrl_log_flags & 31)
        else np.empty((0, 0), dtype=np.float64)
    )
    cmd_wheel_log = (
        np.full((elapsed.size, runtime.wheel_commands.size), np.nan, dtype=np.float64)
        if (ctrl_log_flags & 32)
        else np.empty((0, 0), dtype=np.float64)
    )
    cmd_dipole_log = (
        np.full((elapsed.size, runtime.dipole_commands.size), np.nan, dtype=np.float64)
        if (ctrl_log_flags & 64)
        else np.empty((0, 0), dtype=np.float64)
    )
    has_sm = obc_every > 0 or adcs_sm_every > 0
    base_wheel_max = ctrl_rt.wheel_max_torque.copy()
    base_mtq_max = ctrl_rt.mtq_max_dipole.copy()
    sm_scalars = np.zeros(6, dtype=np.int64)
    last_ff_torque = np.full(3, np.nan, dtype=np.float64)
    last_ff_q = np.full(4, np.nan, dtype=np.float64)
    last_ff_w = np.full(3, np.nan, dtype=np.float64)
    last_ref_torque = np.full(3, np.nan, dtype=np.float64)

    def _init_step0() -> None:
        _init_uncoupled_step0(
            y,
            state.orbit.julian_date,
            dt,
            runtime,
            sensor_every,
            sensor_config,
            clean,
            reading,
            seed,
            estimator_kind,
            estimate_q,
            estimate_w,
            estimate_p,
            acceleration_psd,
            estimates,
            estimator_flags,
            obc_every,
            obc_runtime,
            obc_work,
            adcs_sm_every,
            adcs_sm_runtime,
            adcs_work,
            sm_trace,
            ctrl_rt,
            ctrl_work,
            default_ctrl_idx,
            ctrl_log_flags,
            ctrl_log,
            cmd_wheel_log,
            cmd_dipole_log,
            rw_enabled,
            mtq_enabled,
            base_wheel_max,
            base_mtq_max,
            sm_scalars,
            last_ff_torque,
            last_ff_q,
            last_ff_w,
            last_ref_torque,
            aug_state,
            aug_psd,
            aug_meta,
            sensor_bias_map,
            nom_inertia,
            ukf_params,
            determination_weights,
            sensor_errors,
            orbit_rt,
        )

    def _run_chunk(start: int, count: int) -> np.ndarray:
        return _simulate_uncoupled_loop(
            y,
            state.orbit.julian_date,
            dt,
            full_steps,
            remainder,
            runtime,
            output,
            start,
            count,
            record_every,
            sensor_every,
            sensor_config,
            clean,
            reading,
            seed,
            estimator_kind,
            estimate_q,
            estimate_w,
            estimate_p,
            acceleration_psd,
            estimates,
            estimator_flags,
            reference_mode,
            obc_every,
            obc_runtime,
            obc_work,
            adcs_sm_every,
            adcs_sm_runtime,
            adcs_work,
            sm_trace,
            ctrl_rt,
            ctrl_work,
            default_ctrl_idx,
            ctrl_log_flags,
            ctrl_log,
            cmd_wheel_log,
            cmd_dipole_log,
            rw_enabled,
            mtq_enabled,
            base_wheel_max,
            base_mtq_max,
            sm_scalars,
            last_ff_torque,
            last_ff_q,
            last_ff_w,
            last_ref_torque,
            aug_state,
            aug_psd,
            aug_meta,
            sensor_bias_map,
            nom_inertia,
            ukf_params,
            determination_weights,
            sensor_errors,
            orbit_rt,
            sgp4_record,
            sgp4_residual_s,
        )

    if progress and total_steps:
        from tqdm import tqdm

        with tqdm(total=1, desc="Compiling Numba kernels", unit="stage") as bar:
            _init_step0()
            _run_chunk(0, 0)
            bar.update(1)

        with tqdm(
            total=total_steps,
            desc="Running Python (Numba)",
            unit="step",
        ) as bar:
            for start in range(0, total_steps, progress_chunk_steps):
                count = min(progress_chunk_steps, total_steps - start)
                y = _run_chunk(start, count)
                bar.update(count)
    else:
        _init_step0()
        if total_steps:
            _run_chunk(0, total_steps)
    if ctrl_log_flags > 0:
        return (
            (elapsed, output, clean, reading, estimates, sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log)
            if has_estimates
            else (elapsed, output, clean, reading, sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log) if sensor_every
            else (elapsed, output, sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log)
        )
    if has_sm:
        return (
            (elapsed, output, clean, reading, estimates, sm_trace)
            if has_estimates
            else (elapsed, output, clean, reading, sm_trace) if sensor_every else (elapsed, output, sm_trace)
        )
    return (
        (elapsed, output, clean, reading, estimates)
        if has_estimates
        else (elapsed, output, clean, reading) if sensor_every else (elapsed, output)
    )
