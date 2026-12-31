"""Numba coordinator for uncoupled Keplerian orbit and attitude propagation."""

import math
from typing import Any

import numpy as np
from numba import njit

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators.reaction_wheel import (
    max_torque_limits,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import (
    ControllerRuntime,
    init_controller_work,
    sync_actuator_enable,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    OrbitRuntime,
    goal_state,
    missing_goal_orbit,
    orbit_record_width,
    orbit_tick,
    orbit_tick_py,
    prepare_orbit_runtime,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    EstimatorLive,
    EstimatorRuntime,
    live_trace,
    loaded_estimator_kind,
    new_estimator_work,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    SensorConfig,
    SensorErrors,
    prepare_sensor_errors,
    prepare_sensors,
    sample_sensors,
    sample_sensors_py,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.wheel_speed import sample_wheel_speeds
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSSMRuntime,
    apply_hw_mask,
    enabled_bitmask,
    evaluate_goal,
    init_adcs_work,
    step_adcs_sm,
)
from GenADCS.backends.python.hardware.OBC_subsystem.runtime import (
    OBCRuntime,
    _merge_adcs_command,
    _step_obc_core,
    init_obc_work,
)
from GenADCS.backends.python.helpers.math.time._time_grid import split_duration
from GenADCS.backends.python.propagation._sensor_history import (
    history_rows,
    history_stride,
    prepare_history_row,
)
from GenADCS.backends.python.propagation.attitude_propagators.reference_attitude_propagator import (
    set_reference_attitude,
    set_reference_with_rates,
)
from GenADCS.backends.python.propagation.attitude_propagators.rk4_attitude_propagator import (
    attitude_derivative,
)
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    SECONDS_PER_DAY,
    SIGNAL_CHUNK_STEPS,
    RuntimeParameters,
    _stage_runtime,
    check_integration_state,
    prepare_runtime,
    project_wheel_momentum,
    refresh_body_disturbances,
    rk4_with_wheel_events,
)
from GenADCS.backends.python.propagation.coupled_propagators._estimator_tick import (
    allocate_estimates,
    estimator_tick,
    estimator_tick_py,
)
from GenADCS.backends.python.propagation.coupled_propagators._state_layout import (
    pack_state,
)
from GenADCS.backends.python.propagation.orbital_propagators._sgp4_kernel import (
    EPOCH_JD,
    error_message,
    sgp4_gcrf_tsince,
)
from GenADCS.backends.python.propagation.orbital_propagators.keplerian_orbital_propagator import (
    keplerian_step,
)
from GenADCS.backends.python.state import State
from GenADCS.backends.shared import _runtime_spec as layout
from GenADCS.backends.shared._sgp4_time import start_epoch
from GenADCS.backends.shared.simulationresult import control_log as ctrl

from ._control_loop import (
    apply_plant_limits,
    check_obc_inputs,
    discard_fault_timeline,
    initial_obc_inputs,
    prepare_control_loop,
    record_control_row,
    record_control_row_py,
    step_ctrl,
    step_ctrl_py,
    step_obc_and_sm,
    step_obc_and_sm_py,
)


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
    est_rt: EstimatorRuntime,
    est_inherit: int,
    est_work: np.ndarray,
    live: EstimatorLive,
    cov_start: int,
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
    sensor_errors: SensorErrors,
    orbit_rt: OrbitRuntime,
) -> None:
    """Evaluate initial step-0 state machines, hardware masks, sensors, controller, and logs."""
    active_obc_mode = int(obc_work[0])
    active_adcs_mode = int(adcs_work[0])
    active_adcs_goal = int(adcs_work[1])
    pending_cmd_mode = -1
    pending_cmd_goal = -1
    if obc_every > 0:
        init_state = int(obc_work[0])
        pending_cmd_mode = obc_runtime.state_adcs_mode[init_state]
        pending_cmd_goal = obc_runtime.state_adcs_goal[init_state]
        # Initial settings survive a t=0 transition unless explicitly overridden.
        apply_hw_mask(obc_runtime.state_sensor_mask[init_state], sensor_config[8])
        apply_hw_mask(obc_runtime.state_rw_mask[init_state], rw_enabled)
        apply_hw_mask(obc_runtime.state_mtq_mask[init_state], mtq_enabled)
        apply_hw_mask(obc_runtime.state_thruster_mask[init_state], runtime.thruster_enabled)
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
        active_obc_mode, cm, cg, _, _ = _step_obc_core(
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
        check_obc_inputs(obc_runtime, obc_work, int(init_state), 0.0, orbit_rt)
        pending_cmd_mode, pending_cmd_goal = _merge_adcs_command(
            pending_cmd_mode, pending_cmd_goal, cm, cg
        )
        sm_trace[0, 0] = active_obc_mode
    if adcs_sm_every > 0:
        discard_fault_timeline(0.0, obc_runtime, obc_work, adcs_sm_runtime, adcs_work, False)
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
            apply_hw_mask(
                adcs_sm_runtime.mode_thruster_mask[active_adcs_mode], runtime.thruster_enabled
            )
    if obc_every > 0 or adcs_sm_every > 0:
        sm_trace[0, 3] = enabled_bitmask(runtime.thruster_enabled)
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
            # Split solvers allow nonzero thrust only for its attitude torque.
            ignore_thruster_force=True,
        )
        sample_wheel_speeds(orbit_rt.wheels, y, seed, 0, 0.0)
        orbit = orbit_tick(orbit_rt, y, initial_jd, 0.0, reading[0], sensor_config, estimates[0])
        est_idx = (
            adcs_sm_runtime.mode_default_estimator[active_adcs_mode]
            if adcs_sm_runtime.enabled
            else est_inherit
        )
        kind = estimator_tick(
            est_idx,
            active_adcs_mode,
            True,
            est_work,
            est_rt,
            live,
            y,
            initial_jd,
            0.0,
            runtime,
            sensor_config,
            reading[0],
            estimator_flags,
            estimates,
            0,
            cov_start,
            orbit[0:3],
            orbit_record_width(orbit_rt),
            orbit_state=orbit,
            orbit_rt=orbit_rt,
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
                kind,
                live.q,
                live.w,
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
                orbit_missing=missing_goal_orbit(orbit_rt),
                orbit_rt=orbit_rt,
                est_work=est_work,
                loaded_kind=loaded_estimator_kind(est_rt, est_work),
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
        return keplerian_step(y[layout.POSITION], y[layout.VELOCITY], mu, step_dt)
    t = elapsed + step_dt
    code, position, velocity = sgp4_gcrf_tsince(
        sgp4_record,
        (initial_jd - sgp4_record[EPOCH_JD]) * 1440.0 + t / 60.0,
        initial_jd + t / SECONDS_PER_DAY,
    )
    if code != 0:
        _raise_sgp4_error(code)
    return position, velocity


@njit(cache=True, nogil=True)
def _set_orbit_reference(
    y: np.ndarray,
    epoch_jd: float,
    mode: int,
    runtime: RuntimeParameters,
    sgp4_record: np.ndarray,
    initial_jd: float,
    elapsed: float,
) -> None:
    if sgp4_record.size == 0:
        set_reference_attitude(y, epoch_jd, mode, runtime)
        return
    # SGP4's reported velocity defines the tangent but can differ from dr/dt.
    # Differentiate both channels at fixed offsets, independent of solver dt.
    h = 0.2
    r0, v0 = _orbit_after(y, runtime.mu, sgp4_record, initial_jd, elapsed, -h)
    r1, v1 = _orbit_after(y, runtime.mu, sgp4_record, initial_jd, elapsed, h)
    set_reference_with_rates(
        y, epoch_jd, mode, runtime, (r1 - r0) / (2.0 * h), (v1 - v0) / (2.0 * h)
    )


@njit(cache=True, nogil=True)
def _kepler_after(
    y: np.ndarray,
    mu: float,
    _sgp4_record: np.ndarray,
    _initial_jd: float,
    _elapsed: float,
    step_dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    return keplerian_step(y[layout.POSITION], y[layout.VELOCITY], mu, step_dt)


@njit(cache=True, nogil=True)
def _sgp4_after(
    y: np.ndarray,
    _mu: float,
    sgp4_record: np.ndarray,
    initial_jd: float,
    elapsed: float,
    step_dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    t = elapsed + step_dt
    code, position, velocity = sgp4_gcrf_tsince(
        sgp4_record,
        (initial_jd - sgp4_record[EPOCH_JD]) * 1440.0 + t / 60.0,
        initial_jd + t / SECONDS_PER_DAY,
    )
    if code != 0:
        _raise_sgp4_error(code)
    return position, velocity


@njit(cache=True, nogil=True)
def _kepler_rk4_att_chunk(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    runtime: RuntimeParameters,
    stages: Any,
    output: np.ndarray,
    start: int,
    count: int,
    record_every: int,
    seed: int,
    _reference_mode: int,
    sgp4_record: np.ndarray,
    sgp4_residual_s: float,
) -> np.ndarray:
    total_steps = full_steps + int(remainder > 0.0)
    for row in range(start, start + count):
        elapsed = row * dt
        step_dt = remainder if row == full_steps else dt
        epoch_jd = initial_jd + elapsed / SECONDS_PER_DAY
        refresh_body_disturbances(runtime, seed, row)
        y = rk4_with_wheel_events(
            y,
            epoch_jd,
            step_dt,
            stages,
            attitude_derivative,
            _kepler_after,
            (runtime.mu, sgp4_record, initial_jd, sgp4_residual_s + elapsed),
        )
        check_integration_state(y, runtime.radius)
        completed = row + 1
        if completed % record_every == 0:
            output[completed // record_every, :] = y
        elif completed == total_steps:
            output[-1, :] = y
    return y


@njit(cache=True, nogil=True)
def _kepler_ref_att_chunk(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    runtime: RuntimeParameters,
    _stages: Any,
    output: np.ndarray,
    start: int,
    count: int,
    record_every: int,
    seed: int,
    reference_mode: int,
    _sgp4_record: np.ndarray,
    _sgp4_residual_s: float,
) -> np.ndarray:
    total_steps = full_steps + int(remainder > 0.0)
    for row in range(start, start + count):
        elapsed = row * dt
        step_dt = remainder if row == full_steps else dt
        epoch_jd = initial_jd + elapsed / SECONDS_PER_DAY
        refresh_body_disturbances(runtime, seed, row)
        y[layout.POSITION], y[layout.VELOCITY] = keplerian_step(
            y[layout.POSITION], y[layout.VELOCITY], runtime.mu, step_dt
        )
        check_integration_state(y, runtime.radius)
        set_reference_attitude(y, epoch_jd + step_dt / SECONDS_PER_DAY, reference_mode, runtime)
        completed = row + 1
        if completed % record_every == 0:
            output[completed // record_every, :] = y
        elif completed == total_steps:
            output[-1, :] = y
    return y


@njit(cache=True, nogil=True)
def _sgp4_rk4_att_chunk(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    runtime: RuntimeParameters,
    stages: Any,
    output: np.ndarray,
    start: int,
    count: int,
    record_every: int,
    seed: int,
    _reference_mode: int,
    sgp4_record: np.ndarray,
    sgp4_residual_s: float,
) -> np.ndarray:
    total_steps = full_steps + int(remainder > 0.0)
    for row in range(start, start + count):
        elapsed = row * dt
        orbit_elapsed = sgp4_residual_s + elapsed
        step_dt = remainder if row == full_steps else dt
        epoch_jd = initial_jd + elapsed / SECONDS_PER_DAY
        refresh_body_disturbances(runtime, seed, row)
        y = rk4_with_wheel_events(
            y,
            epoch_jd,
            step_dt,
            stages,
            attitude_derivative,
            _sgp4_after,
            (runtime.mu, sgp4_record, initial_jd, orbit_elapsed),
        )
        check_integration_state(y, runtime.radius)
        completed = row + 1
        if completed % record_every == 0:
            output[completed // record_every, :] = y
        elif completed == total_steps:
            output[-1, :] = y
    return y


@njit(cache=True, nogil=True)
def _sgp4_ref_att_chunk(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    runtime: RuntimeParameters,
    _stages: Any,
    output: np.ndarray,
    start: int,
    count: int,
    record_every: int,
    seed: int,
    reference_mode: int,
    sgp4_record: np.ndarray,
    sgp4_residual_s: float,
) -> np.ndarray:
    total_steps = full_steps + int(remainder > 0.0)
    h = 0.2
    for row in range(start, start + count):
        elapsed = row * dt
        orbit_elapsed = sgp4_residual_s + elapsed
        step_dt = remainder if row == full_steps else dt
        epoch_jd = initial_jd + elapsed / SECONDS_PER_DAY
        refresh_body_disturbances(runtime, seed, row)
        y[layout.POSITION], y[layout.VELOCITY] = _sgp4_after(
            y, runtime.mu, sgp4_record, initial_jd, orbit_elapsed, step_dt
        )
        check_integration_state(y, runtime.radius)
        t_end = orbit_elapsed + step_dt
        r0, v0 = _sgp4_after(y, runtime.mu, sgp4_record, initial_jd, t_end, -h)
        r1, v1 = _sgp4_after(y, runtime.mu, sgp4_record, initial_jd, t_end, h)
        set_reference_with_rates(
            y,
            epoch_jd + step_dt / SECONDS_PER_DAY,
            reference_mode,
            runtime,
            (r1 - r0) / (2.0 * h),
            (v1 - v0) / (2.0 * h),
        )
        completed = row + 1
        if completed % record_every == 0:
            output[completed // record_every, :] = y
        elif completed == total_steps:
            output[-1, :] = y
    return y


@njit(cache=True, nogil=True)
def _simulate_uncoupled_loop(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    runtime: RuntimeParameters,
    stages: RuntimeParameters,
    output: np.ndarray,
    start: int,
    count: int,
    record_every: int,
    sensor_every: int,
    sensor_config: SensorConfig,
    clean: np.ndarray,
    reading: np.ndarray,
    seed: int,
    est_rt: EstimatorRuntime,
    est_inherit: int,
    est_work: np.ndarray,
    live: EstimatorLive,
    cov_start: int,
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
    sensor_errors: SensorErrors,
    orbit_rt: OrbitRuntime,
    sgp4_record: np.ndarray,
    sgp4_residual_s: float,
    history_every: int = 1,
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
        if reference_mode < 0:
            y = rk4_with_wheel_events(
                y,
                epoch_jd,
                step_dt,
                stages,
                attitude_derivative,
                _orbit_after,
                (runtime.mu, sgp4_record, initial_jd, orbit_elapsed),
            )
        else:
            y[layout.POSITION], y[layout.VELOCITY] = _orbit_after(
                y, runtime.mu, sgp4_record, initial_jd, orbit_elapsed, step_dt
            )
        check_integration_state(y, runtime.radius)
        if reference_mode >= 0:
            _set_orbit_reference(
                y,
                epoch_jd + step_dt / SECONDS_PER_DAY,
                reference_mode,
                runtime,
                sgp4_record,
                initial_jd,
                orbit_elapsed + step_dt,
            )
        completed = row + 1
        on_obc = obc_every > 0 and completed <= full_steps and completed % obc_every == 0
        on_adcs = adcs_sm_every > 0 and completed <= full_steps and completed % adcs_sm_every == 0
        jd_now = initial_jd + completed * dt / SECONDS_PER_DAY
        # The OBC sees the last estimate. The selected mode applies to this
        # sample even when the tick is not retained in the output history.
        if on_obc or on_adcs:
            loaded = est_work[0]
            kind = int(est_rt.kinds[loaded]) if loaded >= 0 else 0
            (
                active_obc_mode,
                active_adcs_mode,
                active_adcs_goal,
                pending_cmd_mode,
                pending_cmd_goal,
            ) = step_obc_and_sm(
                y,
                completed * dt,
                jd_now,
                dt * obc_every,
                on_obc,
                on_adcs,
                runtime,
                sensor_config,
                adcs_sm_runtime,
                obc_runtime,
                obc_work,
                adcs_work,
                kind,
                live.q,
                live.w,
                active_obc_mode,
                active_adcs_mode,
                active_adcs_goal,
                pending_cmd_mode,
                pending_cmd_goal,
                rw_enabled,
                mtq_enabled,
                base_wheel_max,
                base_mtq_max,
                ctrl_rt,
                est_rt.thruster_changes,
                live_trace(est_rt, live, est_work),
                est_work,
                orbit_rt,
            )
        if sensor_every > 0 and completed <= full_steps and completed % sensor_every == 0:
            tick = completed // sensor_every
            index = prepare_history_row(tick, history_every, clean, reading, estimates)
            sample_sensors(
                y,
                jd_now,
                runtime,
                sensor_config,
                clean[index],
                reading[index],
                seed,
                tick,
                sensor_errors,
                ignore_thruster_force=True,
            )
            sample_wheel_speeds(orbit_rt.wheels, y, seed, tick, dt * sensor_every)
            orbit = orbit_tick(
                orbit_rt,
                y,
                jd_now,
                dt * sensor_every,
                reading[index],
                sensor_config,
                estimates[index],
            )
            est_idx = (
                adcs_sm_runtime.mode_default_estimator[active_adcs_mode]
                if adcs_sm_runtime.enabled
                else est_inherit
            )
            reset_est = (
                bool(adcs_sm_runtime.mode_reset_estimator[active_adcs_mode])
                if adcs_sm_runtime.enabled
                else False
            )
            kind = estimator_tick(
                est_idx,
                active_adcs_mode,
                reset_est,
                est_work,
                est_rt,
                live,
                y,
                jd_now,
                dt * sensor_every,
                runtime,
                sensor_config,
                reading[index],
                estimator_flags,
                estimates,
                tick,
                cov_start,
                orbit[0:3],
                orbit_record_width(orbit_rt),
                history_every,
                orbit_state=orbit,
                orbit_rt=orbit_rt,
            )
            if ctrl_rt.enabled:
                prev_ctrl_idx, ff_t, ff_q, ff_w, ref_t = step_ctrl(
                    y,
                    completed * dt,
                    jd_now,
                    dt * sensor_every,
                    True,
                    runtime,
                    sensor_config,
                    reading[index],
                    kind,
                    live.q,
                    live.w,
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
                    goal_state(y, orbit),
                    missing_goal_orbit(orbit_rt),
                    orbit_rt=orbit_rt,
                    est_work=est_work,
                    loaded_kind=loaded_estimator_kind(est_rt, est_work),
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
            if obc_every > 0 or adcs_sm_every > 0:
                sm_trace[rec_idx, 3] = enabled_bitmask(runtime.thruster_enabled)
            if ctrl_log_flags:
                if ctrl_log_flags & ctrl.GOAL:
                    cur_jd = (
                        initial_jd
                        + min(completed * dt, full_steps * dt + remainder) / SECONDS_PER_DAY
                    )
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
                if (
                    ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE
                ) and runtime.requested_wheel.size > 0:
                    cmd_wheel_log[rec_idx, :] = runtime.requested_wheel
                if (
                    ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE
                ) and runtime.requested_dipole.size > 0:
                    cmd_dipole_log[rec_idx, :] = runtime.requested_dipole
        elif completed == total_steps:
            output[-1] = y
            if obc_every > 0:
                sm_trace[-1, 0] = active_obc_mode
            if adcs_sm_every > 0:
                sm_trace[-1, 1] = active_adcs_mode
                sm_trace[-1, 2] = active_adcs_goal
            if obc_every > 0 or adcs_sm_every > 0:
                sm_trace[-1, 3] = enabled_bitmask(runtime.thruster_enabled)
            if ctrl_log_flags:
                if ctrl_log_flags & ctrl.GOAL:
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
                if ctrl_log_flags & ctrl.FEEDFORWARD_TORQUE:
                    ctrl_log[-1, 7:10] = last_ff_torque
                if ctrl_log_flags & ctrl.FEEDFORWARD_ATTITUDE:
                    ctrl_log[-1, 10:14] = last_ff_q
                if ctrl_log_flags & ctrl.FEEDFORWARD_RATE:
                    ctrl_log[-1, 14:17] = last_ff_w
                if ctrl_log_flags & ctrl.REFERENCE_TORQUE:
                    ctrl_log[-1, 17:20] = last_ref_torque
                if (
                    ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE
                ) and runtime.requested_wheel.size > 0:
                    cmd_wheel_log[-1, :] = runtime.requested_wheel
                if (
                    ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE
                ) and runtime.requested_dipole.size > 0:
                    cmd_dipole_log[-1, :] = runtime.requested_dipole
    sm_scalars[0] = active_obc_mode
    sm_scalars[1] = active_adcs_mode
    sm_scalars[2] = active_adcs_goal
    sm_scalars[3] = prev_ctrl_idx
    sm_scalars[4] = pending_cmd_mode
    sm_scalars[5] = pending_cmd_goal
    return y


def require_sgp4_orbit(runtime: RuntimeParameters, ignore_thruster_force: bool = False) -> None:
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
        hint = ", or set Solver(ignore_thruster_force=True) to apply thruster torque only"
    else:
        return
    raise ValueError(
        f"SGP4 includes its own WGS-72 J2-J4 gravity and B* drag; it cannot apply {dropped}{hint}"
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
        hint = ", or set Solver(ignore_thruster_force=True) to apply thruster torque only"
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
    model_satellite: Satellite | None = None,
    estimator_models=None,
    output_every: int = 1,
) -> tuple[np.ndarray, ...]:
    r"""Run an uncoupled orbital + attitude simulation in JIT chunks.

    At startup the OBC reads the subsystem prior before selecting the first
    ADCS mode. Later it reads the last sampled attitude and covariance.
    Rate error uses the actual body rate. The active mode sets the sensor
    masks and selects its estimator, inheriting the subsystem estimator when
    unspecified. The estimator carries or resets its state on entry, then
    updates before feedback, including on ticks omitted from the results.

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
    :param model_satellite: Hardware assumed by the controller.
    :param estimator_models: Resolved pairs of estimator and assumed hardware,
        including each mode. A None model uses the plant.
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
    check_integration_state(y, runtime.radius)
    sgp4_residual_s = 0.0
    if sgp4_record is None:
        require_two_body_orbit(runtime, ignore_thruster_force)
        sgp4_record = np.empty(0, dtype=np.float64)
    else:
        require_sgp4_orbit(runtime, ignore_thruster_force)
        sgp4_record = np.ascontiguousarray(sgp4_record, dtype=np.float64)
        jd, sgp4_residual_s = start_epoch(state.orbit)
        code, y[layout.POSITION], y[layout.VELOCITY] = sgp4_gcrf_tsince(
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
        _set_orbit_reference(
            y,
            state.orbit.julian_date,
            reference_mode,
            runtime,
            sgp4_record,
            state.orbit.julian_date,
            sgp4_residual_s,
        )
    output[0] = y
    sensor_config = prepare_sensors(satellite.adcs.sensors if sensor_every else [], environment)
    sensor_errors = prepare_sensor_errors(
        satellite.adcs.sensors if sensor_every else [], dt * sensor_every, environment
    )
    width = max(1, int(np.sum(sensor_config[-2])))
    history_every = history_stride(sensor_every, output_every)
    sensor_rows = history_rows(full_steps, sensor_every, history_every)
    clean = np.full((sensor_rows, width), np.nan)
    reading = np.full_like(clean, np.nan)
    orbit_rt = prepare_orbit_runtime(
        getattr(satellite.adcs, "orbit_estimator", None),
        getattr(satellite.adcs, "use_estimated_orbit", True),
        (model_satellite if model_satellite is not None else satellite).adcs.sensors,
        satellite,
        model_satellite,
    )
    wheel_torque_limits = max_torque_limits(satellite.adcs.reaction_wheels)
    bus_inertia = (
        np.linalg.inv(runtime.inverse_bus_inertia)
        if runtime.wheel_axes.shape[0] > 0
        else runtime.inertia
    )
    (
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
        est_rt,
        est_inherit,
        est_table,
        runtime,
    ) = prepare_control_loop(
        satellite,
        runtime,
        wheel_torque_limits,
        bus_inertia,
        sensor_config,
        environment,
        model_satellite,
        estimator_models,
    )
    stages = _stage_runtime(runtime)
    live = est_table.allocate_live(runtime.wheel_commands.size)
    est_work = new_estimator_work(getattr(satellite, "obc", None))
    cov_start, estimates = allocate_estimates(
        sensor_rows,
        est_table,
        sensor_config,
        estimator_flags,
        orbit_record_width(orbit_rt),
    )
    has_estimates = estimates.shape[1] > 0
    ctrl_work = init_controller_work(ctrl_rt)
    obc_work = init_obc_work(obc_runtime)
    adcs_work = init_adcs_work(adcs_sm_runtime)
    sm_trace = np.full((elapsed.size, 4), -1, dtype=np.int64)
    ctrl_log = (
        np.full((elapsed.size, 20), np.nan, dtype=np.float64)
        if (ctrl_log_flags & ctrl.FIXED)
        else np.empty((0, 0), dtype=np.float64)
    )
    cmd_wheel_log = (
        np.full((elapsed.size, runtime.wheel_commands.size), np.nan, dtype=np.float64)
        if (ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE)
        else np.empty((0, 0), dtype=np.float64)
    )
    cmd_dipole_log = (
        np.full((elapsed.size, runtime.dipole_commands.size), np.nan, dtype=np.float64)
        if (ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE)
        else np.empty((0, 0), dtype=np.float64)
    )
    has_sm = obc_every > 0 or adcs_sm_every > 0
    sm_scalars = np.zeros(6, dtype=np.int64)
    last_ff_torque = np.full(3, np.nan, dtype=np.float64)
    last_ff_q = np.full(4, np.nan, dtype=np.float64)
    last_ff_w = np.full(3, np.nan, dtype=np.float64)
    last_ref_torque = np.full(3, np.nan, dtype=np.float64)

    def _init_step0() -> None:
        active_obc_mode = int(obc_work[0])
        active_adcs_mode = int(adcs_work[0])
        active_adcs_goal = int(adcs_work[1])
        pending_cmd_mode = -1
        pending_cmd_goal = -1
        initial_jd = state.orbit.julian_date
        if obc_every > 0 or adcs_sm_every > 0:
            _init_uncoupled_step0(
                y,
                initial_jd,
                dt,
                runtime,
                0,
                sensor_config,
                clean,
                reading,
                seed,
                est_rt,
                est_inherit,
                est_work,
                live,
                cov_start,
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
                0,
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
                sensor_errors,
                orbit_rt,
            )
            active_obc_mode = int(sm_scalars[0])
            active_adcs_mode = int(sm_scalars[1])
            active_adcs_goal = int(sm_scalars[2])
            pending_cmd_mode = int(sm_scalars[4])
            pending_cmd_goal = int(sm_scalars[5])
        else:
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
        prev_ctrl_idx = -1
        if sensor_every:
            sample_sensors_py(
                y,
                initial_jd,
                runtime,
                sensor_config,
                clean[0],
                reading[0],
                seed,
                0,
                sensor_errors,
                ignore_thruster_force=True,
            )
            sample_wheel_speeds(orbit_rt.wheels, y, seed, 0, 0.0)
            orbit = orbit_tick_py(
                orbit_rt, y, initial_jd, 0.0, reading[0], sensor_config, estimates[0]
            )
            est_idx = (
                int(adcs_sm_runtime.mode_default_estimator[active_adcs_mode])
                if adcs_sm_runtime.enabled
                else est_inherit
            )
            kind = estimator_tick_py(
                est_idx,
                active_adcs_mode,
                True,
                est_work,
                est_rt,
                live,
                y,
                initial_jd,
                0.0,
                runtime,
                sensor_config,
                reading[0],
                estimator_flags,
                estimates,
                0,
                cov_start,
                orbit[0:3],
                int(orbit_record_width(orbit_rt)),
                orbit_state=orbit,
                orbit_rt=orbit_rt,
            )
            if ctrl_rt.enabled:
                prev_ctrl_idx, ff_t, ff_q, ff_w, ref_t = step_ctrl_py(
                    y,
                    0.0,
                    initial_jd,
                    dt * sensor_every,
                    True,
                    runtime,
                    sensor_config,
                    reading[0],
                    kind,
                    live.q,
                    live.w,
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
                    orbit_missing=bool(missing_goal_orbit(orbit_rt)),
                    orbit_rt=orbit_rt,
                    est_work=est_work,
                    loaded_kind=int(loaded_estimator_kind(est_rt, est_work)),
                )
                last_ff_torque[:] = ff_t
                last_ff_q[:] = ff_q
                last_ff_w[:] = ff_w
                last_ref_torque[:] = ref_t
        if ctrl_log_flags:
            record_control_row_py(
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

    _init_step0()
    initial_jd = state.orbit.julian_date
    use_sgp4 = sgp4_record.size > 0
    need_ctrl_log = bool(obc_every > 0 or adcs_sm_every > 0 or ctrl_log_flags)
    orbit_width = int(orbit_record_width(orbit_rt)) if has_estimates else 0
    final_completed = full_steps + int(remainder > 0.0)
    dyn_chunk = (
        (_sgp4_ref_att_chunk if reference_mode >= 0 else _sgp4_rk4_att_chunk)
        if use_sgp4
        else (_kepler_ref_att_chunk if reference_mode >= 0 else _kepler_rk4_att_chunk)
    )

    def _next_boundary(row_start: int, limit_end: int) -> int:
        nxt = limit_end
        if row_start < full_steps:
            for stride in (sensor_every, obc_every, adcs_sm_every):
                if stride > 0:
                    cand = ((row_start // stride) + 1) * stride
                    if cand <= full_steps and cand < nxt:
                        nxt = cand
        if need_ctrl_log:
            cand = ((row_start // record_every) + 1) * record_every
            nxt = min(nxt, cand)
        return nxt

    bar = None
    if progress and total_steps:
        from tqdm import tqdm

        bar = tqdm(total=total_steps, desc="Running Python (Numba)", unit="step")
    try:
        row = 0
        while row < total_steps:
            cap = min(total_steps, row + (progress_chunk_steps if progress else SIGNAL_CHUNK_STEPS))
            nxt = (
                _next_boundary(row, cap)
                if (sensor_every > 0 or obc_every > 0 or adcs_sm_every > 0 or need_ctrl_log)
                else cap
            )
            count = nxt - row
            y = dyn_chunk(
                y,
                initial_jd,
                dt,
                full_steps,
                remainder,
                runtime,
                stages,
                output,
                row,
                count,
                record_every,
                seed,
                reference_mode,
                sgp4_record,
                sgp4_residual_s,
            )
            completed = nxt
            on_obc = obc_every > 0 and completed <= full_steps and completed % obc_every == 0
            on_adcs = (
                adcs_sm_every > 0 and completed <= full_steps and completed % adcs_sm_every == 0
            )
            on_sensor = (
                sensor_every > 0 and completed <= full_steps and completed % sensor_every == 0
            )
            jd_now = initial_jd + completed * dt / SECONDS_PER_DAY
            if on_obc or on_adcs:
                loaded = int(est_work[0])
                loaded_k = int(est_rt.kinds[loaded]) if loaded >= 0 else 0
                (
                    sm_scalars[0],
                    sm_scalars[1],
                    sm_scalars[2],
                    sm_scalars[4],
                    sm_scalars[5],
                ) = step_obc_and_sm_py(
                    y,
                    completed * dt,
                    jd_now,
                    dt * obc_every,
                    on_obc,
                    on_adcs,
                    runtime,
                    sensor_config,
                    adcs_sm_runtime,
                    obc_runtime,
                    obc_work,
                    adcs_work,
                    loaded_k,
                    live.q,
                    live.w,
                    int(sm_scalars[0]),
                    int(sm_scalars[1]),
                    int(sm_scalars[2]),
                    int(sm_scalars[4]),
                    int(sm_scalars[5]),
                    rw_enabled,
                    mtq_enabled,
                    base_wheel_max,
                    base_mtq_max,
                    ctrl_rt,
                    est_rt.thruster_changes,
                    float(live_trace(est_rt, live, est_work))
                    if (on_obc and np.any(est_rt.kinds))
                    else -1.0,
                    est_work,
                    orbit_rt,
                )
            if on_sensor:
                tick = completed // sensor_every
                index = int(prepare_history_row(tick, history_every, clean, reading, estimates))
                sample_sensors_py(
                    y,
                    jd_now,
                    runtime,
                    sensor_config,
                    clean[index],
                    reading[index],
                    seed,
                    tick,
                    sensor_errors,
                    ignore_thruster_force=True,
                )
                sample_wheel_speeds(orbit_rt.wheels, y, seed, tick, dt * sensor_every)
                orbit = orbit_tick_py(
                    orbit_rt,
                    y,
                    jd_now,
                    dt * sensor_every,
                    reading[index],
                    sensor_config,
                    estimates[index],
                )
                mode = int(sm_scalars[1])
                est_idx = (
                    int(adcs_sm_runtime.mode_default_estimator[mode])
                    if adcs_sm_runtime.enabled
                    else est_inherit
                )
                reset_est = (
                    bool(adcs_sm_runtime.mode_reset_estimator[mode])
                    if adcs_sm_runtime.enabled
                    else False
                )
                kind = estimator_tick_py(
                    est_idx,
                    mode,
                    reset_est,
                    est_work,
                    est_rt,
                    live,
                    y,
                    jd_now,
                    dt * sensor_every,
                    runtime,
                    sensor_config,
                    reading[index],
                    estimator_flags,
                    estimates,
                    tick,
                    cov_start,
                    orbit[0:3],
                    orbit_width,
                    history_every,
                    orbit_state=orbit,
                    orbit_rt=orbit_rt,
                )
                if ctrl_rt.enabled:
                    sm_scalars[3], ff_t, ff_q, ff_w, ref_t = step_ctrl_py(
                        y,
                        completed * dt,
                        jd_now,
                        dt * sensor_every,
                        True,
                        runtime,
                        sensor_config,
                        reading[index],
                        kind,
                        live.q,
                        live.w,
                        ctrl_rt,
                        adcs_sm_runtime,
                        ctrl_work,
                        default_ctrl_idx,
                        int(sm_scalars[3]),
                        int(sm_scalars[1]),
                        int(sm_scalars[2]),
                        last_ff_torque,
                        last_ff_q,
                        last_ff_w,
                        last_ref_torque,
                        goal_y=goal_state(y, orbit),
                        orbit_missing=bool(missing_goal_orbit(orbit_rt)),
                        orbit_rt=orbit_rt,
                        est_work=est_work,
                        loaded_kind=int(loaded_estimator_kind(est_rt, est_work)),
                    )
                    last_ff_torque[:] = ff_t
                    last_ff_q[:] = ff_q
                    last_ff_w[:] = ff_w
                    last_ref_torque[:] = ref_t
            if need_ctrl_log:
                if completed % record_every == 0:
                    rec_idx = completed // record_every
                    rec_jd = (
                        initial_jd
                        + min(completed * dt, full_steps * dt + remainder) / SECONDS_PER_DAY
                    )
                    record_control_row_py(
                        rec_idx,
                        y,
                        rec_jd,
                        runtime,
                        adcs_sm_runtime,
                        obc_every,
                        adcs_sm_every,
                        int(sm_scalars[0]),
                        int(sm_scalars[1]),
                        int(sm_scalars[2]),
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
                elif completed == final_completed:
                    rec_jd = initial_jd + (full_steps * dt + remainder) / SECONDS_PER_DAY
                    record_control_row_py(
                        output.shape[0] - 1,
                        y,
                        rec_jd,
                        runtime,
                        adcs_sm_runtime,
                        obc_every,
                        adcs_sm_every,
                        int(sm_scalars[0]),
                        int(sm_scalars[1]),
                        int(sm_scalars[2]),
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
            if bar is not None:
                bar.update(count)
            row = completed
    finally:
        if bar is not None:
            bar.close()
    if ctrl_log_flags > 0:
        return (
            (
                elapsed,
                output,
                clean,
                reading,
                estimates,
                sm_trace,
                ctrl_log,
                cmd_wheel_log,
                cmd_dipole_log,
            )
            if has_estimates
            else (
                elapsed,
                output,
                clean,
                reading,
                sm_trace,
                ctrl_log,
                cmd_wheel_log,
                cmd_dipole_log,
            )
            if sensor_every
            else (elapsed, output, sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log)
        )
    if has_sm:
        return (
            (elapsed, output, clean, reading, estimates, sm_trace)
            if has_estimates
            else (elapsed, output, clean, reading, sm_trace)
            if sensor_every
            else (elapsed, output, sm_trace)
        )
    return (
        (elapsed, output, clean, reading, estimates)
        if has_estimates
        else (elapsed, output, clean, reading)
        if sensor_every
        else (elapsed, output)
    )
