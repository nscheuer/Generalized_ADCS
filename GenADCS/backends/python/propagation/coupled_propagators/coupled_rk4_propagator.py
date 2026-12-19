"""Fixed-step RK4 integration of the prepared coupled dynamics."""

import numpy as np
from numba import njit
from typing import Any, NamedTuple, cast

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.wheel_speed import sample_wheel_speeds
from GenADCS.backends.python.config.dynamics_config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators.reaction_wheel import (
    max_torque_limits,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import ControllerRuntime
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    live_trace,
    loaded_estimator_kind,
    new_estimator_work,
    switch_estimator,
    EST_NONE,
    EstimatorLive,
    EstimatorRuntime,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.base import (
    ORBIT_NONE,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    OrbitRuntime,
    goal_state,
    missing_goal_orbit,
    orbit_record_width,
    orbit_tick,
    prepare_orbit_runtime,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    SensorConfig,
    SensorErrors,
    prepare_sensor_errors,
    prepare_sensors,
    sample_sensors,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import ADCSSMRuntime
from GenADCS.backends.python.hardware.OBC_subsystem.runtime import OBCRuntime
from GenADCS.backends.python.hardware.satellite import Satellite
from GenADCS.backends.python.helpers.math.time._time_grid import recorded_elapsed, split_duration
from GenADCS.backends.python.propagation._control_loop import (
    allocate_control_logs,
    init_control_loop_state,
    model_bus_inertia,
    prepare_control_loop,
    record_control_row,
    step_ctrl,
    step_obc_and_sm,
)
from GenADCS.backends.python.propagation._sensor_history import (
    history_rows,
    history_stride,
    prepare_history_row,
)
from GenADCS.backends.python.state import State

# Keep the runtime types importable here for cached Numba signatures.
from ._coupled_dynamics import (
    SECONDS_PER_DAY,
    SIGNAL_CHUNK_STEPS,
    RuntimeParameters as _Runtime,
    _LocalStageRuntime as _LocalStageRuntime,
    _StageRuntime as _StageRuntime,
    _stage_runtime,
    check_integration_state,
    dynamics_only,
    derivative as _derivative,
    prepare_runtime as _prepare,
    project_wheel_momentum as _project_wheel_momentum,
    refresh_body_disturbances,
    rk4_with_wheel_events,
)
from ._estimator_tick import (  # noqa: F401  (re-exported for the other loops)
    allocate_estimates,
    estimator_tick,
)
from ._state_layout import pack_state, unpack_state


@njit(cache=True, nogil=True)
def _rk4_step(y: np.ndarray, epoch_jd: float, dt: float, p: _Runtime) -> np.ndarray:
    return rk4_with_wheel_events(y, epoch_jd, dt, p, _derivative)


@njit(cache=True, nogil=True)
def _rk4_advance_chunk(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    p: _Runtime,
    stages,
    output: np.ndarray,
    start: int,
    count: int,
    record_every: int,
    seed: int,
) -> np.ndarray:
    """Advance consecutive RK4 plant steps without touching optional ADCS/OBC kernels."""
    has_disturbances = p.disturbance_factors.shape[0] > 0
    total_steps = full_steps + int(remainder > 0.0)
    for row in range(start, start + count):
        elapsed_s = row * dt
        step_dt = remainder if row == full_steps else dt
        epoch_jd = initial_jd + elapsed_s / SECONDS_PER_DAY
        y = _rk4_step(y, epoch_jd, step_dt, stages)
        check_integration_state(y, p.radius)
        completed = row + 1
        if completed <= full_steps and has_disturbances:
            refresh_body_disturbances(p, seed, completed)
        if completed % record_every == 0:
            output[completed // record_every, :] = y
        elif completed == total_steps:
            output[-1, :] = y
    return y


def _next_tick_row(
    first_completed: int,
    last_completed: int,
    full_steps: int,
    obc_every: int,
    adcs_sm_every: int,
    sensor_every: int,
    record_every: int,
    has_control_logs: bool,
) -> int:
    """Return the first completed step in [first_completed, last_completed] that needs Python dispatch."""
    stop = last_completed
    if first_completed <= full_steps:
        for period in (obc_every, adcs_sm_every, sensor_every):
            if period > 0:
                rem = first_completed % period
                nxt = first_completed if rem == 0 else first_completed + (period - rem)
                if nxt <= full_steps and nxt < stop:
                    stop = nxt
    if has_control_logs and record_every > 0:
        rem = first_completed % record_every
        nxt = first_completed if rem == 0 else first_completed + (record_every - rem)
        if nxt < stop:
            stop = nxt
    return stop


def _integrate_chunk(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    p: _Runtime,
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
    ctrl_rt,
    adcs_sm_runtime: ADCSSMRuntime,
    obc_runtime,
    obc_work: np.ndarray,
    adcs_work: np.ndarray,
    ctrl_work: np.ndarray,
    default_ctrl_idx: int,
    obc_every: int,
    adcs_sm_every: int,
    rw_enabled: np.ndarray,
    mtq_enabled: np.ndarray,
    base_wheel_max: np.ndarray,
    base_mtq_max: np.ndarray,
    sm_scalars: np.ndarray,
    last_ff_torque: np.ndarray,
    last_ff_q: np.ndarray,
    last_ff_w: np.ndarray,
    last_ref_torque: np.ndarray,
    ctrl_log_flags: int,
    sm_trace: np.ndarray,
    ctrl_log: np.ndarray,
    cmd_wheel_log: np.ndarray,
    cmd_dipole_log: np.ndarray,
    sensor_errors: SensorErrors,
    orbit_rt: OrbitRuntime,
    history_every: int,
    stages,
) -> np.ndarray:
    """Advance RK4 steps using a single Python outer loop and independent compiled stage kernels."""
    # Modes may install a filter after the first tick. Keep their switch and
    # health bookkeeping, even when the initial mode uses truth.
    run_estimation = (
        orbit_rt.kind != ORBIT_NONE
        or obc_every > 0
        or adcs_sm_runtime.enabled
        or est_rt.thruster_changes.size > 0
        or bool(np.any(est_rt.kinds))
    )
    has_control_logs = obc_every > 0 or adcs_sm_every > 0 or ctrl_log_flags > 0
    total_steps = full_steps + int(remainder > 0.0)
    end = start + count
    row = start
    while row < end:
        stop_completed = _next_tick_row(
            row + 1, end, full_steps, obc_every, adcs_sm_every, sensor_every, record_every, has_control_logs
        )
        advance_count = stop_completed - row
        y = _rk4_advance_chunk(
            y,
            initial_jd,
            dt,
            full_steps,
            remainder,
            p,
            stages,
            output,
            row,
            advance_count,
            record_every,
            seed,
        )
        completed = stop_completed
        row = stop_completed
        goal_y = y
        on_obc = obc_every > 0 and completed <= full_steps and completed % obc_every == 0
        on_adcs = (
            adcs_sm_every > 0 and completed <= full_steps and completed % adcs_sm_every == 0
        )
        on_sensor = (
            sensor_every > 0 and completed <= full_steps and completed % sensor_every == 0
        )
        dt_ctrl = dt * sensor_every if sensor_every > 0 else dt
        dt_obc = dt * obc_every if obc_every > 0 else dt
        jd_now = initial_jd + completed * dt / SECONDS_PER_DAY
        # As in the C++ and Rust loops: the OBC and ADCS state machines step
        # first (the OBC sees the previous tick's estimate), then the sensors
        # are sampled, the estimator of the active mode is switched in and
        # updated, and the controller runs on that estimate.
        if on_obc or on_adcs:
            loaded = est_work[0]
            kind = est_rt.kinds[loaded] if loaded >= 0 else 0
            (
                sm_scalars[1],
                sm_scalars[2],
                sm_scalars[3],
                sm_scalars[4],
                sm_scalars[5],
            ) = step_obc_and_sm(
                y,
                completed * dt,
                jd_now,
                dt_obc,
                on_obc,
                on_adcs,
                p,
                sensor_config,
                adcs_sm_runtime,
                obc_runtime,
                obc_work,
                adcs_work,
                kind,
                live.q,
                live.w,
                int(sm_scalars[1]),
                int(sm_scalars[2]),
                int(sm_scalars[3]),
                int(sm_scalars[4]),
                int(sm_scalars[5]),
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
        if on_sensor:
            tick = completed // sensor_every
            index = prepare_history_row(tick, history_every, clean, reading, estimates)
            sample_sensors(
                y,
                jd_now,
                p,
                sensor_config,
                clean[index],
                reading[index],
                seed,
                tick,
                sensor_errors,
            )
            sample_wheel_speeds(orbit_rt.wheels, y, seed, tick, dt * sensor_every)
            kind = EST_NONE
            if run_estimation:
                orbit = orbit_tick(
                    orbit_rt,
                    y,
                    jd_now,
                    dt * sensor_every,
                    reading[index],
                    sensor_config,
                    estimates[index],
                )
                goal_y = goal_state(y, orbit)
                mode = int(sm_scalars[2])
                est_idx = (
                    adcs_sm_runtime.mode_default_estimator[mode]
                    if adcs_sm_runtime.enabled
                    else est_inherit
                )
                reset_est = (
                    bool(adcs_sm_runtime.mode_reset_estimator[mode])
                    if adcs_sm_runtime.enabled
                    else False
                )
                kind = estimator_tick(
                    est_idx,
                    mode,
                    reset_est,
                    est_work,
                    est_rt,
                    live,
                    y,
                    jd_now,
                    dt * sensor_every,
                    p,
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
                (
                    sm_scalars[0],
                    ff_t,
                    ff_q,
                    ff_w,
                    ref_t,
                ) = step_ctrl(
                    y,
                    completed * dt,
                    jd_now,
                    dt_ctrl,
                    True,
                    p,
                    sensor_config,
                    reading[index],
                    kind,
                    live.q,
                    live.w,
                    ctrl_rt,
                    adcs_sm_runtime,
                    ctrl_work,
                    default_ctrl_idx,
                    int(sm_scalars[0]),
                    int(sm_scalars[2]),
                    int(sm_scalars[3]),
                    last_ff_torque,
                    last_ff_q,
                    last_ff_w,
                    last_ref_torque,
                    goal_y,
                    missing_goal_orbit(orbit_rt),
                    orbit_rt=orbit_rt,
                    est_work=est_work,
                    loaded_kind=loaded_estimator_kind(est_rt, est_work),
                )
                last_ff_torque[:] = ff_t
                last_ff_q[:] = ff_q
                last_ff_w[:] = ff_w
                last_ref_torque[:] = ref_t
        if has_control_logs:
            if completed % record_every == 0:
                rec_idx = completed // record_every
                record_control_row(
                    rec_idx,
                    y,
                    initial_jd + min(completed * dt, full_steps * dt + remainder) / SECONDS_PER_DAY,
                    p,
                    adcs_sm_runtime,
                    obc_every,
                    adcs_sm_every,
                    int(sm_scalars[1]),
                    int(sm_scalars[2]),
                    int(sm_scalars[3]),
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
            elif completed == total_steps:
                record_control_row(
                    output.shape[0] - 1,
                    y,
                    initial_jd + (full_steps * dt + remainder) / SECONDS_PER_DAY,
                    p,
                    adcs_sm_runtime,
                    obc_every,
                    adcs_sm_every,
                    int(sm_scalars[1]),
                    int(sm_scalars[2]),
                    int(sm_scalars[3]),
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
    return y


@njit(cache=True, nogil=True)
def _integrate_chunk_compiled(
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    p: _Runtime,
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
    ctrl_rt,
    adcs_sm_runtime: ADCSSMRuntime,
    obc_runtime,
    obc_work: np.ndarray,
    adcs_work: np.ndarray,
    ctrl_work: np.ndarray,
    default_ctrl_idx: int,
    obc_every: int,
    adcs_sm_every: int,
    rw_enabled: np.ndarray,
    mtq_enabled: np.ndarray,
    base_wheel_max: np.ndarray,
    base_mtq_max: np.ndarray,
    sm_scalars: np.ndarray,
    last_ff_torque: np.ndarray,
    last_ff_q: np.ndarray,
    last_ff_w: np.ndarray,
    last_ref_torque: np.ndarray,
    ctrl_log_flags: int,
    sm_trace: np.ndarray,
    ctrl_log: np.ndarray,
    cmd_wheel_log: np.ndarray,
    cmd_dipole_log: np.ndarray,
    sensor_errors: SensorErrors,
    orbit_rt: OrbitRuntime,
    history_every: int,
    stages,
) -> np.ndarray:
    """Advance consecutive RK4 steps without returning to Python between them."""
    # Modes may install a filter after the first tick. Keep their switch and
    # health bookkeeping, even when the initial mode uses truth.
    run_estimation = (
        orbit_rt.kind != ORBIT_NONE
        or obc_every > 0
        or adcs_sm_runtime.enabled
        or est_rt.thruster_changes.size > 0
        or np.any(est_rt.kinds)
    )
    for row in range(start, start + count):
        elapsed_s = row * dt
        step_dt = remainder if row == full_steps else dt
        epoch_jd = initial_jd + elapsed_s / SECONDS_PER_DAY
        y = _rk4_step(y, epoch_jd, step_dt, stages)
        check_integration_state(y, p.radius)
        goal_y = y
        completed = row + 1
        # The endpoint sensor and the next step share the new plant draw.
        if completed <= full_steps and p.disturbance_factors.shape[0]:
            refresh_body_disturbances(p, seed, completed)
        on_obc = obc_every > 0 and completed <= full_steps and completed % obc_every == 0
        on_adcs = (
            adcs_sm_every > 0 and completed <= full_steps and completed % adcs_sm_every == 0
        )
        on_sensor = (
            sensor_every > 0 and completed <= full_steps and completed % sensor_every == 0
        )
        dt_ctrl = dt * sensor_every if sensor_every > 0 else dt
        dt_obc = dt * obc_every if obc_every > 0 else dt
        jd_now = initial_jd + completed * dt / SECONDS_PER_DAY
        # As in the C++ and Rust loops: the OBC and ADCS state machines step
        # first (the OBC sees the previous tick's estimate), then the sensors
        # are sampled, the estimator of the active mode is switched in and
        # updated, and the controller runs on that estimate.
        if on_obc or on_adcs:
            loaded = est_work[0]
            kind = est_rt.kinds[loaded] if loaded >= 0 else 0
            (
                sm_scalars[1],
                sm_scalars[2],
                sm_scalars[3],
                sm_scalars[4],
                sm_scalars[5],
            ) = step_obc_and_sm(
                y,
                completed * dt,
                jd_now,
                dt_obc,
                on_obc,
                on_adcs,
                p,
                sensor_config,
                adcs_sm_runtime,
                obc_runtime,
                obc_work,
                adcs_work,
                kind,
                live.q,
                live.w,
                int(sm_scalars[1]),
                int(sm_scalars[2]),
                int(sm_scalars[3]),
                int(sm_scalars[4]),
                int(sm_scalars[5]),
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
        if on_sensor:
            tick = completed // sensor_every
            index = prepare_history_row(tick, history_every, clean, reading, estimates)
            sample_sensors(
                y,
                jd_now,
                p,
                sensor_config,
                clean[index],
                reading[index],
                seed,
                tick,
                sensor_errors,
            )
            sample_wheel_speeds(orbit_rt.wheels, y, seed, tick, dt * sensor_every)
            kind = EST_NONE
            if run_estimation:
                orbit = orbit_tick(
                    orbit_rt,
                    y,
                    jd_now,
                    dt * sensor_every,
                    reading[index],
                    sensor_config,
                    estimates[index],
                )
                goal_y = goal_state(y, orbit)
                mode = int(sm_scalars[2])
                est_idx = (
                    adcs_sm_runtime.mode_default_estimator[mode]
                    if adcs_sm_runtime.enabled
                    else est_inherit
                )
                reset_est = (
                    bool(adcs_sm_runtime.mode_reset_estimator[mode])
                    if adcs_sm_runtime.enabled
                    else False
                )
                kind = estimator_tick(
                    est_idx,
                    mode,
                    reset_est,
                    est_work,
                    est_rt,
                    live,
                    y,
                    jd_now,
                    dt * sensor_every,
                    p,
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
                (
                    sm_scalars[0],
                    ff_t,
                    ff_q,
                    ff_w,
                    ref_t,
                ) = step_ctrl(
                    y,
                    completed * dt,
                    jd_now,
                    dt_ctrl,
                    True,
                    p,
                    sensor_config,
                    reading[index],
                    kind,
                    live.q,
                    live.w,
                    ctrl_rt,
                    adcs_sm_runtime,
                    ctrl_work,
                    default_ctrl_idx,
                    int(sm_scalars[0]),
                    int(sm_scalars[2]),
                    int(sm_scalars[3]),
                    last_ff_torque,
                    last_ff_q,
                    last_ff_w,
                    last_ref_torque,
                    goal_y,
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
            output[rec_idx, :] = y
            if obc_every > 0 or adcs_sm_every > 0 or ctrl_log_flags:
                record_control_row(
                    rec_idx,
                    y,
                    initial_jd + min(completed * dt, full_steps * dt + remainder) / SECONDS_PER_DAY,
                    p,
                    adcs_sm_runtime,
                    obc_every,
                    adcs_sm_every,
                    int(sm_scalars[1]),
                    int(sm_scalars[2]),
                    int(sm_scalars[3]),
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
        elif completed == full_steps + int(remainder > 0.0):
            output[-1, :] = y
            if obc_every > 0 or adcs_sm_every > 0 or ctrl_log_flags:
                record_control_row(
                    output.shape[0] - 1,
                    y,
                    initial_jd + (full_steps * dt + remainder) / SECONDS_PER_DAY,
                    p,
                    adcs_sm_runtime,
                    obc_every,
                    adcs_sm_every,
                    int(sm_scalars[1]),
                    int(sm_scalars[2]),
                    int(sm_scalars[3]),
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
    return y


def sensor_workspace(
    satellite: Satellite,
    environment: Environment,
    dt: float,
    sensor_every: int,
    output_every: int,
    full_steps: int,
) -> tuple[SensorConfig, SensorErrors, int, np.ndarray, np.ndarray]:
    """Prepared sensors and their clean and noisy history rows (NaN until sampled)."""
    sensor_config = prepare_sensors(satellite.adcs.sensors if sensor_every else [], environment)
    sensor_errors = prepare_sensor_errors(
        satellite.adcs.sensors if sensor_every else [], dt * sensor_every, environment
    )
    width = max(1, int(np.sum(sensor_config[-2])))
    history_every = history_stride(sensor_every, output_every)
    sensor_rows = history_rows(full_steps, sensor_every, history_every)
    clean = np.full((sensor_rows, width), np.nan)
    reading = np.full_like(clean, np.nan)
    return sensor_config, sensor_errors, history_every, clean, reading


class ControlLoop(NamedTuple):
    """Prepared control loop: runtime, controllers, estimators and their work."""

    runtime: _Runtime
    ctrl_rt: ControllerRuntime
    adcs_sm_runtime: ADCSSMRuntime
    obc_runtime: OBCRuntime
    default_ctrl_idx: int
    obc_every: int
    adcs_sm_every: int
    rw_enabled: np.ndarray
    mtq_enabled: np.ndarray
    base_wheel_max: np.ndarray
    base_mtq_max: np.ndarray
    est_rt: EstimatorRuntime
    est_inherit: int
    live: EstimatorLive
    orbit_rt: OrbitRuntime
    cov_start: int
    estimates: np.ndarray
    est_work: np.ndarray
    obc_work: np.ndarray
    adcs_work: np.ndarray
    ctrl_work: np.ndarray
    active_adcs_mode: int
    sm_scalars: np.ndarray


def prepare_loop(
    satellite: Satellite,
    runtime: _Runtime,
    environment: Environment,
    sensor_config: SensorConfig,
    sensor_every: int,
    sensor_rows: int,
    y: np.ndarray,
    initial_jd: float,
    dt: float,
    estimator_flags: int,
    model_satellite: Satellite | None,
    estimator_models: Any,
    check_sensors: bool,
) -> ControlLoop:
    """Prepare the controllers, estimators and state machines and step them at t = 0.

    ``check_sensors`` rejects a controller without sensor sampling.
    """
    wheel_torque_limits = max_torque_limits(satellite.adcs.reaction_wheels)
    bus_inertia = model_bus_inertia(runtime)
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
    if check_sensors and ctrl_rt.enabled and sensor_every == 0:
        raise ValueError("ADCS controller requires sensor sampling (set adcs.N >= 1)")
    live = est_table.allocate_live(runtime.wheel_commands.size)
    orbit_rt = prepare_orbit_runtime(
        getattr(satellite.adcs, "orbit_estimator", None),
        getattr(satellite.adcs, "use_estimated_orbit", True),
        (model_satellite if model_satellite is not None else satellite).adcs.sensors,
        satellite,
        model_satellite,
    )
    cov_start, estimates = allocate_estimates(
        sensor_rows,
        est_table,
        sensor_config,
        estimator_flags,
        orbit_record_width(orbit_rt),
    )
    # [loaded estimator table row, ADCS mode of the last switch]: a mode
    # change switches the estimator exactly once.
    est_work = new_estimator_work(getattr(satellite, "obc", None))
    (
        obc_work,
        adcs_work,
        ctrl_work,
        active_obc_mode,
        active_adcs_mode,
        active_adcs_goal,
        pending_cmd_mode,
        pending_cmd_goal,
    ) = init_control_loop_state(
        y,
        initial_jd,
        dt,
        runtime,
        sensor_config,
        ctrl_rt,
        adcs_sm_runtime,
        obc_runtime,
        obc_every,
        adcs_sm_every,
        rw_enabled,
        mtq_enabled,
        base_wheel_max,
        base_mtq_max,
        est_rt,
        est_inherit,
        orbit_rt,
    )
    sm_scalars = np.array(
        [
            -1,
            active_obc_mode,
            active_adcs_mode,
            active_adcs_goal,
            pending_cmd_mode,
            pending_cmd_goal,
        ],
        dtype=np.int64,
    )
    return ControlLoop(
        runtime,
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
        live,
        orbit_rt,
        cov_start,
        estimates,
        est_work,
        obc_work,
        adcs_work,
        ctrl_work,
        active_adcs_mode,
        sm_scalars,
    )


def new_feedforward() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Last feedforward torque, quaternion, rate and reference torque (NaN until set)."""
    return (
        np.full(3, np.nan, dtype=np.float64),
        np.full(4, np.nan, dtype=np.float64),
        np.full(3, np.nan, dtype=np.float64),
        np.full(3, np.nan, dtype=np.float64),
    )


def initial_tick(
    y: np.ndarray,
    initial_jd: float,
    dt_ctrl: float,
    runtime: _Runtime,
    sensor_config: SensorConfig,
    sensor_errors: SensorErrors,
    clean: np.ndarray,
    reading: np.ndarray,
    seed: int,
    orbit_rt: OrbitRuntime,
    estimates: np.ndarray,
    estimator_flags: int,
    cov_start: int,
    est_idx: int,
    mode: int,
    est_rt: EstimatorRuntime,
    est_work: np.ndarray,
    live: EstimatorLive,
    ctrl_rt: ControllerRuntime,
    adcs_sm_runtime: ADCSSMRuntime,
    ctrl_work: np.ndarray,
    default_ctrl_idx: int,
    sm_scalars: np.ndarray,
    feedforward: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Sample the sensors, update the estimator and run the controller at t = 0."""
    last_ff_torque, last_ff_q, last_ff_w, last_ref_torque = feedforward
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
    sample_wheel_speeds(orbit_rt.wheels, y, seed, 0, 0.0)
    orbit = orbit_tick(
        orbit_rt,
        y,
        initial_jd,
        0.0,
        reading[0],
        sensor_config,
        estimates[0],
    )
    kind = estimator_tick(
        est_idx,
        mode,
        False,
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
        (
            sm_scalars[0],
            ff_t,
            ff_q,
            ff_w,
            ref_t,
        ) = step_ctrl(
            y,
            0.0,
            initial_jd,
            dt_ctrl,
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
            int(sm_scalars[0]),
            int(sm_scalars[2]),
            int(sm_scalars[3]),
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


def run_outputs(
    times: np.ndarray,
    states: np.ndarray,
    sensor_every: int,
    est_rt: EstimatorRuntime,
    orbit_rt: OrbitRuntime,
    clean: np.ndarray,
    reading: np.ndarray,
    estimates: np.ndarray,
    has_sm: bool,
    sm_trace: np.ndarray,
    ctrl_log_flags: int,
    control_logs: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, ...]:
    """Times and states, then only the sensor, estimate, mode and control rows in use."""
    result = (
        (times, states, clean, reading, estimates)
        if np.any(est_rt.kinds != EST_NONE) or orbit_rt.kind
        else (times, states, clean, reading)
        if sensor_every
        else (times, states)
    )
    if has_sm:
        result = (*result, sm_trace)
    if ctrl_log_flags:
        result = (*result, *control_logs)
    return result


def _integrate_steps(
    y: np.ndarray,
    head: tuple[object, ...],
    tail: tuple[object, ...],
    step_count: int,
    progress: bool,
    progress_chunk_steps: int,
) -> None:
    """Run ``_integrate_chunk`` over all steps, in chunks Python can interrupt.

    ``head`` and ``tail`` are its arguments before and after ``start, count``,
    without the state, which each chunk returns for the next.
    """
    integrate = cast(Any, _integrate_chunk)
    if progress and step_count:
        from tqdm import tqdm

        from .._compile_progress import compile_progress_bar

        with compile_progress_bar():
            integrate(y, *head, 0, 0, *tail)
        with tqdm(total=step_count, desc="Running Python (Numba)", unit="step") as bar:
            for start in range(0, step_count, progress_chunk_steps):
                count = min(progress_chunk_steps, step_count - start)
                y = integrate(y, *head, start, count, *tail)
                bar.update(count)
    elif step_count:
        # Short chunks let Ctrl-C raise KeyboardInterrupt between them.
        for start in range(0, step_count, SIGNAL_CHUNK_STEPS):
            count = min(SIGNAL_CHUNK_STEPS, step_count - start)
            y = integrate(y, *head, start, count, *tail)


class CoupledRK4Propagator:
    r"""Fixed-step RK4 for Cartesian orbit and body-from-inertial quaternion.

    The state has quaternion, body rates, inertial position, velocity, and
    optional wheel momenta. Every contribution is reevaluated at each RK stage.

    :param dt: Integration time step in seconds.
    :type dt: float

    """

    def __init__(self, dt: float) -> None:
        self.dt = float(dt)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive seconds")
        self._runtime = None
        self._stages = None
        self._configuration = None

    def reset_runtime(self) -> None:
        """Rebuild numerical parameters on the next step after configuration edits."""
        self._runtime = None
        self._stages = None
        self._configuration = None

    def integrate(
        self,
        state: State,
        satellite: Satellite,
        environment: Environment,
        dynamics: DynamicsConfig,
        tf: float,
        progress: bool = False,
        progress_chunk_steps: int = 500,
        record_every: int = 1,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate dynamics only. Use simulate() for sensor and controller updates.

        Returns elapsed seconds and numeric states. The columns are quaternion
        (0:4), body rates (4:7), inertial position (7:10), inertial velocity
        (10:13) and wheel momenta (13:).
        """
        times, states = self._run(
            state,
            dynamics_only(satellite),
            environment,
            dynamics,
            tf,
            progress=progress,
            progress_chunk_steps=progress_chunk_steps,
            record_every=record_every,
            seed=seed,
        )
        return times, states

    def _run(
        self,
        state: State,
        satellite: Satellite,
        environment: Environment,
        dynamics: DynamicsConfig,
        tf: float,
        progress: bool = False,
        progress_chunk_steps: int = 500,
        record_every: int = 1,
        sensor_every: int = 0,
        seed: int = 0,
        estimator_flags: int = 0,
        ctrl_log_flags: int = 0,
        model_satellite: Satellite | None = None,
        estimator_models: object = None,
        output_every: int = 1,
    ) -> tuple[np.ndarray, ...]:
        """Run the whole simulation loop behind ``simulate()``.

        Returns times and states, then the recorded sensor, estimator, mode and
        control rows. ``model_satellite`` is the hardware the controllers assume and
        ``estimator_models`` one ``(estimator, model satellite or None)``
        pair per estimator (``None``: everything assumes ``satellite``).
        """
        tf = float(tf)
        if not np.isfinite(tf) or tf < 0.0:
            raise ValueError("tf must be finite and nonnegative seconds")
        if progress and (
            isinstance(progress_chunk_steps, bool)
            or progress_chunk_steps <= 0
        ):
            raise ValueError("progress_chunk_steps must be a positive integer")
        runtime = _prepare(satellite, environment, dynamics)
        y = pack_state(state, runtime.wheel_commands.size)
        if runtime.wheel_commands.size:
            _project_wheel_momentum(y, runtime)
        check_integration_state(y, runtime.radius)
        full_steps, remainder = split_duration(tf, self.dt)
        step_count = full_steps + int(remainder > 0.0)
        if (
            isinstance(record_every, bool)
            or record_every < 1
        ):
            raise ValueError("record_every must be a positive integer")
        elapsed = recorded_elapsed(step_count, record_every, self.dt, tf)
        output = np.empty((len(elapsed), y.size), dtype=np.float64)
        output[0, :] = y
        sensor_config, sensor_errors, history_every, clean, reading = sensor_workspace(
            satellite, environment, self.dt, sensor_every, output_every, full_steps
        )
        (
            runtime,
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
            live,
            orbit_rt,
            cov_start,
            estimates,
            est_work,
            obc_work,
            adcs_work,
            ctrl_work,
            active_adcs_mode,
            sm_scalars,
        ) = prepare_loop(
            satellite,
            runtime,
            environment,
            sensor_config,
            sensor_every,
            clean.shape[0],
            y,
            state.orbit.julian_date,
            self.dt,
            estimator_flags,
            model_satellite,
            estimator_models,
            check_sensors=False,
        )
        feedforward = new_feedforward()
        has_sm = obc_every > 0 or adcs_sm_every > 0
        logs = allocate_control_logs(
            len(elapsed),
            runtime.wheel_commands.size,
            runtime.dipole_commands.size,
            has_sm,
            ctrl_log_flags,
        )
        est_idx = (
            adcs_sm_runtime.mode_default_estimator[active_adcs_mode]
            if adcs_sm_runtime.enabled
            else est_inherit
        )
        # The estimator of the initial mode starts from its own prior.
        switch_estimator(est_idx, active_adcs_mode, True, est_work, est_rt, live)
        if runtime.disturbance_factors.shape[0]:
            refresh_body_disturbances(runtime, seed, 0)
        if sensor_every:
            initial_tick(
                y,
                state.orbit.julian_date,
                self.dt * sensor_every,
                runtime,
                sensor_config,
                sensor_errors,
                clean,
                reading,
                seed,
                orbit_rt,
                estimates,
                estimator_flags,
                cov_start,
                est_idx,
                active_adcs_mode,
                est_rt,
                est_work,
                live,
                ctrl_rt,
                adcs_sm_runtime,
                ctrl_work,
                default_ctrl_idx,
                sm_scalars,
                feedforward,
            )
        if obc_every > 0 or adcs_sm_every > 0 or ctrl_log_flags:
            record_control_row(
                0,
                y,
                state.orbit.julian_date,
                runtime,
                adcs_sm_runtime,
                obc_every,
                adcs_sm_every,
                int(sm_scalars[1]),
                int(sm_scalars[2]),
                int(sm_scalars[3]),
                ctrl_log_flags,
                *logs,
                *feedforward,
            )

        head = (state.orbit.julian_date, self.dt, full_steps, remainder, runtime, output)
        tail = (
            record_every,
            sensor_every,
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
            ctrl_rt,
            adcs_sm_runtime,
            obc_runtime,
            obc_work,
            adcs_work,
            ctrl_work,
            default_ctrl_idx,
            obc_every,
            adcs_sm_every,
            rw_enabled,
            mtq_enabled,
            base_wheel_max,
            base_mtq_max,
            sm_scalars,
            *feedforward,
            ctrl_log_flags,
            *logs,
            sensor_errors,
            orbit_rt,
            history_every,
            _stage_runtime(runtime),
        )
        _integrate_steps(y, head, tail, step_count, progress, progress_chunk_steps)
        return run_outputs(
            elapsed,
            output,
            sensor_every,
            est_rt,
            orbit_rt,
            clean,
            reading,
            estimates,
            has_sm,
            logs[0],
            ctrl_log_flags,
            logs[1:],
        )

    def step(
        self,
        state: State,
        satellite: Satellite,
        environment: Environment,
        dynamics: DynamicsConfig,
    ) -> State:
        # Keep the objects alive. Python can recycle an ID once its owner is released.
        cached = self._configuration
        if (
            cached is None
            or cached[0] is not satellite
            or cached[1] is not environment
            or cached[2] is not dynamics
        ):
            runtime = _prepare(satellite, environment, dynamics)
            self._stages = _stage_runtime(runtime)
            self._runtime = runtime
            self._configuration = (satellite, environment, dynamics)
        runtime = self._runtime
        if runtime is None or self._stages is None:
            raise RuntimeError("coupled runtime was not prepared")
        y = pack_state(state, runtime.wheel_commands.size)
        if runtime.wheel_commands.size:
            _project_wheel_momentum(y, runtime)
        # A single step holds the constant-torque and leak-force draw of
        # seed 0, step 0, like integrate() over one step.
        refresh_body_disturbances(runtime, 0, 0)
        result = _rk4_step(y, state.orbit.julian_date, self.dt, self._stages)
        return unpack_state(result, state, self.dt)
