"""Adaptive coupled Dormand-Prince 8(5,3) propagation in Numba.

The DOP853 method is from E. Hairer, S. P. Norsett and G. Wanner, "Solving
Ordinary Differential Equations I: Nonstiff Problems", 2nd rev. ed., Springer,
1993, doi:10.1007/978-3-540-78862-1. The coefficients are taken from SciPy
(see ``_dop853_coefficients``).
"""

import math
from typing import Any, NamedTuple, Self, cast

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import ControllerRuntime
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    OrbitRuntime,
    goal_state,
    missing_goal_orbit,
    orbit_record_width,
    orbit_tick,
    orbit_tick_py,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    EstimatorLive,
    EstimatorRuntime,
    live_trace,
    loaded_estimator_kind,
    switch_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    SensorConfig,
    SensorErrors,
    sample_sensors,
    sample_sensors_py,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.wheel_speed import sample_wheel_speeds
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import ADCSSMRuntime
from GenADCS.backends.python.hardware.OBC_subsystem.runtime import OBCRuntime
from GenADCS.backends.python.helpers.math.time._time_grid import (
    GRID_RTOL,
    split_duration,
    time_reached,
)
from GenADCS.backends.python.propagation._control_loop import (
    allocate_control_logs,
    record_control_row,
    record_control_row_py,
    step_ctrl,
    step_ctrl_py,
    step_obc_and_sm,
    step_obc_and_sm_py,
)
from GenADCS.backends.python.propagation._sensor_history import (
    prepare_history_row,
)
from GenADCS.backends.python.state import State
from GenADCS.backends.shared import _runtime_spec as layout
from GenADCS.backends.shared.simulationresult import control_log as ctrl

from ._coupled_dynamics import (
    SECONDS_PER_DAY,
    SIGNAL_CHUNK_STEPS,
    check_integration_state,
    dynamics_only,
    refresh_body_disturbances,
)
from ._coupled_dynamics import (
    RuntimeParameters as _Runtime,
)
from ._coupled_dynamics import (
    derivative as _derivative,
)
from ._coupled_dynamics import (
    prepare_runtime as _prepare,
)
from ._coupled_dynamics import (
    project_wheel_momentum as _project_wheel_momentum,
)
from ._dop853_coefficients import E3, E5, A, B, C
from ._dop853_dense_coefficients import A_EXTRA, C_EXTRA, D
from ._estimator_tick import estimator_tick, estimator_tick_py
from ._state_layout import pack_state, unpack_state
from .coupled_rk4_propagator import (
    _stage_runtime,  # pyright: ignore[reportPrivateUsage] -- shared with the RK4 propagator.
    initial_tick,
    new_feedforward,
    prepare_loop,
    run_outputs,
    sensor_workspace,
)

DEFAULT_SEED = 0
MAX_DOP853_TRIALS = 2_147_483_647


@njit(cache=True, nogil=True)
def _dop853_attempt(
    y: np.ndarray,
    f: np.ndarray,
    epoch_jd: float,
    h: float,
    p: _Runtime,
    rtol: float,
    atol: np.ndarray,
    stages: np.ndarray,
    candidate: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Write one trial into caller-owned scratch and return its derivative and error.

    Each stage needs only its predecessors' derivatives. Reuse the candidate
    vector for intermediate states, keeping the accepted state and derivative
    unchanged on rejection.
    """
    components = y.size
    stages[0, :] = f
    for stage in range(1, 12):
        candidate[:] = y
        for previous in range(stage):
            coefficient = h * A[stage, previous]
            if coefficient != 0.0:
                for component in range(components):
                    candidate[component] += coefficient * stages[previous, component]
        stages[stage, :] = _derivative(candidate, epoch_jd + C[stage] * h / SECONDS_PER_DAY, p)

    candidate[:] = y
    for stage in range(12):
        coefficient = h * B[stage]
        if coefficient != 0.0:
            for component in range(components):
                candidate[component] += coefficient * stages[stage, component]
    candidate[0:4] /= np.sqrt(np.dot(candidate[0:4], candidate[0:4]))
    if p.wheel_commands.size:
        _project_wheel_momentum(candidate, p)
    # Keep the derivative's own array so reusing the slab cannot change f.
    next_f = _derivative(candidate, epoch_jd + h / SECONDS_PER_DAY, p)
    stages[12, :] = next_f

    norm5_squared = 0.0
    norm3_squared = 0.0
    for component in range(components):
        scale = atol[component] + rtol * max(abs(y[component]), abs(candidate[component]))
        err5 = 0.0
        err3 = 0.0
        for stage in range(13):
            err5 += E5[stage] * stages[stage, component]
            err3 += E3[stage] * stages[stage, component]
        norm5_squared += (err5 / scale) ** 2
        norm3_squared += (err3 / scale) ** 2
    if norm5_squared == 0.0 and norm3_squared == 0.0:
        error_norm = 0.0
    else:
        error_norm = (
            abs(h) * norm5_squared / np.sqrt((norm5_squared + 0.01 * norm3_squared) * components)
        )
    return next_f, error_norm


@njit(cache=True, nogil=True)
def _dense_coefficients(
    y: np.ndarray,
    end: np.ndarray,
    jd: float,
    step: float,
    runtime: _Runtime,
    derivatives: np.ndarray,
    work: np.ndarray,
    coeff: np.ndarray,
) -> None:
    """Build the seventh-degree continuous extension once per sampled step.

    The three extra stages read the held inputs from the interval that just
    finished. Neither their slopes nor the interpolant advance the simulation.
    """
    for extra in range(3):
        work[:] = y
        for previous in range(13 + extra):
            weight = step * A_EXTRA[extra, previous]
            if weight != 0.0:
                for j in range(y.size):
                    work[j] += weight * derivatives[previous, j]
        derivatives[13 + extra, :] = _derivative(
            work, jd + C_EXTRA[extra] * step / SECONDS_PER_DAY, runtime
        )
    for j in range(y.size):
        delta = end[j] - y[j]
        coeff[0, j] = delta
        coeff[1, j] = step * derivatives[0, j] - delta
        coeff[2, j] = 2.0 * delta - step * (derivatives[0, j] + derivatives[12, j])
        for row in range(4):
            value = 0.0
            for k in range(16):
                value += D[row, k] * derivatives[k, j]
            coeff[3 + row, j] = step * value


@njit(cache=True, nogil=True)
def _dense_state(
    start: np.ndarray, x: float, coeff: np.ndarray, runtime: _Runtime, out: np.ndarray
) -> None:
    """Evaluate the alternating x, (1-x) polynomial into a separate result row."""
    for j in range(start.size):
        value = 0.0
        for k in range(6, -1, -1):
            value = (value + coeff[k, j]) * (x if k % 2 == 0 else 1.0 - x)
        out[j] = start[j] + value
    out[layout.QUATERNION] /= np.sqrt(np.dot(out[layout.QUATERNION], out[layout.QUATERNION]))
    if runtime.wheel_commands.size:
        _project_wheel_momentum(out, runtime)


@njit(cache=True, nogil=True)
def _wheel_saturation_step(
    y: np.ndarray,
    f: np.ndarray,
    epoch_jd: float,
    p: _Runtime,
    rtol: float,
    atol: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Treat a wheel reaching its momentum limit as an event.

    The held-wheel switch in ``_derivative`` is a discontinuity, so no step may
    straddle it. A wheel driven outward and within its error scale
    ``atol + rtol * limit`` of the limit is set onto the limit, its momentum
    goes to the body rate so ``J w + sum a h`` is unchanged, and ``f`` is
    recomputed so the next step starts with the wheel held. Otherwise the
    step is limited to end just short of the predicted crossing. Returns the
    derivative and that step limit (``inf`` if no wheel is near its limit).
    """
    changed = True
    while changed:
        changed = False
        for wheel in range(p.wheel_commands.size):
            limit = p.wheel_max_momentum[wheel]
            rate = f[layout.BASE_SIZE + wheel]
            gap = (
                limit - y[layout.BASE_SIZE + wheel]
                if rate > 0.0
                else limit + y[layout.BASE_SIZE + wheel]
            )
            if rate != 0.0 and 0.0 < gap <= atol[layout.BASE_SIZE + wheel] + rtol * limit:
                held = limit if rate > 0.0 else -limit
                moved = p.wheel_axes[wheel] * (y[layout.BASE_SIZE + wheel] - held)
                y[layout.RATES] += p.inverse_inertia @ moved
                y[layout.BASE_SIZE + wheel] = held
                changed = True
        if changed:
            f = _derivative(y, epoch_jd, p)
    step = np.inf
    for wheel in range(p.wheel_commands.size):
        limit = p.wheel_max_momentum[wheel]
        rate = f[layout.BASE_SIZE + wheel]
        gap = (
            limit - y[layout.BASE_SIZE + wheel]
            if rate > 0.0
            else limit + y[layout.BASE_SIZE + wheel]
        )
        if rate != 0.0 and gap > 0.0:
            band = atol[layout.BASE_SIZE + wheel] + rtol * limit
            step = min(step, (gap - 0.5 * band) / abs(rate))
    return f, step


class _QuietBar:
    """Stand-in for ``tqdm`` when progress is off: the chunk loop stays the same."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def update(self, n: int = 1) -> None:
        return None

    def close(self) -> None:
        return None


#: ``_integrate_adaptive_chunk`` arguments, grouped so a call stays below the
#: 30 arguments that Python passes as ``f(*args)``, which Numba cannot inline.
#: The runtime and the stage runtime stay separate arguments. Integration:
#: start date, end time, tolerances, step limits and the base clock step.
_RunGroup = tuple[float, float, float, np.ndarray, float, float, float]
#: Stop and sensor intervals, sensors, history rows, seed, history and output strides.
_SamplingGroup = tuple[
    float, float, SensorConfig, SensorErrors, np.ndarray, np.ndarray, int, int, int
]
#: Estimators, inherited estimator, estimator work and live state, covariance
#: column, estimate rows, estimator flags and orbit estimator.
_EstimationGroup = tuple[
    EstimatorRuntime, int, np.ndarray, EstimatorLive, int, np.ndarray, int, OrbitRuntime
]
#: Controller, ADCS and OBC state machines, default controller, OBC and ADCS
#: steps, base wheel and magnetorquer limits, and the control log flags.
_ControlGroup = tuple[
    ControllerRuntime, ADCSSMRuntime, OBCRuntime, int, int, int, np.ndarray, np.ndarray, int
]
#: Arrays updated in place: OBC, ADCS and controller work, enabled wheels and
#: magnetorquers, mode scalars and the last feedforward torque, quaternion,
#: rate and reference torque.
_WorkGroup = tuple[np.ndarray, ...]
#: Recorded times and states, the final state and derivative, time and
#: proposed step, the mode trace and control logs, the next stop index and
#: the remaining trial budget.
_ChunkResult = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
]


@njit(cache=True, nogil=True)
def _first_stops(
    t: float,
    dt_base: float,
    sample_interval: float,
    sensor_interval: float,
    sample_idx: int,
    disturbance_count: int,
) -> tuple[int, int, int, float, float, int, float]:
    """Plant steps per stop and per sensor tick, and the next stop and hold after ``t``.

    ``sample_idx`` 0 derives the next stop from ``t``. Returns the steps per
    stop and per sensor tick, the stop index and time, the hold interval
    (0 without noisy held disturbances), and the hold tick and next hold time.
    """
    # Form each stop from the integer plant step. Multiplying a rounded
    # control interval by the stop index can move the last tick off grid.
    sample_every = round(sample_interval / dt_base) if dt_base > 0.0 else 0
    sensor_every = round(sensor_interval / dt_base) if dt_base > 0.0 else 0
    if sample_idx == 0 and sample_interval > 0.0:
        if sample_every > 0:
            sample_idx = split_duration(t, dt_base)[0] // sample_every + 1
        else:
            sample_idx = split_duration(t, sample_interval)[0] + 1
    next_sample = (
        (sample_idx * sample_every) * dt_base if sample_every > 0 else sample_idx * sample_interval
    )
    # Noisy constant torques and leak forces are held over each plant step
    # dt_base, so steps stop at every multiple of dt_base and the draw is
    # refreshed there. Without noise the held values never change.
    hold_interval = dt_base if (disturbance_count > 0 and dt_base > 0.0) else 0.0
    hold_tick = 0
    next_hold = 0.0
    if hold_interval > 0.0:
        hold_tick = split_duration(t, hold_interval)[0]
        next_hold = (hold_tick + 1) * hold_interval
    return (
        sample_every,
        sensor_every,
        sample_idx,
        next_sample,
        hold_interval,
        hold_tick,
        next_hold,
    )


@njit(cache=True, nogil=True)
def _trial_step(
    t: float,
    h: float,
    tf: float,
    max_step: float,
    min_step: float,
    sample_interval: float,
    next_sample: float,
    hold_interval: float,
    next_hold: float,
    event_step: float,
) -> tuple[float, bool, bool, bool]:
    """Limit the proposed step ``h`` by ``tf``, the next stop, hold and wheel event.

    Returns the step and whether a wheel event limited it, whether it is
    shorter than ``h``, and whether a stop or hold within ``min_step`` did.
    """
    remaining = tf - t
    step = min(h, max_step, remaining)
    if sample_interval > 0.0 and next_sample < tf:
        step = min(step, next_sample - t)
    if hold_interval > 0.0 and next_hold < tf:
        step = min(step, next_hold - t)
    event_limited = event_step < step
    step = min(step, event_step)
    cut_short = step < h
    if step <= 0.0 or t + step == t:
        raise ValueError("DOP853 step is too small to advance simulation time")
    boundary_limited = (
        sample_interval > 0.0 and next_sample < tf and next_sample - t <= min_step
    ) or (hold_interval > 0.0 and next_hold < tf and next_hold - t <= min_step)
    if step < min_step and remaining > min_step and not boundary_limited and not event_limited:
        raise ValueError("DOP853 reached min_step before satisfying tolerances")
    return step, event_limited, cut_short, boundary_limited


@njit(cache=True, nogil=True)
def _next_step_size(
    h: float,
    step: float,
    error: float,
    max_step: float,
    min_step: float,
    cut_short: bool,
    boundary_limited: bool,
) -> float:
    """Step size to propose after a trial ``step`` with scaled ``error``.

    An error up to 1 accepted the step.
    """
    if error <= 1.0:
        factor = 10.0 if error == 0.0 else min(10.0, max(0.2, 0.9 * error ** (-0.125)))
        # A step cut short by a sample time or a saturation event does not
        # shrink the proposed step size.
        proposed = min(max_step, step * factor)
        return max(h, proposed) if cut_short else proposed
    h = step * max(0.2, 0.9 * error ** (-0.125))
    if h < min_step and not boundary_limited:
        raise ValueError("DOP853 reached min_step before satisfying tolerances")
    return h


@njit(cache=True, nogil=True)
def _accepted_time(
    start_time: float,
    step: float,
    tf: float,
    dt_base: float,
    hit_sample: bool,
    next_sample: float,
    hit_hold: bool,
    next_hold: float,
    event_limited: bool,
) -> float:
    """End time of an accepted step, snapped onto the stop, hold or base tick it reaches."""
    if hit_sample:
        t = tf if time_reached(next_sample, tf) else next_sample
    elif hit_hold:
        t = tf if time_reached(next_hold, tf) else next_hold
    else:
        t = start_time + step
        # Repeatedly adding a decimal dt drifts off the base clock.
        # Anchor only full ticks, independent of the output schedule.
        if step == dt_base and not event_limited:
            tick = round(start_time / dt_base)
            end = (tick + 1) * dt_base
            if start_time == tick * dt_base and end > start_time:
                t = end
    if time_reached(t, tf):
        t = tf
    return t


@njit(cache=True, nogil=True)
def _grow_records(
    needed: int,
    count: int,
    capacity: int,
    records: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    has_sm: bool,
    ctrl_log_flags: int,
) -> tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Enlarge the chunk records to hold ``needed`` rows, keeping the first ``count``."""
    times, states, sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log = records
    new_capacity = max(needed, capacity * 2)
    new_times = np.empty(new_capacity, dtype=np.float64)
    new_states = np.empty((new_capacity, states.shape[1]), dtype=np.float64)
    new_times[:count] = times[:count]
    new_states[:count, :] = states[:count, :]
    times = new_times
    states = new_states
    if has_sm:
        new_sm = np.full((new_capacity, 4), -1, dtype=np.int64)
        new_sm[:count, :] = sm_trace[:count, :]
        sm_trace = new_sm
    if ctrl_log_flags & ctrl.FIXED:
        new_cl = np.full((new_capacity, 20), np.nan, dtype=np.float64)
        new_cl[:count, :] = ctrl_log[:count, :]
        ctrl_log = new_cl
    if ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE:
        new_cw = np.full((new_capacity, cmd_wheel_log.shape[1]), np.nan, dtype=np.float64)
        new_cw[:count, :] = cmd_wheel_log[:count, :]
        cmd_wheel_log = new_cw
    if ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE:
        new_cd = np.full((new_capacity, cmd_dipole_log.shape[1]), np.nan, dtype=np.float64)
        new_cd[:count, :] = cmd_dipole_log[:count, :]
        cmd_dipole_log = new_cd
    capacity = new_capacity
    return capacity, (times, states, sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log)


@njit(cache=True, nogil=True)
def _tick_schedule(
    t: float,
    dt_base: float,
    sample_idx: int,
    sample_every: int,
    sensor_interval: float,
    sensor_every: int,
    history_every: int,
    history_rows: int,
    obc_every: int,
    adcs_sm_every: int,
) -> tuple[int, bool, bool, bool, float]:
    """Return which events are due at the scheduled stop ``t``.

    All scheduled events on a stop share its integer plant step. Returns the
    sensor index, whether the sensors and controller, the OBC and the ADCS
    state machine run, and the tick time on the plant grid. Only scalars pass
    here; the records stay in the compiled loop.
    """
    sensor_index = 0
    on_ctrl = False
    if sample_every > 0:
        completed = sample_idx * sample_every
    elif dt_base > 0.0:
        completed = round(t / dt_base)
        if abs(t - completed * dt_base) > GRID_RTOL * abs(t):
            completed = -1
    else:
        completed = -1
    if sensor_interval > 0.0:
        if sensor_every > 0 and completed >= 0:
            sensor_index = completed // sensor_every
            on_ctrl = completed % sensor_every == 0
        else:
            sensor_index = int(np.round(t / sensor_interval))
            on_ctrl = abs(t - sensor_index * sensor_interval) <= GRID_RTOL * abs(t)
        if history_every == 1:
            on_ctrl = on_ctrl and sensor_index < history_rows
    on_obc = completed >= 0 and obc_every > 0 and completed % obc_every == 0
    on_adcs_sm = completed >= 0 and adcs_sm_every > 0 and completed % adcs_sm_every == 0
    tick_time = completed * dt_base if completed >= 0 else t
    return sensor_index, on_ctrl, on_obc, on_adcs_sm, tick_time


@njit(cache=True, nogil=True)
def _integrate_adaptive_chunk(
    y: np.ndarray,
    f: np.ndarray,
    t: float,
    h: float,
    max_accepted_steps: int,
    sample_idx: int,
    trials_left: int,
    p: _Runtime,
    stages: Any,
    run: _RunGroup,
    sampling: _SamplingGroup,
    estimation: _EstimationGroup,
    control: _ControlGroup,
    work: _WorkGroup,
) -> _ChunkResult:
    """Store accepted states while all adaptive trial steps stay inside Numba.

    ``sample_idx`` is the index of the next stop (0 derives it from ``t``); the
    updated index is returned so a chunked run carries it to the next chunk.
    The chunk size counts accepted steps. The run budget counts every attempt,
    including rejected steps, and carries over across chunk boundaries.
    """
    initial_jd, tf, rtol, atol, max_step, min_step, dt_base = run
    (
        sample_interval,
        sensor_interval,
        sensor_config,
        sensor_errors,
        clean,
        reading,
        seed,
        history_every,
        output_every,
    ) = sampling
    est_rt, est_inherit, est_work, live, cov_start, estimates, estimator_flags, orbit_rt = (
        estimation
    )
    (
        ctrl_rt,
        adcs_sm_runtime,
        obc_runtime,
        default_ctrl_idx,
        obc_every,
        adcs_sm_every,
        base_wheel_max,
        base_mtq_max,
        ctrl_log_flags,
    ) = control
    (
        obc_work,
        adcs_work,
        ctrl_work,
        rw_enabled,
        mtq_enabled,
        sm_scalars,
        last_ff_torque,
        last_ff_q,
        last_ff_w,
        last_ref_torque,
    ) = work
    capacity = min(max_accepted_steps + 1, 1024)
    capacity = max(capacity, 1)
    times = np.empty(capacity, dtype=np.float64)
    states = np.empty((capacity, y.size), dtype=np.float64)
    has_sm = obc_every > 0 or adcs_sm_every > 0
    sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log = allocate_control_logs(
        capacity, p.wheel_commands.size, p.dipole_commands.size, has_sm, ctrl_log_flags
    )
    times[0] = t
    states[0, :] = y
    # Keep y available for the initial wheel-limit event, but never reuse
    # the caller's initial row as scratch. Alternate two private buffers.
    candidate = np.empty_like(y)
    spare = np.empty_like(y)
    derivatives = np.empty((16, y.size), dtype=np.float64)
    coeff = np.empty((7, y.size), dtype=np.float64)
    dense_work = np.empty_like(y)
    # A chunk starts at an accepted endpoint. Observations there have already
    # been emitted, including times within the grid roundoff window.
    output_index = 0
    if output_every:
        output_index = split_duration(t, dt_base)[0] // output_every + 1
    count = 1
    accepted = 0
    (
        sample_every,
        sensor_every,
        sample_idx,
        next_sample,
        hold_interval,
        hold_tick,
        next_hold,
    ) = _first_stops(
        t, dt_base, sample_interval, sensor_interval, sample_idx, p.disturbance_factors.shape[0]
    )

    while t < tf and accepted < max_accepted_steps:
        if trials_left <= 0:
            raise ValueError("DOP853 exceeded maximum trials")
        trials_left -= 1
        f, event_step = _wheel_saturation_step(
            y, f, initial_jd + t / SECONDS_PER_DAY, stages, rtol, atol
        )
        step, event_limited, cut_short, boundary_limited = _trial_step(
            t,
            h,
            tf,
            max_step,
            min_step,
            sample_interval,
            next_sample,
            hold_interval,
            next_hold,
            event_step,
        )

        next_f, error = _dop853_attempt(
            y,
            f,
            initial_jd + t / SECONDS_PER_DAY,
            step,
            stages,
            rtol,
            atol,
            derivatives,
            candidate,
        )
        if not np.isfinite(error):
            raise ValueError("DOP853 produced a nonfinite error estimate")
        if error <= 1.0:
            hit_sample = sample_interval > 0.0 and abs((t + step) - next_sample) <= GRID_RTOL * abs(
                t + step
            )
            hit_hold = hold_interval > 0.0 and abs((t + step) - next_hold) <= GRID_RTOL * abs(
                t + step
            )
            start_time = t
            start = y
            t = _accepted_time(
                start_time,
                step,
                tf,
                dt_base,
                hit_sample,
                next_sample,
                hit_hold,
                next_hold,
                event_limited,
            )
            y = candidate
            candidate, spare = spare, candidate
            f = next_f
            check_integration_state(y, p.radius)
            # Make room for every crossed observation, including the endpoint.
            # Only control and physical events can affect the accepted step.
            end_index = 0
            if output_every:
                end_index = split_duration(t, dt_base)[0] // output_every
                needed = count + max(0, end_index - output_index + 1)
            else:
                needed = count + 1
            if needed > capacity:
                records = (times, states, sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log)
                capacity, records = _grow_records(
                    needed, count, capacity, records, has_sm, ctrl_log_flags
                )
                times, states, sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log = records
            # Interior rows see commands held during the step. A coincident
            # endpoint row sees the result of the scheduled tick, exactly once.
            have_dense = False
            while True:
                save = output_every == 0 or output_index <= end_index
                sample_time = t
                sample_state = y
                interior = False
                if save and output_every:
                    sample_time = (output_index * output_every) * dt_base
                    interior = not time_reached(sample_time, t)
                    if not interior and t == tf:
                        sample_time = tf
                    output_index += 1
                if interior:
                    if not have_dense:
                        _dense_coefficients(
                            start,
                            y,
                            initial_jd + start_time / SECONDS_PER_DAY,
                            step,
                            stages,
                            derivatives,
                            dense_work,
                            coeff,
                        )
                        have_dense = True
                    _dense_state(
                        start, (sample_time - start_time) / step, coeff, stages, dense_work
                    )
                    check_integration_state(dense_work, p.radius)
                    sample_state = dense_work
                # Finish interior rows with the old draw, then switch before
                # the endpoint sensor samples, including on the final tick.
                if not interior and hit_hold:
                    hold_tick += 1
                    next_hold = (hold_tick + 1) * hold_interval
                    refresh_body_disturbances(p, seed, hold_tick)
                if not interior and hit_sample:
                    goal_y = y
                    sensor_index, on_ctrl, on_obc, on_adcs_sm, tick_time = _tick_schedule(
                        t,
                        dt_base,
                        sample_idx,
                        sample_every,
                        sensor_interval,
                        sensor_every,
                        history_every,
                        clean.shape[0],
                        obc_every,
                        adcs_sm_every,
                    )
                    obc_interval = dt_base * obc_every
                    jd_now = initial_jd + tick_time / SECONDS_PER_DAY
                    # As in the C++ and Rust loops: the state machines step first
                    # (the OBC sees the previous tick's estimate), then the sensors
                    # are sampled, the estimator of the active mode is switched in
                    # and updated, and the controller runs on that estimate.
                    if on_obc or on_adcs_sm:
                        loaded = est_work[0]
                        kind = int(est_rt.kinds[loaded]) if loaded >= 0 else 0
                        (
                            sm_scalars[1],
                            sm_scalars[2],
                            sm_scalars[3],
                            sm_scalars[4],
                            sm_scalars[5],
                        ) = step_obc_and_sm(
                            y,
                            tick_time,
                            jd_now,
                            obc_interval,
                            on_obc,
                            on_adcs_sm,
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
                    if on_ctrl:
                        row = prepare_history_row(
                            sensor_index, history_every, clean, reading, estimates
                        )
                        sample_sensors(
                            y,
                            jd_now,
                            p,
                            sensor_config,
                            clean[row],
                            reading[row],
                            seed,
                            sensor_index,
                            sensor_errors,
                        )
                        assert orbit_rt is not None
                        sample_wheel_speeds(orbit_rt.wheels, y, seed, sensor_index, sensor_interval)
                        orbit = orbit_tick(
                            orbit_rt,
                            y,
                            jd_now,
                            sensor_interval,
                            reading[row],
                            sensor_config,
                            estimates[row],
                        )
                        goal_y = goal_state(y, orbit)
                        mode = int(sm_scalars[2])
                        if adcs_sm_runtime.enabled:
                            est_idx = adcs_sm_runtime.mode_default_estimator[mode]
                            reset_est = bool(adcs_sm_runtime.mode_reset_estimator[mode])
                        else:
                            est_idx = est_inherit
                            reset_est = False
                        kind = estimator_tick(
                            est_idx,
                            mode,
                            reset_est,
                            est_work,
                            est_rt,
                            live,
                            y,
                            jd_now,
                            sensor_interval,
                            p,
                            sensor_config,
                            reading[row],
                            estimator_flags,
                            estimates,
                            sensor_index,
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
                                tick_time,
                                jd_now,
                                sensor_interval,
                                True,
                                p,
                                sensor_config,
                                reading[row],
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
                    if (
                        not hit_hold
                        and t < tf
                        and (on_obc or on_adcs_sm or (on_ctrl and ctrl_rt.enabled))
                    ):
                        f = _derivative(y, jd_now, stages)
                    sample_idx += 1
                    next_sample = (sample_idx * sample_every) * dt_base
                if save:
                    record_control_row(
                        count,
                        sample_state,
                        initial_jd + sample_time / SECONDS_PER_DAY,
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
                    times[count] = sample_time
                    states[count, :] = sample_state
                    count += 1
                if not interior:
                    break
            if hit_hold and t < tf:
                f = _derivative(y, initial_jd + t / SECONDS_PER_DAY, stages)
            accepted += 1
        h = _next_step_size(h, step, error, max_step, min_step, cut_short, boundary_limited)
    return (
        times[:count],
        states[:count, :],
        y,
        f,
        t,
        h,
        sm_trace[:count, :],
        ctrl_log[:count, :],
        cmd_wheel_log[:count, :],
        cmd_dipole_log[:count, :],
        sample_idx,
        trials_left,
    )


class _ChunkArguments(NamedTuple):
    """``_integrate_adaptive_chunk`` argument groups for one run."""

    p: _Runtime
    stages: Any
    run: _RunGroup
    sampling: _SamplingGroup
    estimation: _EstimationGroup
    control: _ControlGroup
    work: _WorkGroup

    def call(
        self,
        y: np.ndarray,
        f: np.ndarray,
        t: float,
        h: float,
        steps: int,
        sample_idx: int,
        trials_left: int,
        work: _WorkGroup | None = None,
    ) -> tuple[Any, ...]:
        """Run one chunk of at most ``steps`` accepted steps from ``t``."""
        integrate = cast(Any, _integrate_adaptive_chunk)
        return integrate(
            y,
            f,
            t,
            h,
            steps,
            sample_idx,
            trials_left,
            self.p,
            self.stages,
            self.run,
            self.sampling,
            self.estimation,
            self.control,
            self.work if work is None else work,
        )


def _integrate_adaptive(
    chunk: _ChunkArguments,
    y: np.ndarray,
    f: np.ndarray,
    h: float,
    tf: float,
    dt: float,
    progress: bool,
    chunk_steps: int,
    output_every: int,
    has_sm: bool,
    init_logs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Integrate to ``tf`` in chunks; returns the recorded times, states and logs.

    The rows of each chunk after its first (the previous endpoint) are joined
    to the initial rows ``init_logs``. A fixed output grid ends with a row at
    ``tf``.
    """
    ctrl_log_flags = chunk.control[8]
    t = 0.0
    trials_left = MAX_DOP853_TRIALS
    if progress:
        from tqdm import tqdm

        with tqdm(total=1, desc="Compiling Numba kernels", unit="stage") as bar:
            chunk.call(y, f, t, h, 0, 0, trials_left, tuple(a.copy() for a in chunk.work))
            bar.update(1)
    else:
        tqdm = _QuietBar
    init_sm_trace, init_ctrl_log, init_cmd_wheel, init_cmd_dipole = init_logs
    time_parts = [np.array([0.0])]
    state_parts = [y.reshape(1, y.size)]
    sm_parts = [init_sm_trace] if has_sm else []
    ctrl_parts = [init_ctrl_log] if (ctrl_log_flags & ctrl.FIXED) else []
    wheel_parts = [init_cmd_wheel] if (ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE) else []
    dipole_parts = [init_cmd_dipole] if (ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE) else []
    full_steps, remainder = split_duration(tf, dt)
    main_step_count = full_steps + int(remainder > 0.0)
    completed_main_steps = 0
    sample_idx = 0
    with tqdm(
        total=main_step_count,
        desc="Running Python (Numba)",
        unit="step",
        dynamic_ncols=True,
        mininterval=0.1,
        miniters=1,
    ) as bar:
        while t < tf:
            (
                times,
                states,
                y,
                f,
                new_t,
                h,
                sm_chunk,
                ctrl_chunk,
                wheel_chunk,
                dipole_chunk,
                sample_idx,
                trials_left,
            ) = chunk.call(y, f, t, h, chunk_steps, sample_idx, trials_left)
            # Do not retain the backing capacity of sparse progress chunks.
            if times.size > 1:
                time_parts.append(times[1:].copy())
                state_parts.append(states[1:, :].copy())
                if has_sm:
                    sm_parts.append(sm_chunk[1:, :].copy())
                if ctrl_log_flags & ctrl.FIXED:
                    ctrl_parts.append(ctrl_chunk[1:, :].copy())
                if ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE:
                    wheel_parts.append(wheel_chunk[1:, :].copy())
                if ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE:
                    dipole_parts.append(dipole_chunk[1:, :].copy())
            t = new_t
            current_main_steps = min(main_step_count, split_duration(t, dt)[0])
            if t >= tf:
                current_main_steps = main_step_count
            bar.update(current_main_steps - completed_main_steps)
            completed_main_steps = current_main_steps
    times = np.concatenate(time_parts)
    states = np.concatenate(state_parts)
    sm_trace = np.concatenate(sm_parts) if has_sm else init_sm_trace
    ctrl_log = np.concatenate(ctrl_parts) if (ctrl_log_flags & ctrl.FIXED) else init_ctrl_log
    cmd_wheel_log = (
        np.concatenate(wheel_parts)
        if (ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE)
        else init_cmd_wheel
    )
    cmd_dipole_log = (
        np.concatenate(dipole_parts)
        if (ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE)
        else init_cmd_dipole
    )
    if output_every and abs(times[-1] - tf) > GRID_RTOL * tf:
        times = np.append(times, tf)
        states = np.vstack((states, y))
        if has_sm:
            sm_trace = np.vstack((sm_trace, sm_trace[-1:]))
        if ctrl_log_flags & ctrl.FIXED:
            ctrl_log = np.vstack((ctrl_log, ctrl_log[-1:]))
        if ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE:
            cmd_wheel_log = np.vstack((cmd_wheel_log, cmd_wheel_log[-1:]))
        if ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE:
            cmd_dipole_log = np.vstack((cmd_dipole_log, cmd_dipole_log[-1:]))
    return times, states, (sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log)


@njit(cache=True, nogil=True)
def _integrate_adaptive_dynamics(
    y: np.ndarray,
    f: np.ndarray,
    t: float,
    h: float,
    max_accepted_steps: int,
    sample_idx: int,
    trials_left: int,
    p: _Runtime,
    stages: Any,
    run: _RunGroup,
    sample_interval: float,
    sensor_interval: float,
    seed: int,
    output_every: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int, int, bool, int]:
    """Adaptive DOP853 dynamics-only span that stops at the next scheduled tick.

    Zero ADCS/OBC/sensor/estimator/controller code is reachable from here, so
    bare runs and active runs alike compile only the plant integrator.
    """
    initial_jd, tf, rtol, atol, max_step, min_step, dt_base = run
    capacity = max(min(max_accepted_steps + 1, 1024), 1)
    times = np.empty(capacity, dtype=np.float64)
    states = np.empty((capacity, y.size), dtype=np.float64)
    times[0] = t
    states[0, :] = y
    candidate = np.empty_like(y)
    spare = np.empty_like(y)
    derivatives = np.empty((16, y.size), dtype=np.float64)
    coeff = np.empty((7, y.size), dtype=np.float64)
    dense_work = np.empty_like(y)
    output_index = split_duration(t, dt_base)[0] // output_every + 1 if output_every else 0
    count = 1
    accepted = 0
    (
        _sample_every,
        _sensor_every,
        sample_idx,
        next_sample,
        hold_interval,
        hold_tick,
        next_hold,
    ) = _first_stops(
        t, dt_base, sample_interval, sensor_interval, sample_idx, p.disturbance_factors.shape[0]
    )
    hit_tick = False
    tick_sample_idx = sample_idx
    while t < tf and accepted < max_accepted_steps:
        if trials_left <= 0:
            raise ValueError("DOP853 exceeded maximum trials")
        trials_left -= 1
        f, event_step = _wheel_saturation_step(
            y, f, initial_jd + t / SECONDS_PER_DAY, stages, rtol, atol
        )
        step, event_limited, cut_short, boundary_limited = _trial_step(
            t,
            h,
            tf,
            max_step,
            min_step,
            sample_interval,
            next_sample,
            hold_interval,
            next_hold,
            event_step,
        )
        next_f, error = _dop853_attempt(
            y,
            f,
            initial_jd + t / SECONDS_PER_DAY,
            step,
            stages,
            rtol,
            atol,
            derivatives,
            candidate,
        )
        if not np.isfinite(error):
            raise ValueError("DOP853 produced a nonfinite error estimate")
        if error <= 1.0:
            hit_sample = sample_interval > 0.0 and abs((t + step) - next_sample) <= GRID_RTOL * abs(
                t + step
            )
            hit_hold = hold_interval > 0.0 and abs((t + step) - next_hold) <= GRID_RTOL * abs(
                t + step
            )
            start_time = t
            start = y
            t = _accepted_time(
                start_time,
                step,
                tf,
                dt_base,
                hit_sample,
                next_sample,
                hit_hold,
                next_hold,
                event_limited,
            )
            y = candidate
            candidate, spare = spare, candidate
            f = next_f
            check_integration_state(y, p.radius)
            end_index = split_duration(t, dt_base)[0] // output_every if output_every else 0
            needed = count + max(0, end_index - output_index + 1) if output_every else count + 1
            if needed > capacity:
                new_cap = max(needed, capacity * 2)
                new_times = np.empty(new_cap, dtype=np.float64)
                new_states = np.empty((new_cap, y.size), dtype=np.float64)
                new_times[:count] = times[:count]
                new_states[:count, :] = states[:count, :]
                times = new_times
                states = new_states
                capacity = new_cap
            have_dense = False
            while True:
                save = output_every == 0 or output_index <= end_index
                sample_time = t
                sample_state = y
                interior = False
                if save and output_every:
                    sample_time = (output_index * output_every) * dt_base
                    interior = not time_reached(sample_time, t)
                    if not interior and t == tf:
                        sample_time = tf
                    output_index += 1
                if interior:
                    if not have_dense:
                        _dense_coefficients(
                            start,
                            y,
                            initial_jd + start_time / SECONDS_PER_DAY,
                            step,
                            stages,
                            derivatives,
                            dense_work,
                            coeff,
                        )
                        have_dense = True
                    _dense_state(
                        start, (sample_time - start_time) / step, coeff, stages, dense_work
                    )
                    check_integration_state(dense_work, p.radius)
                    sample_state = dense_work
                if not interior and hit_hold:
                    hold_tick += 1
                    next_hold = (hold_tick + 1) * hold_interval
                    refresh_body_disturbances(p, seed, hold_tick)
                if save:
                    times[count] = sample_time
                    states[count, :] = sample_state
                    count += 1
                if not interior:
                    break
            accepted += 1
            h = _next_step_size(h, step, error, max_step, min_step, cut_short, boundary_limited)
            # Refresh ``f`` for the draw just switched in, even when a sample
            # tick lands on the same boundary: the caller refreshes it again
            # only if a control tick changes the held commands. Without this
            # the next trial starts from the previous draw's derivative and
            # the step shrinks below ``min_step``.
            if hit_hold and t < tf:
                f = _derivative(y, initial_jd + t / SECONDS_PER_DAY, stages)
            if hit_sample:
                hit_tick = True
                tick_sample_idx = sample_idx
                sample_idx += 1
                break
        else:
            h = _next_step_size(h, step, error, max_step, min_step, cut_short, boundary_limited)
    return (
        times[:count],
        states[:count, :],
        y,
        f,
        t,
        h,
        sample_idx,
        trials_left,
        hit_tick,
        tick_sample_idx,
    )


def _integrate_adaptive_py(
    chunk: _ChunkArguments,
    y: np.ndarray,
    f: np.ndarray,
    h: float,
    tf: float,
    dt: float,
    progress: bool,
    chunk_steps: int,
    output_every: int,
    has_sm: bool,
    init_logs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Run DOP853 using ``_integrate_adaptive_dynamics`` between ticks."""
    p = chunk.p
    stages = chunk.stages
    run = chunk.run
    initial_jd = run[0]
    (
        sample_interval,
        sensor_interval,
        sensor_config,
        sensor_errors,
        clean,
        reading,
        seed,
        history_every,
        _out_ev,
    ) = chunk.sampling
    est_rt, est_inherit, est_work, live, cov_start, estimates, estimator_flags, orbit_rt = (
        chunk.estimation
    )
    (
        ctrl_rt,
        adcs_sm_runtime,
        obc_runtime,
        default_ctrl_idx,
        obc_every,
        adcs_sm_every,
        base_wheel_max,
        base_mtq_max,
        ctrl_log_flags,
    ) = chunk.control
    (
        obc_work,
        adcs_work,
        ctrl_work,
        rw_enabled,
        mtq_enabled,
        sm_scalars,
        last_ff_torque,
        last_ff_q,
        last_ff_w,
        last_ref_torque,
    ) = chunk.work
    sample_every = round(sample_interval / dt) if (dt > 0.0 and sample_interval > 0.0) else 0
    sensor_every = round(sensor_interval / dt) if (dt > 0.0 and sensor_interval > 0.0) else 0
    need_ctrl_log = bool(has_sm or ctrl_log_flags)
    init_sm_trace, init_ctrl_log, init_cmd_wheel, init_cmd_dipole = init_logs
    time_parts = [np.array([0.0])]
    state_parts = [y.reshape(1, y.size)]
    sm_parts = [init_sm_trace] if has_sm else []
    ctrl_parts = [init_ctrl_log] if (ctrl_log_flags & ctrl.FIXED) else []
    wheel_parts = [init_cmd_wheel] if (ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE) else []
    dipole_parts = [init_cmd_dipole] if (ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE) else []
    t = 0.0
    trials_left = MAX_DOP853_TRIALS
    sample_idx = 0
    full_steps, remainder = split_duration(tf, dt)
    main_step_count = full_steps + int(remainder > 0.0)
    completed_main_steps = 0
    if progress:
        from tqdm import tqdm

        with tqdm(total=1, desc="Compiling Numba kernels", unit="stage") as bar:
            _integrate_adaptive_dynamics(
                y,
                f,
                t,
                h,
                0,
                sample_idx,
                trials_left,
                p,
                stages,
                run,
                sample_interval,
                sensor_interval,
                seed,
                output_every,
            )
            bar.update(1)
        bar = tqdm(
            total=main_step_count,
            desc="Running Python (Numba)",
            unit="step",
            dynamic_ncols=True,
            mininterval=0.1,
            miniters=1,
        )
    else:
        bar = _QuietBar(total=main_step_count)
    try:
        while t < tf:
            (times, states, y, f, new_t, h, sample_idx, trials_left, hit_tick, tick_sample_idx) = (
                _integrate_adaptive_dynamics(
                    y,
                    f,
                    t,
                    h,
                    chunk_steps,
                    sample_idx,
                    trials_left,
                    p,
                    stages,
                    run,
                    sample_interval,
                    sensor_interval,
                    seed,
                    output_every,
                )
            )
            t = new_t
            n_new = times.size - 1
            # The dynamics span stops at the tick, but its last output row is
            # the tick only when a row lands on ``t``. A tick between output
            # rows leaves every returned row held from before the tick.
            last_is_tick = (
                hit_tick and n_new > 0 and abs(float(times[-1]) - t) <= GRID_RTOL * abs(t)
            )
            sm_c: np.ndarray | None = None
            cl_c: np.ndarray | None = None
            cw_c: np.ndarray | None = None
            cd_c: np.ndarray | None = None
            if n_new > 0:
                time_parts.append(times[1:].copy())
                state_parts.append(states[1:, :].copy())
                if need_ctrl_log:
                    sm_c, cl_c, cw_c, cd_c = allocate_control_logs(
                        n_new, p.wheel_commands.size, p.dipole_commands.size, has_sm, ctrl_log_flags
                    )
                    # Record rows before the tick with the held values; only a
                    # row landing on the tick itself gets the new commands.
                    n_pre = n_new - 1 if last_is_tick else n_new
                    for k in range(n_pre):
                        st_k = states[k + 1]
                        t_k = float(times[k + 1])
                        record_control_row_py(
                            k,
                            st_k,
                            initial_jd + t_k / SECONDS_PER_DAY,
                            p,
                            adcs_sm_runtime,
                            obc_every,
                            adcs_sm_every,
                            int(sm_scalars[1]),
                            int(sm_scalars[2]),
                            int(sm_scalars[3]),
                            ctrl_log_flags,
                            sm_c,
                            cl_c,
                            cw_c,
                            cd_c,
                            last_ff_torque,
                            last_ff_q,
                            last_ff_w,
                            last_ref_torque,
                        )
            if hit_tick:
                sensor_index, on_ctrl, on_obc, on_adcs_sm, tick_time = _tick_schedule(
                    t,
                    dt,
                    tick_sample_idx,
                    sample_every,
                    sensor_interval,
                    sensor_every,
                    history_every,
                    clean.shape[0],
                    obc_every,
                    adcs_sm_every,
                )
                obc_interval = dt * obc_every
                jd_now = initial_jd + tick_time / SECONDS_PER_DAY
                if on_obc or on_adcs_sm:
                    loaded = int(est_work[0])
                    kind = int(est_rt.kinds[loaded]) if loaded >= 0 else 0
                    (
                        sm_scalars[1],
                        sm_scalars[2],
                        sm_scalars[3],
                        sm_scalars[4],
                        sm_scalars[5],
                    ) = step_obc_and_sm_py(
                        y,
                        tick_time,
                        jd_now,
                        obc_interval,
                        bool(on_obc),
                        bool(on_adcs_sm),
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
                        float(live_trace(est_rt, live, est_work))
                        if (on_obc and np.any(est_rt.kinds))
                        else -1.0,
                        est_work,
                        orbit_rt,
                    )
                if on_ctrl:
                    row = int(
                        prepare_history_row(sensor_index, history_every, clean, reading, estimates)
                    )
                    sample_sensors_py(
                        y,
                        jd_now,
                        p,
                        sensor_config,
                        clean[row],
                        reading[row],
                        seed,
                        sensor_index,
                        sensor_errors,
                    )
                    sample_wheel_speeds(orbit_rt.wheels, y, seed, sensor_index, sensor_interval)
                    orbit = orbit_tick_py(
                        orbit_rt,
                        y,
                        jd_now,
                        sensor_interval,
                        reading[row],
                        sensor_config,
                        estimates[row],
                    )
                    goal_y = goal_state(y, orbit)
                    mode = int(sm_scalars[2])
                    if adcs_sm_runtime.enabled:
                        est_idx = int(adcs_sm_runtime.mode_default_estimator[mode])
                        reset_est = bool(adcs_sm_runtime.mode_reset_estimator[mode])
                    else:
                        est_idx = est_inherit
                        reset_est = False
                    kind = estimator_tick_py(
                        est_idx,
                        mode,
                        reset_est,
                        est_work,
                        est_rt,
                        live,
                        y,
                        jd_now,
                        sensor_interval,
                        p,
                        sensor_config,
                        reading[row],
                        estimator_flags,
                        estimates,
                        sensor_index,
                        cov_start,
                        orbit[0:3],
                        int(orbit_record_width(orbit_rt)),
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
                        ) = step_ctrl_py(
                            y,
                            tick_time,
                            jd_now,
                            sensor_interval,
                            True,
                            p,
                            sensor_config,
                            reading[row],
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
                            bool(missing_goal_orbit(orbit_rt)),
                            orbit_rt=orbit_rt,
                            est_work=est_work,
                            loaded_kind=int(loaded_estimator_kind(est_rt, est_work)),
                        )
                        last_ff_torque[:] = ff_t
                        last_ff_q[:] = ff_q
                        last_ff_w[:] = ff_w
                        last_ref_torque[:] = ref_t
                if t < tf and (on_obc or on_adcs_sm or (on_ctrl and ctrl_rt.enabled)):
                    f = _derivative(y, jd_now, stages)
                if (
                    last_is_tick
                    and need_ctrl_log
                    and sm_c is not None
                    and cl_c is not None
                    and cw_c is not None
                    and cd_c is not None
                ):
                    k = n_new - 1
                    record_control_row_py(
                        k,
                        states[k + 1],
                        initial_jd + float(times[k + 1]) / SECONDS_PER_DAY,
                        p,
                        adcs_sm_runtime,
                        obc_every,
                        adcs_sm_every,
                        int(sm_scalars[1]),
                        int(sm_scalars[2]),
                        int(sm_scalars[3]),
                        ctrl_log_flags,
                        sm_c,
                        cl_c,
                        cw_c,
                        cd_c,
                        last_ff_torque,
                        last_ff_q,
                        last_ff_w,
                        last_ref_torque,
                    )
            if (
                n_new > 0
                and need_ctrl_log
                and sm_c is not None
                and cl_c is not None
                and cw_c is not None
                and cd_c is not None
            ):
                if has_sm:
                    sm_parts.append(sm_c)
                if ctrl_log_flags & ctrl.FIXED:
                    ctrl_parts.append(cl_c)
                if ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE:
                    wheel_parts.append(cw_c)
                if ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE:
                    dipole_parts.append(cd_c)
            current_main_steps = min(main_step_count, split_duration(t, dt)[0])
            if t >= tf:
                current_main_steps = main_step_count
            bar.update(current_main_steps - completed_main_steps)
            completed_main_steps = current_main_steps
    finally:
        if progress:
            bar.close()
    times = np.concatenate(time_parts)
    states = np.concatenate(state_parts)
    sm_trace = np.concatenate(sm_parts) if has_sm else init_sm_trace
    ctrl_log = np.concatenate(ctrl_parts) if (ctrl_log_flags & ctrl.FIXED) else init_ctrl_log
    cmd_wheel_log = (
        np.concatenate(wheel_parts)
        if (ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE)
        else init_cmd_wheel
    )
    cmd_dipole_log = (
        np.concatenate(dipole_parts)
        if (ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE)
        else init_cmd_dipole
    )
    if output_every and abs(times[-1] - tf) > GRID_RTOL * tf:
        times = np.append(times, tf)
        states = np.vstack((states, y))
        if has_sm:
            sm_trace = np.vstack((sm_trace, sm_trace[-1:]))
        if ctrl_log_flags & ctrl.FIXED:
            ctrl_log = np.vstack((ctrl_log, ctrl_log[-1:]))
        if ctrl_log_flags & ctrl.COMMANDED_WHEEL_TORQUE:
            cmd_wheel_log = np.vstack((cmd_wheel_log, cmd_wheel_log[-1:]))
        if ctrl_log_flags & ctrl.COMMANDED_MAGNETIC_DIPOLE:
            cmd_dipole_log = np.vstack((cmd_dipole_log, cmd_dipole_log[-1:]))
    return times, states, (sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log)


class CoupledDOP853Propagator:
    r"""Adaptive DOP853 for the same coupled dynamics as RK4.

    ``dt`` sets the initial proposed step and the base clock in seconds.
    ``max_step`` defaults to ``dt``. Set a larger value to allow adaptive
    growth or pass ``np.inf`` to remove the cap. Recording uses dense output
    between accepted steps. Control updates and held disturbances still
    impose step boundaries. Check convergence with smaller caps and tighter
    tolerances at the same physical times.

    :param dt: Initial proposed integration step size in seconds.
    :type dt: float
    :param rtol: Relative error tolerance.
    :type rtol: float
    :param atol: Absolute error tolerance (scalar or per-state array).
    :type atol: ArrayLike
    :param max_step: Maximum allowed step size in seconds.
    :type max_step: float or None
    :param min_step: Minimum allowed step size in seconds.
    :type min_step: float

    """

    def __init__(
        self,
        dt: float,
        rtol: float = 1e-9,
        atol: ArrayLike = 1e-12,
        max_step: float | None = None,
        min_step: float = 1e-6,
    ) -> None:
        self.dt = float(dt)
        self.rtol = float(rtol)
        self.max_step = self.dt if max_step is None else float(max_step)
        self.min_step = float(min_step)
        absolute = np.asarray(atol, dtype=np.float64)
        self._scalar_atol = absolute.ndim == 0
        if self._scalar_atol:
            absolute = np.full(layout.BASE_SIZE, float(absolute), dtype=np.float64)
        if absolute.ndim != 1 or absolute.size < layout.BASE_SIZE:
            raise ValueError("atol must be a scalar or vector with at least 13 elements")
        self.atol = np.ascontiguousarray(absolute)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and positive seconds")
        if not np.isfinite(self.rtol) or self.rtol <= 0.0:
            raise ValueError("rtol must be finite and positive")
        if not np.all(np.isfinite(self.atol)) or np.any(self.atol <= 0.0):
            raise ValueError("atol must contain finite positive values")
        if self.max_step <= 0.0 or np.isnan(self.max_step):
            raise ValueError("max_step must be positive")
        if not np.isfinite(self.min_step) or self.min_step <= 0.0 or self.min_step > self.max_step:
            raise ValueError("min_step must be finite, positive, and no greater than max_step")

    def integrate(
        self,
        state: State,
        satellite: Satellite,
        environment: Environment,
        dynamics: DynamicsConfig,
        tf: float,
        progress: bool = False,
        progress_chunk_steps: int = 500,
        record_every: int | None = None,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Integrate dynamics only. Use simulate() for sensor and controller updates.

        Returns elapsed seconds and numeric states. The columns are quaternion
        (0:4), body rates (4:7), inertial position (7:10), inertial velocity
        (10:13) and wheel momenta (13:).
        ``record_every=None`` records every accepted step.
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
        record_every: int | None = None,
        sensor_every: int = 0,
        seed: int = 0,
        estimator_flags: int = 0,
        ctrl_log_flags: int = 0,
        model_satellite: Satellite | None = None,
        estimator_models: object = None,
        output_every: int = 1,
    ) -> tuple[np.ndarray, ...]:
        """Run the whole simulation loop behind ``simulate()``. See the RK4 propagator."""
        tf = float(tf)
        if not np.isfinite(tf) or tf < 0.0:
            raise ValueError("tf must be finite and nonnegative seconds")
        if progress and (isinstance(progress_chunk_steps, bool) or progress_chunk_steps <= 0):
            raise ValueError("progress_chunk_steps must be a positive integer")
        p = _prepare(satellite, environment, dynamics)
        y = pack_state(state, p.wheel_commands.size)
        if p.wheel_commands.size:
            _project_wheel_momentum(y, p)
        check_integration_state(y, p.radius)
        atol = np.full(y.size, self.atol[0]) if self._scalar_atol else self.atol
        if atol.shape != (y.size,):
            raise ValueError(f"atol must contain {y.size} values for this state")
        sensor_config, sensor_errors, history_every, clean, reading = sensor_workspace(
            satellite,
            environment,
            self.dt,
            sensor_every,
            output_every,
            split_duration(tf, self.dt)[0],
        )
        (
            p,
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
            _,
            sm_scalars,
        ) = prepare_loop(
            satellite,
            p,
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
            check_sensors=True,
        )
        feedforward = new_feedforward()

        # init_control_loop_state already stepped the OBC and ADCS at t = 0.
        # Sample and control in the selected mode without advancing either again.
        mode = int(sm_scalars[2])
        est_idx = (
            adcs_sm_runtime.mode_default_estimator[mode] if adcs_sm_runtime.enabled else est_inherit
        )
        switch_estimator(est_idx, mode, True, est_work, est_rt, live)
        if p.disturbance_factors.shape[0]:
            refresh_body_disturbances(p, seed, 0)
        if sensor_every:
            initial_tick(
                y,
                state.orbit.julian_date,
                self.dt * sensor_every,
                p,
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
                mode,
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

        has_sm = obc_every > 0 or adcs_sm_every > 0
        init_logs = allocate_control_logs(
            1, p.wheel_commands.size, p.dipole_commands.size, has_sm, ctrl_log_flags
        )
        if has_sm or ctrl_log_flags:
            record_control_row_py(
                0,
                y,
                state.orbit.julian_date,
                p,
                adcs_sm_runtime,
                obc_every,
                adcs_sm_every,
                int(sm_scalars[1]),
                int(sm_scalars[2]),
                int(sm_scalars[3]),
                ctrl_log_flags,
                *init_logs,
                *feedforward,
            )

        if tf == 0.0:
            return run_outputs(
                np.array([0.0]),
                y.reshape(1, y.size),
                sensor_every,
                est_rt,
                orbit_rt,
                clean,
                reading,
                estimates,
                has_sm,
                init_logs[0],
                ctrl_log_flags,
                init_logs[1:],
            )

        if record_every is not None and (isinstance(record_every, bool) or record_every < 1):
            raise ValueError("record_every must be a positive integer")
        # Only real clocks limit steps. A passive system can cross multiple
        # records without taking a new step or changing its source of noise.
        stop_every = math.gcd(sensor_every, obc_every, adcs_sm_every)
        sample_interval = stop_every * self.dt
        output_every = record_every if record_every is not None else 0

        h = min(self.dt, self.max_step)
        stage_rt = _stage_runtime(p)
        f = _derivative(y, state.orbit.julian_date, stage_rt)
        chunk = _ChunkArguments(
            p=p,
            stages=stage_rt,
            run=(
                state.orbit.julian_date,
                tf,
                self.rtol,
                atol,
                self.max_step,
                self.min_step,
                self.dt,
            ),
            sampling=(
                sample_interval,
                self.dt * sensor_every,
                sensor_config,
                sensor_errors,
                clean,
                reading,
                seed,
                history_every,
                output_every,
            ),
            estimation=(
                est_rt,
                est_inherit,
                est_work,
                live,
                cov_start,
                estimates,
                estimator_flags,
                orbit_rt,
            ),
            control=(
                ctrl_rt,
                adcs_sm_runtime,
                obc_runtime,
                default_ctrl_idx,
                obc_every,
                adcs_sm_every,
                base_wheel_max,
                base_mtq_max,
                ctrl_log_flags,
            ),
            work=(
                obc_work,
                adcs_work,
                ctrl_work,
                rw_enabled,
                mtq_enabled,
                sm_scalars,
                *feedforward,
            ),
        )
        times, states, logs = _integrate_adaptive_py(
            chunk,
            y,
            f,
            h,
            tf,
            self.dt,
            progress,
            progress_chunk_steps if progress else SIGNAL_CHUNK_STEPS,
            output_every,
            has_sm,
            init_logs,
        )
        return run_outputs(
            times,
            states,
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
        """Advance by dt seconds using as many adaptive substeps as needed."""
        vectors = self.integrate(state, satellite, environment, dynamics, self.dt)[1]
        result = vectors[-1]
        return unpack_state(result, state, self.dt)
