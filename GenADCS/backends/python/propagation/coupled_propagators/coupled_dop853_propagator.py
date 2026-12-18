"""Adaptive coupled Dormand-Prince 8(5,3) propagation in Numba.

The DOP853 method is from E. Hairer, S. P. Norsett and G. Wanner, "Solving
Ordinary Differential Equations I: Nonstiff Problems", 2nd rev. ed., Springer,
1993, doi:10.1007/978-3-540-78862-1. The coefficients are taken from SciPy
(see ``_dop853_coefficients``).
"""

import math
from typing import NamedTuple

import numpy as np
from GenADCS.backends.shared._runtime_spec import (
    EST_NONE,
)
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators.reaction_wheel import (
    max_torque_limits,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import ControllerRuntime
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    OrbitRuntime,
    goal_state,
    missing_goal_orbit,
    orbit_record_width,
    orbit_tick,
    prepare_orbit_runtime,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    EstimatorLive,
    EstimatorRuntime,
    live_trace,
    loaded_estimator_kind,
    new_estimator_work,
    switch_estimator,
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
from GenADCS.backends.python.helpers.math.time._time_grid import (
    GRID_RTOL,
    split_duration,
    time_reached,
)
from GenADCS.backends.python.propagation._control_loop import (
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

from ._control_history import control_history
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
from ._estimator_tick import allocate_estimates, estimator_tick
from ._state_layout import pack_state, unpack_state
from .coupled_rk4_propagator import _stage_runtime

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
        stages[stage, :] = _derivative(
            candidate, epoch_jd + C[stage] * h / SECONDS_PER_DAY, p
        )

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
        scale = atol[component] + rtol * max(
            abs(y[component]), abs(candidate[component])
        )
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
            abs(h)
            * norm5_squared
            / np.sqrt((norm5_squared + 0.01 * norm3_squared) * components)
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
    out[:4] /= np.sqrt(np.dot(out[:4], out[:4]))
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
            rate = f[13 + wheel]
            gap = limit - y[13 + wheel] if rate > 0.0 else limit + y[13 + wheel]
            if rate != 0.0 and 0.0 < gap <= atol[13 + wheel] + rtol * limit:
                held = limit if rate > 0.0 else -limit
                moved = p.wheel_axes[wheel] * (y[13 + wheel] - held)
                y[4:7] += p.inverse_inertia @ moved
                y[13 + wheel] = held
                changed = True
        if changed:
            f = _derivative(y, epoch_jd, p)
    step = np.inf
    for wheel in range(p.wheel_commands.size):
        limit = p.wheel_max_momentum[wheel]
        rate = f[13 + wheel]
        gap = limit - y[13 + wheel] if rate > 0.0 else limit + y[13 + wheel]
        if rate != 0.0 and gap > 0.0:
            band = atol[13 + wheel] + rtol * limit
            step = min(step, (gap - 0.5 * band) / abs(rate))
    return f, step


class _QuietBar:
    """Stand-in for ``tqdm`` when progress is off: the chunk loop stays the same."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __enter__(self) -> "_QuietBar":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def update(self, n: int = 1) -> None:
        return None


class _ChunkRows(NamedTuple):
    times: np.ndarray
    states: np.ndarray
    modes: np.ndarray
    controls: np.ndarray
    wheels: np.ndarray
    dipoles: np.ndarray


@njit(cache=True, nogil=True)
def _chunk_rows(
    capacity: int,
    size: int,
    has_sm: bool,
    ctrl_log_flags: int,
    wheels: int,
    dipoles: int,
) -> _ChunkRows:
    """Allocate output buffers once per chunk and whenever the dense grid outgrows them."""
    modes, controls, wheel_log, dipole_log = control_history(
        capacity, has_sm, ctrl_log_flags, wheels, dipoles
    )
    return _ChunkRows(
        np.empty(capacity, dtype=np.float64),
        np.empty((capacity, size), dtype=np.float64),
        modes,
        controls,
        wheel_log,
        dipole_log,
    )


@njit(cache=True, nogil=True)
def _grow_chunk(
    rows: _ChunkRows, capacity: int, count: int, has_sm: bool, ctrl_log_flags: int
) -> _ChunkRows:
    """Preserve the rows already written when a step crosses more output times than expected."""
    new = _chunk_rows(
        capacity,
        rows.states.shape[1],
        has_sm,
        ctrl_log_flags,
        rows.wheels.shape[1],
        rows.dipoles.shape[1],
    )
    new.times[:count] = rows.times[:count]
    new.states[:count] = rows.states[:count]
    if has_sm:
        new.modes[:count] = rows.modes[:count]
    if ctrl_log_flags & 31:
        new.controls[:count] = rows.controls[:count]
    if ctrl_log_flags & 32:
        new.wheels[:count] = rows.wheels[:count]
    if ctrl_log_flags & 64:
        new.dipoles[:count] = rows.dipoles[:count]
    return new


@njit(cache=True, inline="always")
def _trial_size(
    t: float,
    tf: float,
    h: float,
    min_step: float,
    max_step: float,
    sample_interval: float,
    next_sample: float,
    hold_interval: float,
    next_hold: float,
    event_step: float,
) -> tuple[float, bool, bool, bool]:
    """Apply the sample, disturbance and wheel boundaries before testing the minimum step."""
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
    return step, cut_short, event_limited, boundary_limited


@njit(cache=True, inline="always")
def _accepted_time(
    start_time: float,
    tf: float,
    step: float,
    dt_base: float,
    event_limited: bool,
    sample_interval: float,
    next_sample: float,
    hold_interval: float,
    next_hold: float,
) -> tuple[float, bool, bool]:
    """Anchor accepted endpoints to the plant clocks, independently of the output grid."""
    end = start_time + step
    hit_sample = sample_interval > 0.0 and abs(end - next_sample) <= GRID_RTOL * abs(end)
    hit_hold = hold_interval > 0.0 and abs(end - next_hold) <= GRID_RTOL * abs(end)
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
    return t, hit_sample, hit_hold


@njit(cache=True, inline="always")
def _scheduled_ticks(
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
) -> tuple[float, int, bool, bool, bool]:
    """Find which clocks tick at this stop, using the same integer plant step for all of them."""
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
    return tick_time, sensor_index, on_ctrl, on_obc, on_adcs_sm


# The Numba dispatcher and the host-side chunk loop exchange the same result.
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


class _Clocks(NamedTuple):
    output_index: int
    sample_every: int
    sensor_every: int
    sample_idx: int
    next_sample: float
    hold_interval: float
    hold_tick: int
    next_hold: float


@njit(cache=True, inline="always")
def _initial_clocks(
    t: float,
    dt_base: float,
    sample_idx: int,
    sample_interval: float,
    sensor_interval: float,
    output_every: int,
    has_disturbances: bool,
) -> _Clocks:
    """Resume after a recorded endpoint without skipping or repeating any clock."""
    # A chunk starts at an accepted endpoint. Observations there have already
    # been emitted, including times within the grid roundoff window.
    output_index = 0
    if output_every:
        output_index = split_duration(t, dt_base)[0] // output_every + 1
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
    hold_interval = dt_base if (has_disturbances and dt_base > 0.0) else 0.0
    hold_tick = 0
    next_hold = 0.0
    if hold_interval > 0.0:
        hold_tick = split_duration(t, hold_interval)[0]
        next_hold = (hold_tick + 1) * hold_interval
    return _Clocks(
        output_index,
        sample_every,
        sensor_every,
        sample_idx,
        next_sample,
        hold_interval,
        hold_tick,
        next_hold,
    )


@njit(cache=True, inline="always")
def _accepted_step_size(
    previous: float,
    step: float,
    max_step: float,
    error: float,
    cut_short: bool,
) -> float:
    factor = 10.0 if error == 0.0 else min(10.0, max(0.2, 0.9 * error ** (-0.125)))
    # A step cut short by a sample time or a saturation event does not
    # shrink the proposed step size.
    proposed = min(max_step, step * factor)
    return max(previous, proposed) if cut_short else proposed


@njit(cache=True, nogil=True)
def _integrate_adaptive_chunk(
    y: np.ndarray,
    f: np.ndarray,
    t: float,
    h: float,
    initial_jd: float,
    tf: float,
    p: _Runtime,
    stages: _Runtime,
    rtol: float,
    atol: np.ndarray,
    max_step: float,
    min_step: float,
    max_accepted_steps: int,
    sample_interval: float,
    sensor_interval: float,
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
    ctrl_rt: ControllerRuntime,
    adcs_sm_runtime: ADCSSMRuntime,
    obc_runtime: OBCRuntime,
    obc_work: np.ndarray,
    adcs_work: np.ndarray,
    ctrl_work: np.ndarray,
    default_ctrl_idx: int,
    obc_every: int,
    adcs_sm_every: int,
    dt_base: float,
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
    sensor_errors: SensorErrors,
    sample_idx: int,
    orbit_rt: OrbitRuntime,
    history_every: int,
    output_every: int,
    trials_left: int,
) -> _ChunkResult:
    """Store accepted states while all adaptive trial steps stay inside Numba.

    ``sample_idx`` is the index of the next stop (0 derives it from ``t``); the
    updated index is returned so a chunked run carries it to the next chunk.
    The chunk size counts accepted steps. The run budget counts every attempt,
    including rejected steps, and carries over across chunk boundaries.
    """
    capacity = max(1, min(max_accepted_steps + 1, 1024))
    has_sm = obc_every > 0 or adcs_sm_every > 0
    rows = _chunk_rows(
        capacity, y.size, has_sm, ctrl_log_flags, p.wheel_commands.size, p.dipole_commands.size
    )
    rows.times[0] = t
    rows.states[0] = y
    # Keep y available for the initial wheel-limit event, but never reuse
    # the caller's initial row as scratch. Alternate two private buffers.
    candidate = np.empty_like(y)
    spare = np.empty_like(y)
    derivatives = np.empty((16, y.size), dtype=np.float64)
    coeff = np.empty((7, y.size), dtype=np.float64)
    dense_work = np.empty_like(y)
    count = 1
    accepted = 0
    clocks = _initial_clocks(
        t,
        dt_base,
        sample_idx,
        sample_interval,
        sensor_interval,
        output_every,
        p.disturbance_factors.shape[0] > 0,
    )
    output_index, sample_idx, next_sample = (
        clocks.output_index,
        clocks.sample_idx,
        clocks.next_sample,
    )
    hold_tick, next_hold = clocks.hold_tick, clocks.next_hold

    while t < tf and accepted < max_accepted_steps:
        if trials_left <= 0:
            raise ValueError("DOP853 exceeded maximum trials")
        trials_left -= 1
        f, event_step = _wheel_saturation_step(
            y, f, initial_jd + t / SECONDS_PER_DAY, stages, rtol, atol
        )
        step, cut_short, event_limited, boundary_limited = _trial_size(
            t,
            tf,
            h,
            min_step,
            max_step,
            sample_interval,
            next_sample,
            clocks.hold_interval,
            next_hold,
            event_step,
        )

        next_f, error = _dop853_attempt(
            y, f, initial_jd + t / SECONDS_PER_DAY, step, stages, rtol, atol, derivatives, candidate
        )
        if not np.isfinite(error):
            raise ValueError("DOP853 produced a nonfinite error estimate")
        if error <= 1.0:
            start_time = t
            start = y
            t, hit_sample, hit_hold = _accepted_time(
                start_time,
                tf,
                step,
                dt_base,
                event_limited,
                sample_interval,
                next_sample,
                clocks.hold_interval,
                next_hold,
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
                capacity = max(needed, capacity * 2)
                rows = _grow_chunk(rows, capacity, count, has_sm, ctrl_log_flags)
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
                    next_hold = (hold_tick + 1) * clocks.hold_interval
                    refresh_body_disturbances(p, seed, hold_tick)
                if not interior and hit_sample:
                    tick_time, sensor_index, on_ctrl, on_obc, on_adcs_sm = _scheduled_ticks(
                        t,
                        dt_base,
                        sample_idx,
                        clocks.sample_every,
                        sensor_interval,
                        clocks.sensor_every,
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
                    next_sample = (sample_idx * clocks.sample_every) * dt_base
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
                        rows.modes,
                        rows.controls,
                        rows.wheels,
                        rows.dipoles,
                        last_ff_torque,
                        last_ff_q,
                        last_ff_w,
                        last_ref_torque,
                    )
                    rows.times[count] = sample_time
                    rows.states[count, :] = sample_state
                    count += 1
                if not interior:
                    break
            if hit_hold and t < tf:
                f = _derivative(y, initial_jd + t / SECONDS_PER_DAY, stages)
            accepted += 1
            h = _accepted_step_size(h, step, max_step, error, cut_short)
        else:
            h = step * max(0.2, 0.9 * error ** (-0.125))
            if h < min_step and not boundary_limited:
                raise ValueError("DOP853 reached min_step before satisfying tolerances")
    return (
        rows.times[:count],
        rows.states[:count, :],
        y,
        f,
        t,
        h,
        rows.modes[:count, :],
        rows.controls[:count, :],
        rows.wheels[:count, :],
        rows.dipoles[:count, :],
        sample_idx,
        trials_left,
    )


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
            absolute = np.full(13, float(absolute), dtype=np.float64)
        if absolute.ndim != 1 or absolute.size < 13:
            raise ValueError(
                "atol must be a scalar or vector with at least 13 elements"
            )
        self.atol = np.ascontiguousarray(absolute)
        if not np.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("dt must be finite and positive seconds")
        if not np.isfinite(self.rtol) or self.rtol <= 0.0:
            raise ValueError("rtol must be finite and positive")
        if not np.all(np.isfinite(self.atol)) or np.any(self.atol <= 0.0):
            raise ValueError("atol must contain finite positive values")
        if self.max_step <= 0.0 or np.isnan(self.max_step):
            raise ValueError("max_step must be positive")
        if (
            not np.isfinite(self.min_step)
            or self.min_step <= 0.0
            or self.min_step > self.max_step
        ):
            raise ValueError(
                "min_step must be finite, positive, and no greater than max_step"
            )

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
        if progress and (
            isinstance(progress_chunk_steps, bool)
            or progress_chunk_steps <= 0
        ):
            raise ValueError("progress_chunk_steps must be a positive integer")
        p = _prepare(satellite, environment, dynamics)
        y = pack_state(state, p.wheel_commands.size)
        if p.wheel_commands.size:
            _project_wheel_momentum(y, p)
        check_integration_state(y, p.radius)
        atol = np.full(y.size, self.atol[0]) if self._scalar_atol else self.atol
        if atol.shape != (y.size,):
            raise ValueError(f"atol must contain {y.size} values for this state")
        sensor_config = prepare_sensors(
            satellite.adcs.sensors if sensor_every else [], environment
        )
        sensor_errors = prepare_sensor_errors(
            satellite.adcs.sensors if sensor_every else [], self.dt * sensor_every, environment
        )
        width = max(1, int(np.sum(sensor_config[-2])))
        history_every = history_stride(sensor_every, output_every)
        sensor_rows = history_rows(split_duration(tf, self.dt)[0], sensor_every, history_every)
        clean = np.full((sensor_rows, width), np.nan)
        reading = np.full_like(clean, np.nan)
        wheel_torque_limits = max_torque_limits(satellite.adcs.reaction_wheels)
        bus_inertia = model_bus_inertia(p)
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
            p,
        ) = prepare_control_loop(
            satellite,
            p,
            wheel_torque_limits,
            bus_inertia,
            sensor_config,
            environment,
            model_satellite,
            estimator_models,
        )
        if ctrl_rt.enabled and sensor_every == 0:
            raise ValueError(
                "ADCS controller requires sensor sampling (set adcs.N >= 1)"
            )
        live = est_table.allocate_live(p.wheel_commands.size)
        orbit_rt = prepare_orbit_runtime(
            getattr(satellite.adcs, "orbit_estimator", None),
            getattr(satellite.adcs, "use_estimated_orbit", True),
            (model_satellite if model_satellite is not None else satellite).adcs.sensors,
            satellite,
        )
        cov_start, estimates = allocate_estimates(
            sensor_rows,
            est_table,
            sensor_config,
            estimator_flags,
            orbit_record_width(orbit_rt),
        )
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
            state.orbit.julian_date,
            self.dt,
            p,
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
        last_ff_torque = np.full(3, np.nan, dtype=np.float64)
        last_ff_q = np.full(4, np.nan, dtype=np.float64)
        last_ff_w = np.full(3, np.nan, dtype=np.float64)
        last_ref_torque = np.full(3, np.nan, dtype=np.float64)

        dt_ctrl = self.dt * sensor_every if sensor_every else 0.0
        # [loaded estimator table row, ADCS mode of the last switch]: a mode
        # change switches the estimator exactly once.
        est_work = new_estimator_work(getattr(satellite, "obc", None))
        kind = 0
        # init_control_loop_state already stepped the OBC and ADCS at t = 0.
        # Sample and control in the selected mode without advancing either again.
        mode = int(sm_scalars[2])
        est_idx = (
            adcs_sm_runtime.mode_default_estimator[mode]
            if adcs_sm_runtime.enabled
            else est_inherit
        )
        switch_estimator(est_idx, mode, True, est_work, est_rt, live)
        if p.disturbance_factors.shape[0]:
            refresh_body_disturbances(p, seed, 0)
        if sensor_every:
            sample_sensors(
                y,
                state.orbit.julian_date,
                p,
                sensor_config,
                clean[0],
                reading[0],
                seed,
                0,
                sensor_errors,
            )
            orbit = orbit_tick(
                orbit_rt,
                y,
                state.orbit.julian_date,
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
                state.orbit.julian_date,
                0.0,
                p,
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
        if ctrl_rt.enabled and sensor_every > 0:
            (
                sm_scalars[0],
                ff_t,
                ff_q,
                ff_w,
                ref_t,
            ) = step_ctrl(
                y,
                0.0,
                state.orbit.julian_date,
                dt_ctrl,
                True,
                p,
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

        has_sm = obc_every > 0 or adcs_sm_every > 0
        init_sm_trace = (
            np.full((1, 4), -1, dtype=np.int64)
            if has_sm
            else np.empty((0, 4), dtype=np.int64)
        )
        init_ctrl_log = (
            np.full((1, 20), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 31)
            else np.empty((0, 20), dtype=np.float64)
        )
        init_cmd_wheel = (
            np.full((1, p.wheel_commands.size), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 32)
            else np.empty((0, 0), dtype=np.float64)
        )
        init_cmd_dipole = (
            np.full((1, p.dipole_commands.size), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 64)
            else np.empty((0, 0), dtype=np.float64)
        )
        record_control_row(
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
            init_sm_trace,
            init_ctrl_log,
            init_cmd_wheel,
            init_cmd_dipole,
            last_ff_torque,
            last_ff_q,
            last_ff_w,
            last_ref_torque,
        )

        if tf == 0.0:
            result: tuple[np.ndarray, ...] = (np.array([0.0]), y.reshape(1, y.size))
            if np.any(est_rt.kinds != EST_NONE) or orbit_rt.kind:
                result = (*result, clean, reading, estimates)
            elif sensor_every:
                result = (*result, clean, reading)
            if has_sm:
                result = (*result, init_sm_trace)
            if ctrl_log_flags:
                result = (*result, init_ctrl_log, init_cmd_wheel, init_cmd_dipole)
            return result

        if record_every is not None and (
            isinstance(record_every, bool)
            or record_every < 1
        ):
            raise ValueError("record_every must be a positive integer")
        # Only real clocks limit steps. A passive system can cross multiple
        # records without taking a new step or changing its source of noise.
        stop_every = math.gcd(sensor_every, obc_every, adcs_sm_every)
        sample_interval = stop_every * self.dt
        output_every = record_every if record_every is not None else 0

        t = 0.0
        trials_left = MAX_DOP853_TRIALS
        h = min(self.dt, self.max_step)
        stage_rt = _stage_runtime(p)
        f = _derivative(y, state.orbit.julian_date, stage_rt)
        if progress:
            from tqdm import tqdm

            with tqdm(total=1, desc="Compiling Numba kernels", unit="stage") as bar:
                _integrate_adaptive_chunk(
                    y,
                    f,
                    t,
                    h,
                    state.orbit.julian_date,
                    tf,
                    p,
                    stage_rt,
                    self.rtol,
                    atol,
                    self.max_step,
                    self.min_step,
                    0,
                    sample_interval,
                    self.dt * sensor_every,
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
                    obc_work.copy(),
                    adcs_work.copy(),
                    ctrl_work.copy(),
                    default_ctrl_idx,
                    obc_every,
                    adcs_sm_every,
                    self.dt,
                    rw_enabled.copy(),
                    mtq_enabled.copy(),
                    base_wheel_max,
                    base_mtq_max,
                    sm_scalars.copy(),
                    last_ff_torque.copy(),
                    last_ff_q.copy(),
                    last_ff_w.copy(),
                    last_ref_torque.copy(),
                    ctrl_log_flags,
                    sensor_errors,
                    0,
                    orbit_rt,
                    history_every,
                    output_every,
                    trials_left,
                )
                bar.update(1)
        else:
            tqdm = _QuietBar
        chunk_steps = progress_chunk_steps if progress else SIGNAL_CHUNK_STEPS
        time_parts = [np.array([0.0])]
        state_parts = [y.reshape(1, y.size)]
        sm_parts = [init_sm_trace] if has_sm else []
        ctrl_parts = [init_ctrl_log] if (ctrl_log_flags & 31) else []
        wheel_parts = [init_cmd_wheel] if (ctrl_log_flags & 32) else []
        dipole_parts = [init_cmd_dipole] if (ctrl_log_flags & 64) else []
        full_steps, remainder = split_duration(tf, self.dt)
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
                ) = _integrate_adaptive_chunk(
                    y,
                    f,
                    t,
                    h,
                    state.orbit.julian_date,
                    tf,
                    p,
                    stage_rt,
                    self.rtol,
                    atol,
                    self.max_step,
                    self.min_step,
                    chunk_steps,
                    sample_interval,
                    self.dt * sensor_every,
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
                    self.dt,
                    rw_enabled,
                    mtq_enabled,
                    base_wheel_max,
                    base_mtq_max,
                    sm_scalars,
                    last_ff_torque,
                    last_ff_q,
                    last_ff_w,
                    last_ref_torque,
                    ctrl_log_flags,
                    sensor_errors,
                    sample_idx,
                    orbit_rt,
                    history_every,
                    output_every,
                    trials_left,
                )
                # Do not retain the backing capacity of sparse progress chunks.
                if times.size > 1:
                    time_parts.append(times[1:].copy())
                    state_parts.append(states[1:, :].copy())
                    if has_sm:
                        sm_parts.append(sm_chunk[1:, :].copy())
                    if ctrl_log_flags & 31:
                        ctrl_parts.append(ctrl_chunk[1:, :].copy())
                    if ctrl_log_flags & 32:
                        wheel_parts.append(wheel_chunk[1:, :].copy())
                    if ctrl_log_flags & 64:
                        dipole_parts.append(dipole_chunk[1:, :].copy())
                t = new_t
                current_main_steps = min(
                    main_step_count, split_duration(t, self.dt)[0]
                )
                if t >= tf:
                    current_main_steps = main_step_count
                bar.update(current_main_steps - completed_main_steps)
                completed_main_steps = current_main_steps
        times = np.concatenate(time_parts)
        states = np.concatenate(state_parts)
        sm_trace = np.concatenate(sm_parts) if has_sm else init_sm_trace
        ctrl_log = np.concatenate(ctrl_parts) if (ctrl_log_flags & 31) else init_ctrl_log
        cmd_wheel_log = np.concatenate(wheel_parts) if (ctrl_log_flags & 32) else init_cmd_wheel
        cmd_dipole_log = np.concatenate(dipole_parts) if (ctrl_log_flags & 64) else init_cmd_dipole
        if output_every and abs(times[-1] - tf) > GRID_RTOL * tf:
            times = np.append(times, tf)
            states = np.vstack((states, y))
            if has_sm:
                sm_trace = np.vstack((sm_trace, sm_trace[-1:]))
            if ctrl_log_flags & 31:
                ctrl_log = np.vstack((ctrl_log, ctrl_log[-1:]))
            if ctrl_log_flags & 32:
                cmd_wheel_log = np.vstack((cmd_wheel_log, cmd_wheel_log[-1:]))
            if ctrl_log_flags & 64:
                cmd_dipole_log = np.vstack((cmd_dipole_log, cmd_dipole_log[-1:]))
        result = (times, states)
        if np.any(est_rt.kinds != EST_NONE) or orbit_rt.kind:
            result = (*result, clean, reading, estimates)
        elif sensor_every:
            result = (*result, clean, reading)
        if has_sm:
            result = (*result, sm_trace)
        if ctrl_log_flags:
            result = (*result, ctrl_log, cmd_wheel_log, cmd_dipole_log)
        return result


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
