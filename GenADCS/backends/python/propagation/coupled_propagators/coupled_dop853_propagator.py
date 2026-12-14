"""Adaptive coupled Dormand-Prince 8(5,3) propagation in Numba.

The DOP853 method is from E. Hairer, S. P. Norsett and G. Wanner, "Solving
Ordinary Differential Equations I: Nonstiff Problems", 2nd rev. ed., Springer,
1993, doi:10.1007/978-3-540-78862-1. The coefficients are taken from SciPy
(see ``_dop853_coefficients``).
"""

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite
from GenADCS.backends.python.helpers.math.time._time_grid import (
    GRID_RTOL,
    split_duration,
    time_reached,
)
from GenADCS.backends.python.propagation._control_loop import (
    init_control_loop_state,
    prepare_control_loop,
    record_control_row,
    step_ctrl,
    step_obc_and_sm,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    live_trace,
    new_estimator_work,
    switch_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    EXPECTED_READING_FLAG,
    SensorConfig,
    SensorErrors,
    prepare_sensor_errors,
    prepare_sensors,
    sample_sensors,
    expected_reading_width,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    OrbitRuntime,
    goal_state,
    orbit_record_width,
    orbit_tick,
    prepare_orbit_runtime,
)
from GenADCS.backends.python.state import State

from ._coupled_dynamics import (
    SECONDS_PER_DAY,
)
from ._coupled_dynamics import (
    RuntimeParameters as _Runtime,
)
from ._coupled_dynamics import (
    derivative as _derivative,
)
from ._coupled_dynamics import refresh_body_disturbances
from ._coupled_dynamics import refresh_runtime_in_place, runtime_key, runtime_type_key
from ._coupled_dynamics import (
    prepare_runtime as _prepare,
)
from ._coupled_dynamics import (
    project_wheel_momentum as _project_wheel_momentum,
)
from ._estimator_tick import estimator_tick
from ._dop853_coefficients import E3, E5, A, B, C
from ._state_layout import pack_state, unpack_state

DEFAULT_SEED = 0

_ADAPTIVE_CHUNK_CACHE: dict = {}


def _make_integrate_adaptive_chunk(p: _Runtime):
    """Build the adaptive chunk loop with the runtime captured by reference.

    A 62-field ``_Runtime`` passed by value is copied at every call
    boundary (array fields are reference-counted), which dominated the
    per-step cost. The closure reads the fields through its environment
    instead, and the inlined derivative chain flows straight through.
    """
    key = runtime_type_key(p)
    entry = _ADAPTIVE_CHUNK_CACHE.get(key)
    if entry is not None:
        cached_p, cached = entry
        if cached_p is not p and runtime_key(cached_p) != runtime_key(p):
            refresh_runtime_in_place(cached_p, p)
        return cached

    @njit(cache=True, nogil=True)
    def wheel_saturation_step(
        y: np.ndarray,
        f: np.ndarray,
        epoch_jd: float,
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

    @njit(cache=True, nogil=True)
    def dop853_attempt(
        y: np.ndarray,
        f: np.ndarray,
        epoch_jd: float,
        h: float,
        rtol: float,
        atol: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """One DOP853 trial, including the embedded 5/3 error estimate."""
        components = y.size
        stages = np.empty((13, components), dtype=np.float64)
        stages[0, :] = f
        for stage in range(1, 12):
            trial = y.copy()
            for previous in range(stage):
                coefficient = h * A[stage, previous]
                if coefficient != 0.0:
                    for component in range(components):
                        trial[component] += coefficient * stages[previous, component]
            stages[stage, :] = _derivative(
                trial, epoch_jd + C[stage] * h / SECONDS_PER_DAY, p
            )

        candidate = y.copy()
        for stage in range(12):
            coefficient = h * B[stage]
            if coefficient != 0.0:
                for component in range(components):
                    candidate[component] += coefficient * stages[stage, component]
        candidate[0:4] /= np.sqrt(np.dot(candidate[0:4], candidate[0:4]))
        if p.wheel_commands.size:
            _project_wheel_momentum(candidate, p)
        stages[12, :] = _derivative(candidate, epoch_jd + h / SECONDS_PER_DAY, p)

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
        return candidate, stages[12, :].copy(), error_norm


    @njit(cache=True, nogil=True)
    def integrate_adaptive_chunk(
        y: np.ndarray,
        f: np.ndarray,
        t: float,
        h: float,
        initial_jd: float,
        tf: float,
        rtol: float,
        atol: np.ndarray,
        max_step: float,
        min_step: float,
        max_accepted_steps: int,
        sample_interval: float = 0.0,
        sensor_interval: float = 0.0,
        sensor_config: SensorConfig | None = None,
        clean: np.ndarray | None = None,
        reading: np.ndarray | None = None,
        seed: int = DEFAULT_SEED,
        est_rt=None,
        est_inherit: int = 0,
        est_work: np.ndarray | None = None,
        live=None,
        cov_start: int = 7,
        estimates: np.ndarray | None = None,
        estimator_flags: int = 0,
        ctrl_rt=None,
        adcs_sm_runtime=None,
        obc_runtime=None,
        obc_work: np.ndarray | None = None,
        adcs_work: np.ndarray | None = None,
        ctrl_work: np.ndarray | None = None,
        default_ctrl_idx: int = 0,
        obc_every: int = 0,
        adcs_sm_every: int = 0,
        dt_base: float = 0.0,
        rw_enabled: np.ndarray | None = None,
        mtq_enabled: np.ndarray | None = None,
        base_wheel_max: np.ndarray | None = None,
        base_mtq_max: np.ndarray | None = None,
        sm_scalars: np.ndarray | None = None,
        last_ff_torque: np.ndarray | None = None,
        last_ff_q: np.ndarray | None = None,
        last_ff_w: np.ndarray | None = None,
        last_ref_torque: np.ndarray | None = None,
        ctrl_log_flags: int = 0,
        sensor_errors: SensorErrors | None = None,
        sample_idx: int = 0,
        orbit_rt: OrbitRuntime | None = None,
):
        """Store accepted states while all adaptive trial steps stay inside Numba.

        ``sample_idx`` is the index of the next stop (0 derives it from ``t``); the
        updated index is returned so a chunked run carries it to the next chunk.
        """
        capacity = min(max_accepted_steps + 1, 1024)
        capacity = max(capacity, 1)
        times = np.empty(capacity, dtype=np.float64)
        states = np.empty((capacity, y.size), dtype=np.float64)
        has_sm = obc_every > 0 or adcs_sm_every > 0
        sm_trace = (
            np.full((capacity, 3), -1, dtype=np.int64)
            if has_sm
            else np.empty((0, 3), dtype=np.int64)
        )
        ctrl_log = (
            np.full((capacity, 20), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 31)
            else np.empty((0, 20), dtype=np.float64)
        )
        cmd_wheel_log = (
            np.full((capacity, p.wheel_commands.size), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 32)
            else np.empty((0, 0), dtype=np.float64)
        )
        cmd_dipole_log = (
            np.full((capacity, p.dipole_commands.size), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 64)
            else np.empty((0, 0), dtype=np.float64)
        )
        times[0] = t
        states[0, :] = y
        count = 1
        accepted = 0
        # Form each stop from the integer plant step. Multiplying a rounded
        # recording interval by the stop index can move the last tick off grid.
        sample_every = round(sample_interval / dt_base) if dt_base > 0.0 else 0
        sensor_every = round(sensor_interval / dt_base) if dt_base > 0.0 else 0
        if sample_idx == 0 and sample_interval > 0.0:
            if sample_every > 0:
                sample_idx = split_duration(t, dt_base)[0] // sample_every + 1
            else:
                sample_idx = split_duration(t, sample_interval)[0] + 1
        next_sample = (
            (sample_idx * sample_every) * dt_base
            if sample_every > 0 else sample_idx * sample_interval
        )
        # Noisy constant torques and leak forces are held over each plant step
        # dt_base, so steps stop at every multiple of dt_base and the draw is
        # refreshed there. Without noise the held values never change.
        hold_interval = (
            dt_base if (p.disturbance_factors.shape[0] > 0 and dt_base > 0.0) else 0.0
        )
        hold_tick = 0
        next_hold = 0.0
        if hold_interval > 0.0:
            hold_tick = split_duration(t, hold_interval)[0]
            next_hold = (hold_tick + 1) * hold_interval
            refresh_body_disturbances(p, seed, hold_tick)
            f = _derivative(y, initial_jd + t / SECONDS_PER_DAY, p)

        while t < tf and accepted < max_accepted_steps:
            remaining = tf - t
            step = min(h, max_step, remaining)
            if sample_interval > 0.0 and next_sample < tf:
                step = min(step, next_sample - t)
            if hold_interval > 0.0 and next_hold < tf:
                step = min(step, next_hold - t)
            f, event_step = wheel_saturation_step(
                y, f, initial_jd + t / SECONDS_PER_DAY, rtol, atol
            )
            event_limited = event_step < step
            step = min(step, event_step)
            cut_short = step < h
            if step <= 0.0 or t + step == t:
                raise ValueError("DOP853 step is too small to advance simulation time")
            boundary_limited = (
                sample_interval > 0.0 and next_sample < tf and next_sample - t <= min_step
            ) or (hold_interval > 0.0 and next_hold < tf and next_hold - t <= min_step)
            if (
                step < min_step
                and remaining > min_step
                and not boundary_limited
                and not event_limited
            ):
                raise ValueError("DOP853 reached min_step before satisfying tolerances")

            candidate, next_f, error = dop853_attempt(
                y,
                f,
                initial_jd + t / SECONDS_PER_DAY,
                step,
                rtol,
                atol,
            )
            if not np.isfinite(error):
                raise ValueError("DOP853 produced a nonfinite error estimate")
            if error <= 1.0:
                hit_sample = (
                    sample_interval > 0.0
                    and abs((t + step) - next_sample) <= GRID_RTOL * abs(t + step)
                )
                hit_hold = (
                    hold_interval > 0.0
                    and next_hold < tf
                    and abs((t + step) - next_hold) <= GRID_RTOL * abs(t + step)
                )
                if hit_sample:
                    t = tf if time_reached(next_sample, tf) else next_sample
                elif hit_hold:
                    t = tf if time_reached(next_hold, tf) else next_hold
                else:
                    t = t + step
                y = candidate
                f = next_f
                save = sample_interval == 0.0 or hit_sample
                if save and count == capacity:
                    new_capacity = capacity * 2
                    new_times = np.empty(new_capacity, dtype=np.float64)
                    new_states = np.empty((new_capacity, y.size), dtype=np.float64)
                    new_times[:count] = times[:count]
                    new_states[:count, :] = states[:count, :]
                    times = new_times
                    states = new_states
                    if has_sm:
                        new_sm = np.full((new_capacity, 3), -1, dtype=np.int64)
                        new_sm[:count, :] = sm_trace[:count, :]
                        sm_trace = new_sm
                    if ctrl_log_flags & 31:
                        new_cl = np.full((new_capacity, 20), np.nan, dtype=np.float64)
                        new_cl[:count, :] = ctrl_log[:count, :]
                        ctrl_log = new_cl
                    if ctrl_log_flags & 32:
                        new_cw = np.full((new_capacity, p.wheel_commands.size), np.nan, dtype=np.float64)
                        new_cw[:count, :] = cmd_wheel_log[:count, :]
                        cmd_wheel_log = new_cw
                    if ctrl_log_flags & 64:
                        new_cd = np.full((new_capacity, p.dipole_commands.size), np.nan, dtype=np.float64)
                        new_cd[:count, :] = cmd_dipole_log[:count, :]
                        cmd_dipole_log = new_cd
                    capacity = new_capacity
                if save:
                    sensor_index = 0
                    on_ctrl = False
                    goal_y = y
                    # All scheduled events on this stop share its integer step.
                    if hit_sample and sample_every > 0:
                        completed = sample_idx * sample_every
                    elif dt_base > 0.0:
                        completed = round(t / dt_base)
                        if abs(t - completed * dt_base) > GRID_RTOL * abs(t):
                            completed = -1
                    else:
                        completed = -1
                    if sensor_interval > 0.0:
                        assert clean is not None and reading is not None
                        if sensor_every > 0 and completed >= 0:
                            sensor_index = completed // sensor_every
                            on_ctrl = completed % sensor_every == 0
                        else:
                            sensor_index = int(np.round(t / sensor_interval))
                            on_ctrl = abs(t - sensor_index * sensor_interval) <= GRID_RTOL * abs(t)
                        on_ctrl = on_ctrl and sensor_index < clean.shape[0]
                    obc_interval = dt_base * obc_every
                    on_obc = completed >= 0 and obc_every > 0 and completed % obc_every == 0
                    on_adcs_sm = (
                        completed >= 0 and adcs_sm_every > 0 and completed % adcs_sm_every == 0
                    )
                    assert est_rt is not None and est_work is not None and live is not None
                    tick_time = completed * dt_base if completed >= 0 else t
                    jd_now = initial_jd + tick_time / SECONDS_PER_DAY
                    # As in the C++ and Rust loops: the state machines step first
                    # (the OBC sees the previous tick's estimate), then the sensors
                    # are sampled, the estimator of the active mode is switched in
                    # and updated, and the controller runs on that estimate.
                    if on_obc or on_adcs_sm:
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
                            live_trace(est_rt, live, est_work),
                        )
                    if on_ctrl:
                        assert sensor_config is not None and estimates is not None
                        sample_sensors(
                            y,
                            jd_now,
                            p,
                            sensor_config,
                            clean[sensor_index],
                            reading[sensor_index],
                            seed,
                            sensor_index,
                            sensor_errors,
                        )
                        orbit = orbit_tick(
                            orbit_rt,
                            y,
                            jd_now,
                            sensor_interval,
                            reading[sensor_index],
                            sensor_config,
                            estimates[sensor_index],
                        )
                        goal_y = goal_state(y, orbit)
                        has_mode = (
                            adcs_sm_runtime is not None
                            and adcs_sm_runtime.enabled
                            and sm_scalars is not None
                        )
                        mode = int(sm_scalars[2]) if sm_scalars is not None else -1
                        est_idx = (
                            adcs_sm_runtime.mode_default_estimator[mode]
                            if has_mode
                            else est_inherit
                        )
                        reset_est = (
                            bool(adcs_sm_runtime.mode_reset_estimator[mode])
                            if has_mode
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
                            sensor_interval,
                            p,
                            sensor_config,
                            reading[sensor_index],
                            estimator_flags,
                            estimates,
                            sensor_index,
                            cov_start,
                            orbit[0:3],
                            orbit_record_width(orbit_rt),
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
                                reading[sensor_index],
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
                            )
                            last_ff_torque[:] = ff_t
                            last_ff_q[:] = ff_q
                            last_ff_w[:] = ff_w
                            last_ref_torque[:] = ref_t
                    if (on_obc or on_adcs_sm or (on_ctrl and ctrl_rt.enabled)) and t < tf:
                        f = _derivative(y, jd_now, p)
                    record_control_row(
                        count,
                        y,
                        initial_jd + t / SECONDS_PER_DAY,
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
                    times[count] = t
                    states[count, :] = y
                    count += 1
                    if sample_interval > 0.0:
                        sample_idx += 1
                        next_sample = (
                            (sample_idx * sample_every) * dt_base
                            if sample_every > 0 else sample_idx * sample_interval
                        )
                if hit_hold:
                    hold_tick += 1
                    next_hold = (hold_tick + 1) * hold_interval
                    refresh_body_disturbances(p, seed, hold_tick)
                    f = _derivative(y, initial_jd + t / SECONDS_PER_DAY, p)
                accepted += 1
                factor = (
                    10.0 if error == 0.0 else min(10.0, max(0.2, 0.9 * error ** (-0.125)))
                )
                # A step cut short by a sample time or a saturation event does not
                # shrink the proposed step size.
                proposed = min(max_step, step * factor)
                h = max(h, proposed) if cut_short else proposed
            else:
                h = step * max(0.2, 0.9 * error ** (-0.125))
                if h < min_step and not boundary_limited:
                    raise ValueError("DOP853 reached min_step before satisfying tolerances")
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
        )


    _ADAPTIVE_CHUNK_CACHE[key] = (p, integrate_adaptive_chunk)
    return integrate_adaptive_chunk


def _integrate_adaptive_chunk(
    y: np.ndarray,
    f: np.ndarray,
    t: float,
    h: float,
    initial_jd: float,
    tf: float,
    p: _Runtime,
    rtol: float,
    atol: np.ndarray,
    max_step: float,
    min_step: float,
    max_accepted_steps: int,
    sample_interval: float = 0.0,
    sensor_interval: float = 0.0,
    sensor_config: SensorConfig | None = None,
    clean: np.ndarray | None = None,
    reading: np.ndarray | None = None,
    seed: int = DEFAULT_SEED,
    est_rt=None,
    est_inherit: int = 0,
    est_work: np.ndarray | None = None,
    live=None,
    cov_start: int = 7,
    estimates: np.ndarray | None = None,
    estimator_flags: int = 0,
    ctrl_rt=None,
    adcs_sm_runtime=None,
    obc_runtime=None,
    obc_work: np.ndarray | None = None,
    adcs_work: np.ndarray | None = None,
    ctrl_work: np.ndarray | None = None,
    default_ctrl_idx: int = 0,
    obc_every: int = 0,
    adcs_sm_every: int = 0,
    dt_base: float = 0.0,
    rw_enabled: np.ndarray | None = None,
    mtq_enabled: np.ndarray | None = None,
    base_wheel_max: np.ndarray | None = None,
    base_mtq_max: np.ndarray | None = None,
    sm_scalars: np.ndarray | None = None,
    last_ff_torque: np.ndarray | None = None,
    last_ff_q: np.ndarray | None = None,
    last_ff_w: np.ndarray | None = None,
    last_ref_torque: np.ndarray | None = None,
    ctrl_log_flags: int = 0,
    sensor_errors: SensorErrors | None = None,
    sample_idx: int = 0,
    orbit_rt: OrbitRuntime | None = None,
):
    """Delegate to the by-reference chunk closure built for ``p``."""
    return _make_integrate_adaptive_chunk(p)(
        y,
        f,
        t,
        h,
        initial_jd,
        tf,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        min_step=min_step,
        max_accepted_steps=max_accepted_steps,
        sample_interval=sample_interval,
        sensor_interval=sensor_interval,
        sensor_config=sensor_config,
        clean=clean,
        reading=reading,
        seed=seed,
        est_rt=est_rt,
        est_inherit=est_inherit,
        est_work=est_work,
        live=live,
        cov_start=cov_start,
        estimates=estimates,
        estimator_flags=estimator_flags,
        ctrl_rt=ctrl_rt,
        adcs_sm_runtime=adcs_sm_runtime,
        obc_runtime=obc_runtime,
        obc_work=obc_work,
        adcs_work=adcs_work,
        ctrl_work=ctrl_work,
        default_ctrl_idx=default_ctrl_idx,
        obc_every=obc_every,
        adcs_sm_every=adcs_sm_every,
        dt_base=dt_base,
        rw_enabled=rw_enabled,
        mtq_enabled=mtq_enabled,
        base_wheel_max=base_wheel_max,
        base_mtq_max=base_mtq_max,
        sm_scalars=sm_scalars,
        last_ff_torque=last_ff_torque,
        last_ff_q=last_ff_q,
        last_ff_w=last_ff_w,
        last_ref_torque=last_ref_torque,
        ctrl_log_flags=ctrl_log_flags,
        sensor_errors=sensor_errors,
        sample_idx=sample_idx,
        orbit_rt=orbit_rt,
    )


class CoupledDOP853Propagator:
    r"""Adaptive DOP853 for the same coupled dynamics as RK4.

    ``dt`` is the initial proposed step in seconds. ``max_step`` caps later
    accepted steps. Error is controlled with componentwise absolute tolerance
    and a common relative tolerance.

    :param dt: Initial proposed integration step size in seconds.
    :type dt: float
    :param rtol: Relative error tolerance.
    :type rtol: float
    :param atol: Absolute error tolerance (scalar or per-state array).
    :type atol: ArrayLike
    :param max_step: Maximum allowed step size in seconds.
    :type max_step: float
    :param min_step: Minimum allowed step size in seconds.
    :type min_step: float

    """

    def __init__(
        self,
        dt: float,
        rtol: float = 1e-9,
        atol: ArrayLike = 1e-12,
        max_step: float = np.inf,
        min_step: float = 1e-6,
    ) -> None:
        self.dt = float(dt)
        self.rtol = float(rtol)
        self.max_step = float(max_step)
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
        sensor_every: int = 0,
        seed: int = 0,
        estimator_flags: int = 0,
        ctrl_log_flags: int = 0,
    ) -> tuple[np.ndarray, ...]:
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
        sensor_rows = (
            split_duration(tf, self.dt)[0] // sensor_every + 1
            if sensor_every
            else 1
        )
        clean = np.full((sensor_rows, width), np.nan)
        reading = np.full_like(clean, np.nan)
        wheel_torque_limits = np.asarray(
            [w.max_torque for w in satellite.adcs.reaction_wheels], dtype=np.float64
        )
        bus_inertia = p.inertia.copy()
        for w_i in range(p.wheel_axes.shape[0]):
            bus_inertia -= p.wheel_inertias[w_i] * np.outer(
                p.wheel_axes[w_i], p.wheel_axes[w_i]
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
            p,
        ) = prepare_control_loop(
            satellite,
            p,
            wheel_torque_limits,
            bus_inertia,
        )
        if ctrl_rt.enabled and sensor_every == 0:
            raise ValueError(
                "ADCS controller requires sensor sampling (set adcs.N >= 1)"
            )
        live = est_table.allocate_live()
        cov_start, cov_width = est_table.record_layout()
        cov_extra = cov_width if cov_start != 7 else 0
        orbit_rt = prepare_orbit_runtime(
            getattr(satellite.adcs, "orbit_estimator", None),
            getattr(satellite.adcs, "use_estimated_orbit", True),
            satellite.adcs.sensors,
        )
        estimates = np.full(
            (sensor_rows, 96 + est_table.max_augmented_size + cov_extra), np.nan
        )
        if estimator_flags & EXPECTED_READING_FLAG:
            # One more column per fine Sun or Earth sensor, after everything else.
            expected_columns = np.full(
                (sensor_rows, expected_reading_width(sensor_config)), np.nan
            )
            estimates = np.hstack((estimates, expected_columns))
        if orbit_record_width(orbit_rt):
            # The orbit estimate always takes the last columns.
            orbit_columns = np.full(
                (sensor_rows, orbit_record_width(orbit_rt)), np.nan
            )
            estimates = np.hstack((estimates, orbit_columns))
        init_kind = int(est_rt.kinds[est_inherit])
        init_q = est_rt.quaternions[est_inherit] if init_kind else live.q
        init_n = int(est_rt.p_dims[est_inherit])
        init_p = (
            est_rt.covariances[est_inherit, : init_n * init_n].reshape(init_n, init_n)
            if init_kind and init_n > 0
            else np.empty((0, 0))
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
            init_kind,
            init_q,
            init_p,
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
        est_work = new_estimator_work()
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
            )
            last_ff_torque[:] = ff_t
            last_ff_q[:] = ff_q
            last_ff_w[:] = ff_w
            last_ref_torque[:] = ref_t

        has_sm = obc_every > 0 or adcs_sm_every > 0
        init_sm_trace = (
            np.full((1, 3), -1, dtype=np.int64)
            if has_sm
            else np.empty((0, 3), dtype=np.int64)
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
            if np.any(est_rt.kinds != 0) or orbit_rt.kind:
                result = (*result, clean, reading, estimates)
            elif sensor_every:
                result = (*result, clean, reading)
            return (*result, init_sm_trace, init_ctrl_log, init_cmd_wheel, init_cmd_dipole)

        if record_every is not None and (
            isinstance(record_every, bool)
            or record_every < 1
        ):
            raise ValueError("record_every must be a positive integer")
        sample_interval = 0.0 if record_every is None else record_every * self.dt

        t = 0.0
        h = min(self.dt, self.max_step)
        f = _derivative(y, state.orbit.julian_date, p)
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
                )
                bar.update(1)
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
                    ) = _integrate_adaptive_chunk(
                        y,
                        f,
                        t,
                        h,
                        state.orbit.julian_date,
                        tf,
                        p,
                        self.rtol,
                        atol,
                        self.max_step,
                        self.min_step,
                        progress_chunk_steps,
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
                    )
                    time_parts.append(times[1:])
                    state_parts.append(states[1:, :])
                    if has_sm:
                        sm_parts.append(sm_chunk[1:, :])
                    if ctrl_log_flags & 31:
                        ctrl_parts.append(ctrl_chunk[1:, :])
                    if ctrl_log_flags & 32:
                        wheel_parts.append(wheel_chunk[1:, :])
                    if ctrl_log_flags & 64:
                        dipole_parts.append(dipole_chunk[1:, :])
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
            if sample_interval and abs(times[-1] - tf) > GRID_RTOL * tf:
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
            if np.any(est_rt.kinds != 0) or orbit_rt.kind:
                result = (*result, clean, reading, estimates)
            elif sensor_every:
                result = (*result, clean, reading)
            if has_sm:
                result = (*result, sm_trace)
            if ctrl_log_flags:
                result = (*result, ctrl_log, cmd_wheel_log, cmd_dipole_log)
            return result

        (
            times,
            states,
            y,
            _,
            _,
            _,
            sm_trace,
            ctrl_log,
            cmd_wheel_log,
            cmd_dipole_log,
            _,
        ) = _integrate_adaptive_chunk(
            y,
            f,
            t,
            h,
            state.orbit.julian_date,
            tf,
            p,
            self.rtol,
            atol,
            self.max_step,
            self.min_step,
            2_147_483_647,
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
            0,
            orbit_rt,
        )
        if has_sm:
            sm_trace[0] = init_sm_trace[0]
        if ctrl_log_flags & 31:
            ctrl_log[0] = init_ctrl_log[0]
        if ctrl_log_flags & 32:
            cmd_wheel_log[0] = init_cmd_wheel[0]
        if ctrl_log_flags & 64:
            cmd_dipole_log[0] = init_cmd_dipole[0]
        if sample_interval and abs(times[-1] - tf) > GRID_RTOL * tf:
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
        if np.any(est_rt.kinds != 0) or orbit_rt.kind:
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
