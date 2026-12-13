"""Adaptive coupled Dormand-Prince 8(5,3) propagation in Numba."""

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite
from GenADCS.backends.python.propagation._control_loop import (
    init_control_loop_state,
    prepare_control_loop,
    record_control_row,
    step_ctrl,
    step_obc_and_sm,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    prepare_augmented_estimator,
    prepare_determination_weights,
    prepare_estimator,
    prepare_ukf_params,
    switch_estimator,
    update_augmented_estimator,
    update_estimator,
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
from ._coupled_dynamics import (
    prepare_runtime as _prepare,
)
from ._coupled_dynamics import (
    project_wheel_momentum as _project_wheel_momentum,
)
from .coupled_rk4_propagator import (
    _estimator_actuator_state,
    _estimator_references,
)
from ._dop853_coefficients import E3, E5, A, B, C
from ._state_layout import pack_state, unpack_state

DEFAULT_SEED = 0


@njit(cache=True)
def _dop853_attempt(
    y: np.ndarray,
    f: np.ndarray,
    epoch_jd: float,
    h: float,
    p: _Runtime,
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


@njit(cache=True)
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


@njit(cache=True)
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
    estimate_q: np.ndarray | None = None,
    estimate_w: np.ndarray | None = None,
    estimate_p: np.ndarray | None = None,
    acceleration_psd: np.ndarray | None = None,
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
    aug_state: np.ndarray | None = None,
    aug_psd: np.ndarray | None = None,
    aug_meta: np.ndarray | None = None,
    sensor_bias_map: np.ndarray | None = None,
    nom_inertia: np.ndarray | None = None,
    sensor_errors: SensorErrors | None = None,
    sample_idx: int = 0,
) -> tuple[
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
]:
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
    # A chunk that ends on stop k passes k + 1 on. Past 2^20 stops,
    # t / sample_interval can round to the float below k, more than 1e-10 under
    # it, and this floor would then repeat stop k with a zero step.
    if sample_idx == 0 and sample_interval > 0.0:
        sample_idx = int(np.floor(t / sample_interval + 1e-10)) + 1
    next_sample = sample_idx * sample_interval if sample_interval > 0.0 else 0.0

    while t < tf and accepted < max_accepted_steps:
        remaining = tf - t
        step = min(h, max_step, remaining)
        if sample_interval > 0.0 and next_sample < tf:
            step = min(step, next_sample - t)
        f, event_step = _wheel_saturation_step(
            y, f, initial_jd + t / SECONDS_PER_DAY, p, rtol, atol
        )
        event_limited = event_step < step
        step = min(step, event_step)
        cut_short = step < h
        if step <= 0.0 or t + step == t:
            raise ValueError("DOP853 step is too small to advance simulation time")
        boundary_limited = (
            sample_interval > 0.0 and next_sample < tf and next_sample - t <= min_step
        )
        if (
            step < min_step
            and remaining > min_step
            and not boundary_limited
            and not event_limited
        ):
            raise ValueError("DOP853 reached min_step before satisfying tolerances")

        candidate, next_f, error = _dop853_attempt(
            y,
            f,
            initial_jd + t / SECONDS_PER_DAY,
            step,
            p,
            rtol,
            atol,
        )
        if not np.isfinite(error):
            raise ValueError("DOP853 produced a nonfinite error estimate")
        if error <= 1.0:
            hit_sample = (
                sample_interval > 0.0
                and abs((t + step) - next_sample) <= 1e-10 * max(1.0, next_sample)
            )
            t = min(next_sample, tf) if hit_sample else t + step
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
                est_idx = (
                    adcs_sm_runtime.mode_default_estimator[int(sm_scalars[2])]
                    if (
                        adcs_sm_runtime is not None
                        and adcs_sm_runtime.enabled
                        and sm_scalars is not None
                    )
                    else est_inherit
                )
                kind = est_rt.kinds[est_idx] if est_rt is not None else 0
                obc_interval = dt_base * obc_every if obc_every > 0 and dt_base > 0.0 else 0.0
                adcs_sm_interval = (
                    dt_base * adcs_sm_every if adcs_sm_every > 0 and dt_base > 0.0 else 0.0
                )
                on_obc = (
                    obc_interval > 0.0
                    and abs(t - np.round(t / obc_interval) * obc_interval)
                    < 1e-9 * max(1.0, t)
                )
                on_adcs_sm = (
                    adcs_sm_interval > 0.0
                    and abs(t - np.round(t / adcs_sm_interval) * adcs_sm_interval)
                    < 1e-9 * max(1.0, t)
                )
                stepped = False
                if on_obc or on_adcs_sm:
                    stepped = True
                    cov_tr = np.trace(estimate_p) if kind else np.nan
                    (
                        sm_scalars[1],
                        sm_scalars[2],
                        sm_scalars[3],
                        sm_scalars[4],
                        sm_scalars[5],
                    ) = step_obc_and_sm(
                        y,
                        t,
                        initial_jd + t / SECONDS_PER_DAY,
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
                        estimate_q,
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
                        cov_tr,
                    )
                if sensor_interval > 0.0:
                    assert clean is not None and reading is not None
                    assert sensor_config is not None
                    sensor_index = int(np.round(t / sensor_interval))
                    if sensor_index < clean.shape[0] and abs(
                        t - sensor_index * sensor_interval
                    ) < 1e-9 * max(1.0, t):
                        on_ctrl = True
                        sample_sensors(
                            y,
                            initial_jd + t / SECONDS_PER_DAY,
                            p,
                            sensor_config,
                            clean[sensor_index],
                            reading[sensor_index],
                            seed,
                            sensor_index,
                            sensor_errors,
                        )
                        assert est_rt is not None and est_work is not None
                        # The state machine may have switched mode above, so
                        # re-read the estimator for the new mode before the
                        # switch and update.
                        est_idx = (
                            adcs_sm_runtime.mode_default_estimator[int(sm_scalars[2])]
                            if (
                                adcs_sm_runtime is not None
                                and adcs_sm_runtime.enabled
                                and sm_scalars is not None
                            )
                            else est_inherit
                        )
                        reset_est = (
                            bool(adcs_sm_runtime.mode_reset_estimator[int(sm_scalars[2])])
                            if (
                                adcs_sm_runtime is not None
                                and adcs_sm_runtime.enabled
                                and sm_scalars is not None
                            )
                            else False
                        )
                        kind = switch_estimator(
                            est_idx,
                            est_work,
                            est_rt,
                            estimate_q,
                            estimate_w,
                            estimate_p,
                            acceleration_psd,
                            reset_est,
                        )
                        if kind in (6, 7, 8):
                            assert estimate_q is not None and estimate_w is not None
                            assert estimate_p is not None and acceleration_psd is not None
                            assert estimates is not None
                            assert aug_state is not None and aug_psd is not None
                            assert aug_meta is not None and sensor_bias_map is not None
                            assert nom_inertia is not None
                            refs = _estimator_references(
                                y[7:10],
                                initial_jd + t / SECONDS_PER_DAY,
                                p,
                                sensor_config,
                                aug_meta,
                            )
                            applied_t, wheel_h = _estimator_actuator_state(
                                y, estimate_q, p, refs
                            )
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
                                sensor_interval,
                                reading[sensor_index],
                                sensor_config,
                                references=refs,
                                estimator_kind=kind,
                                ukf_params=est_rt.ukf_params[est_idx],
                            )
                            if estimator_flags & 1:
                                estimates[sensor_index, :4] = estimate_q
                            if estimator_flags & 2:
                                estimates[sensor_index, 4:7] = estimate_w
                            if estimator_flags & 1024:
                                estimates[sensor_index, 7:43] = estimate_p[:6, :6].ravel()
                                cov_start = 96 + aug_state.size
                                estimates[sensor_index, cov_start : cov_start + estimate_p.size] = estimate_p.ravel()
                            if estimator_flags & 4:
                                estimates[sensor_index, 78:87] = estimate_p[:3, :3].ravel()
                            if estimator_flags & 8:
                                estimates[sensor_index, 87:96] = estimate_p[3:6, 3:6].ravel()
                            if aug_state.size > 0:
                                estimates[sensor_index, 96 : 96 + aug_state.size] = aug_state
                        elif kind:
                            assert estimate_q is not None and estimate_w is not None
                            assert estimate_p is not None and acceleration_psd is not None
                            assert estimates is not None
                            update_estimator(
                                kind,
                                estimate_q,
                                estimate_w,
                                estimate_p,
                                acceleration_psd,
                                sensor_interval,
                                reading[sensor_index],
                                sensor_config,
                                estimator_flags,
                                y[:4],
                                y[4:7],
                                estimates[sensor_index, 43:],
                                references=attitude_references(y[7:10], initial_jd + t / SECONDS_PER_DAY, p, sensor_config),
                                ukf_params=est_rt.ukf_params[est_idx],
                                weights=est_rt.weights[est_idx],
                            )
                            if estimator_flags & 1:
                                estimates[sensor_index, :4] = estimate_q
                            if estimator_flags & 2:
                                estimates[sensor_index, 4:7] = estimate_w
                            if estimator_flags & 1024:
                                if kind == 2:
                                    estimates[sensor_index, 96:145] = estimate_p.ravel()
                                else:
                                    estimates[sensor_index, 7:43] = estimate_p.ravel()
                        if kind and estimator_flags & EXPECTED_READING_FLAG:
                            assert estimate_q is not None and estimate_p is not None
                            assert estimates is not None
                            count_missing_expected_readings(
                                kind,
                                estimate_q,
                                estimate_p,
                                reading[sensor_index],
                                y[7:10],
                                initial_jd + t / SECONDS_PER_DAY,
                                p,
                                sensor_config,
                                estimates,
                                sensor_index,
                            )
                if on_ctrl and ctrl_rt.enabled:
                    stepped = True
                    reading_row = (
                        reading[sensor_index]
                        if (sensor_interval > 0.0 and sensor_index < reading.shape[0])
                        else reading[0]
                    )
                    (
                        sm_scalars[0],
                        ff_t,
                        ff_q,
                        ff_w,
                        ref_t,
                    ) = step_ctrl(
                        y,
                        t,
                        initial_jd + t / SECONDS_PER_DAY,
                        sensor_interval,
                        on_ctrl,
                        p,
                        sensor_config,
                        reading_row,
                        kind,
                        estimate_q,
                        estimate_w,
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
                    )
                    last_ff_torque[:] = ff_t
                    last_ff_q[:] = ff_q
                    last_ff_w[:] = ff_w
                    last_ref_torque[:] = ref_t
                if stepped and t < tf:
                    f = _derivative(y, initial_jd + t / SECONDS_PER_DAY, p)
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
                    next_sample = sample_idx * sample_interval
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
            satellite.adcs.sensors if sensor_every else [], self.dt * sensor_every
        )
        width = max(1, int(np.sum(sensor_config[-2])))
        sensor_rows = (
            int(np.floor(tf / (self.dt * sensor_every) + 1e-10)) + 1
            if sensor_every
            else 1
        )
        clean = np.full((sensor_rows, width), np.nan)
        reading = np.full_like(clean, np.nan)
        estimator_kind, estimate_q, estimate_w, estimate_p, acceleration_psd = (
            prepare_estimator(satellite.adcs.estimator)
        )
        # The t=0 OBC conditions see the initial estimate, as on the other
        # paths; the t=0 update below runs before the OBC init step here.
        estimate_q0 = estimate_q.copy()
        estimate_p0 = estimate_p.copy()
        aug_state, aug_psd, aug_meta, sensor_bias_map, nom_inertia = (
            prepare_augmented_estimator(
                satellite.adcs.estimator, satellite.adcs.sensors, p.inertia
            )
        )
        ukf_params = prepare_ukf_params(satellite.adcs.estimator)
        cov_extra = estimate_p.size if estimator_kind in (2, 6, 7, 8) else 0
        estimates = np.full((sensor_rows, 96 + aug_state.size + cov_extra), np.nan)
        if estimator_flags & EXPECTED_READING_FLAG:
            # One more column per fine Sun or Earth sensor, after everything else.
            expected_columns = np.full(
                (sensor_rows, expected_reading_width(sensor_config)), np.nan
            )
            estimates = np.hstack((estimates, expected_columns))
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
            if estimator_kind in (6, 7, 8):
                refs = _estimator_references(
                    y[7:10], state.orbit.julian_date, p, sensor_config, aug_meta
                )
                applied_t, wheel_h = _estimator_actuator_state(y, estimate_q, p, refs)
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
                    references=attitude_references(y[7:10], state.orbit.julian_date, p, sensor_config),
                    ukf_params=ukf_params,
                    weights=prepare_determination_weights(
                        satellite.adcs.estimator, len(satellite.adcs.sensors)
                    ),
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
                    y[7:10],
                    state.orbit.julian_date,
                    p,
                    sensor_config,
                    estimates,
                    0,
                )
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
            estimator_kind,
            estimate_q0,
            estimate_p0,
        )
        # Remembers the loaded estimator table entry so a state machine mode
        # change hot-swaps the estimator state exactly once.
        est_work = np.zeros(1, dtype=np.int64)
        est_work[0] = -1
        kind = estimator_kind
        if sensor_every:
            est_idx = (
                adcs_sm_runtime.mode_default_estimator[active_adcs_mode]
                if adcs_sm_runtime.enabled
                else est_inherit
            )
            if est_idx == est_inherit:
                # The live state already is this entry, updated at t=0 above.
                est_work[0] = est_idx
                kind = est_rt.kinds[est_idx]
            else:
                # The initial mode selects a different estimator than the one
                # that ran the t=0 update above; load its state and redo that
                # update from this estimator's own initial state.
                reset_est = (
                    bool(adcs_sm_runtime.mode_reset_estimator[active_adcs_mode])
                    if adcs_sm_runtime.enabled
                    else False
                )
                kind = switch_estimator(
                    est_idx,
                    est_work,
                    est_rt,
                    estimate_q,
                    estimate_w,
                    estimate_p,
                    acceleration_psd,
                    reset_est,
                )
                if kind and kind not in (6, 7, 8):
                    update_estimator(
                        kind,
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
                        references=attitude_references(y[7:10], state.orbit.julian_date, p, sensor_config),
                        ukf_params=est_rt.ukf_params[est_idx],
                        weights=est_rt.weights[est_idx],
                    )
                    if estimator_flags & 1:
                        estimates[0, :4] = estimate_q
                    if estimator_flags & 2:
                        estimates[0, 4:7] = estimate_w
                    if estimator_flags & 1024:
                        if kind == 2:
                            estimates[0, 96:145] = estimate_p.ravel()
                        else:
                            estimates[0, 7:43] = estimate_p.ravel()
                    if estimator_flags & EXPECTED_READING_FLAG:
                        count_missing_expected_readings(
                            kind,
                            estimate_q,
                            estimate_p,
                            reading[0],
                            y[7:10],
                            state.orbit.julian_date,
                            p,
                            sensor_config,
                            estimates,
                            0,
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
        dt_obc = self.dt * obc_every if obc_every else 0.0
        if obc_every > 0 or adcs_sm_every > 0:
            (
                sm_scalars[1],
                sm_scalars[2],
                sm_scalars[3],
                sm_scalars[4],
                sm_scalars[5],
            ) = step_obc_and_sm(
                y,
                0.0,
                state.orbit.julian_date,
                dt_obc,
                obc_every > 0,
                adcs_sm_every > 0,
                p,
                sensor_config,
                adcs_sm_runtime,
                obc_runtime,
                obc_work,
                adcs_work,
                kind,
                estimate_q,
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
                estimate_q,
                estimate_w,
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
            if np.any(est_rt.kinds != 0):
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
                    estimate_q,
                    estimate_w,
                    estimate_p,
                    acceleration_psd,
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
                    aug_state.copy(),
                    aug_psd,
                    aug_meta,
                    sensor_bias_map,
                    nom_inertia,
                    sensor_errors,
                    0,
                )
                bar.update(1)
            time_parts = [np.array([0.0])]
            state_parts = [y.reshape(1, y.size)]
            sm_parts = [init_sm_trace] if has_sm else []
            ctrl_parts = [init_ctrl_log] if (ctrl_log_flags & 31) else []
            wheel_parts = [init_cmd_wheel] if (ctrl_log_flags & 32) else []
            dipole_parts = [init_cmd_dipole] if (ctrl_log_flags & 64) else []
            main_step_count = int(np.ceil(tf / self.dt))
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
                        estimate_q,
                        estimate_w,
                        estimate_p,
                        acceleration_psd,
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
                        aug_state,
                        aug_psd,
                        aug_meta,
                        sensor_bias_map,
                        nom_inertia,
                        sensor_errors,
                        sample_idx,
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
                        main_step_count, int(np.floor(t / self.dt + 1e-12))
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
            if sample_interval and abs(times[-1] - tf) > 1e-10 * max(1.0, tf):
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
            if np.any(est_rt.kinds != 0):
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
            estimate_q,
            estimate_w,
            estimate_p,
            acceleration_psd,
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
            aug_state,
            aug_psd,
            aug_meta,
            sensor_bias_map,
            nom_inertia,
            sensor_errors,
            0,
        )
        if has_sm:
            sm_trace[0] = init_sm_trace[0]
        if ctrl_log_flags & 31:
            ctrl_log[0] = init_ctrl_log[0]
        if ctrl_log_flags & 32:
            cmd_wheel_log[0] = init_cmd_wheel[0]
        if ctrl_log_flags & 64:
            cmd_dipole_log[0] = init_cmd_dipole[0]
        if sample_interval and abs(times[-1] - tf) > 1e-10 * max(1.0, tf):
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
        if np.any(est_rt.kinds != 0):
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
