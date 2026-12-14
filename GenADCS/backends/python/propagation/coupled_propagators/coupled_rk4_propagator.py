"""Fixed-step RK4 integration of the prepared coupled dynamics."""

import numpy as np
from numba import njit

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    live_trace,
    new_estimator_work,
    switch_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    OrbitRuntime,
    goal_state,
    orbit_record_width,
    orbit_tick,
    prepare_orbit_runtime,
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
from GenADCS.backends.python.hardware.satellite import Satellite
from GenADCS.backends.python.helpers.math.time._time_grid import split_duration
from GenADCS.backends.python.propagation._control_loop import (
    init_control_loop_state,
    prepare_control_loop,
    record_control_row,
    step_ctrl,
    step_obc_and_sm,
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
from ._coupled_dynamics import refresh_body_disturbances
from ._coupled_dynamics import refresh_runtime_in_place, runtime_key, runtime_type_key
from ._estimator_tick import (  # noqa: F401  (re-exported for the other loops)
    _estimator_actuator_state,
    _estimator_references,
    estimator_tick,
)
from ._state_layout import pack_state, unpack_state

# Keep the _Runtime re-export so existing Numba disk caches can be unpickled.


@njit(cache=True, nogil=True, inline="always")
def _rk4_step(y: np.ndarray, epoch_jd: float, dt: float, p: _Runtime) -> np.ndarray:
    k1 = _derivative(y, epoch_jd, p)
    trial = y + 0.5 * dt * k1
    k2 = _derivative(trial, epoch_jd + 0.5 * dt / SECONDS_PER_DAY, p)
    trial = y + 0.5 * dt * k2
    k3 = _derivative(trial, epoch_jd + 0.5 * dt / SECONDS_PER_DAY, p)
    trial = y + dt * k3
    k4 = _derivative(trial, epoch_jd + dt / SECONDS_PER_DAY, p)
    result = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    result[0:4] /= np.sqrt(np.dot(result[0:4], result[0:4]))
    if p.wheel_commands.size:
        _project_wheel_momentum(result, p)
    return result


_KERNEL_CACHE: dict = {}


def _make_integrate_chunk(p: _Runtime):
    """Build the chunk loop with the runtime captured by reference.

    A 62-field ``_Runtime`` passed by value is copied at every call
    boundary (array fields are reference-counted), which dominated the
    per-step cost. The closure reads the fields through its environment
    instead, and the inlined derivative chain flows straight through.
    """
    key = runtime_type_key(p)
    entry = _KERNEL_CACHE.get(key)
    if entry is not None:
        cached_p, cached = entry
        if cached_p is not p and runtime_key(cached_p) != runtime_key(p):
            refresh_runtime_in_place(cached_p, p)
        return cached

    @njit(cache=True, nogil=True)
    def integrate_chunk(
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
        est_rt,
        est_inherit: int,
        est_work: np.ndarray,
        live,
        cov_start: int,
        estimates: np.ndarray,
        estimator_flags: int,
        ctrl_rt,
        adcs_sm_runtime,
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
    ) -> np.ndarray:
        """Advance consecutive RK4 steps without returning to Python between them."""
        for row in range(start, start + count):
            elapsed_s = row * dt
            step_dt = remainder if row == full_steps else dt
            refresh_body_disturbances(p, seed, row)
            y = _rk4_step(y, initial_jd + elapsed_s / SECONDS_PER_DAY, step_dt, p)
            goal_y = y
            completed = row + 1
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
            if on_sensor:
                index = completed // sensor_every
                sample_sensors(
                    y,
                    jd_now,
                    p,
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
                    index,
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

    _KERNEL_CACHE[key] = (p, integrate_chunk)
    return integrate_chunk


@njit(cache=True, nogil=True)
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
    est_rt,
    est_inherit: int,
    est_work: np.ndarray,
    live,
    cov_start: int,
    estimates: np.ndarray,
    estimator_flags: int,
    ctrl_rt,
    adcs_sm_runtime,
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
) -> np.ndarray:
    """Advance consecutive RK4 steps without returning to Python between them."""
    for row in range(start, start + count):
        elapsed_s = row * dt
        step_dt = remainder if row == full_steps else dt
        refresh_body_disturbances(p, seed, row)
        y = _rk4_step(y, initial_jd + elapsed_s / SECONDS_PER_DAY, step_dt, p)
        goal_y = y
        completed = row + 1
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
        if on_sensor:
            index = completed // sensor_every
            sample_sensors(
                y,
                jd_now,
                p,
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
                index,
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
        self._configuration = None

    def reset_runtime(self) -> None:
        """Rebuild numerical parameters on the next step after configuration edits."""
        self._runtime = None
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
        sensor_every: int = 0,
        seed: int = 0,
        estimator_flags: int = 0,
        ctrl_log_flags: int = 0,
    ) -> tuple[np.ndarray, ...]:
        """Return elapsed seconds and numeric states for the complete interval.

        Numeric state columns are quaternion (0:4), body rates (4:7),
        inertial position (7:10), inertial velocity (10:13), and wheel momenta
        (13:).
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
        full_steps, remainder = split_duration(tf, self.dt)
        step_count = full_steps + int(remainder > 0.0)
        if (
            isinstance(record_every, bool)
            or record_every < 1
        ):
            raise ValueError("record_every must be a positive integer")
        sampled_steps = np.arange(0, step_count + 1, record_every, dtype=np.int64)
        terminal_extra = sampled_steps[-1] != step_count
        elapsed = np.minimum(sampled_steps.astype(np.float64) * self.dt, tf)
        if terminal_extra:
            elapsed = np.append(elapsed, tf)
        else:
            elapsed[-1] = tf
        output = np.empty((len(elapsed), y.size), dtype=np.float64)
        output[0, :] = y
        sensor_config = prepare_sensors(
            satellite.adcs.sensors if sensor_every else [], environment
        )
        sensor_errors = prepare_sensor_errors(
            satellite.adcs.sensors if sensor_every else [], self.dt * sensor_every, environment
        )
        width = max(1, int(np.sum(sensor_config[-2])))
        sensor_rows = full_steps // sensor_every + 1 if sensor_every else 1
        clean = np.full((sensor_rows, width), np.nan)
        reading = np.full_like(clean, np.nan)
        wheel_torque_limits = np.asarray(
            [w.max_torque for w in satellite.adcs.reaction_wheels], dtype=np.float64
        )
        bus_inertia = runtime.inertia.copy()
        for w_i in range(runtime.wheel_axes.shape[0]):
            bus_inertia -= runtime.wheel_inertias[w_i] * np.outer(
                runtime.wheel_axes[w_i], runtime.wheel_axes[w_i]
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
        ) = prepare_control_loop(satellite, runtime, wheel_torque_limits, bus_inertia)
        integrate_chunk = _make_integrate_chunk(runtime)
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
        # [loaded estimator table row, ADCS mode of the last switch]: a mode
        # change switches the estimator exactly once.
        est_work = new_estimator_work()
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
        sm_trace = (
            np.full((len(elapsed), 3), -1, dtype=np.int64)
            if (obc_every > 0 or adcs_sm_every > 0)
            else np.empty((0, 3), dtype=np.int64)
        )
        ctrl_log = (
            np.full((len(elapsed), 20), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 31)
            else np.empty((0, 20), dtype=np.float64)
        )
        cmd_wheel_log = (
            np.full((len(elapsed), runtime.wheel_commands.size), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 32)
            else np.empty((0, 0), dtype=np.float64)
        )
        cmd_dipole_log = (
            np.full((len(elapsed), runtime.dipole_commands.size), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 64)
            else np.empty((0, 0), dtype=np.float64)
        )
        est_idx = (
            adcs_sm_runtime.mode_default_estimator[active_adcs_mode]
            if adcs_sm_runtime.enabled
            else est_inherit
        )
        # The estimator of the initial mode starts from its own prior.
        switch_estimator(est_idx, active_adcs_mode, True, est_work, est_rt, live)
        if sensor_every:
            sample_sensors(
                y,
                state.orbit.julian_date,
                runtime,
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
            goal_y = goal_state(y, orbit)
            kind = estimator_tick(
                est_idx,
                active_adcs_mode,
                False,
                est_work,
                est_rt,
                live,
                y,
                state.orbit.julian_date,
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
                    state.orbit.julian_date,
                    self.dt * sensor_every,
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
                )
                last_ff_torque[:] = ff_t
                last_ff_q[:] = ff_q
                last_ff_w[:] = ff_w
                last_ref_torque[:] = ref_t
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
                sm_trace,
                ctrl_log,
                cmd_wheel_log,
                cmd_dipole_log,
                last_ff_torque,
                last_ff_q,
                last_ff_w,
                last_ref_torque,
            )

        if progress and step_count:
            from tqdm import tqdm

            with tqdm(total=1, desc="Compiling Numba kernels", unit="stage") as bar:
                integrate_chunk(
                    y,
                    state.orbit.julian_date,
                    self.dt,
                    full_steps,
                    remainder,
                    output,
                    0,
                    0,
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
                    last_ff_torque,
                    last_ff_q,
                    last_ff_w,
                    last_ref_torque,
                    ctrl_log_flags,
                    sm_trace,
                    ctrl_log,
                    cmd_wheel_log,
                    cmd_dipole_log,
                    sensor_errors,
                    orbit_rt,
                )
                bar.update(1)
            with tqdm(total=step_count, desc="Running Python (Numba)", unit="step") as bar:
                for start in range(0, step_count, progress_chunk_steps):
                    count = min(progress_chunk_steps, step_count - start)
                    y = integrate_chunk(
                        y,
                        state.orbit.julian_date,
                        self.dt,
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
                        last_ff_torque,
                        last_ff_q,
                        last_ff_w,
                        last_ref_torque,
                        ctrl_log_flags,
                        sm_trace,
                        ctrl_log,
                        cmd_wheel_log,
                        cmd_dipole_log,
                        sensor_errors,
                        orbit_rt,
                    )
                    bar.update(count)
        elif step_count:
            integrate_chunk(
                y,
                state.orbit.julian_date,
                self.dt,
                full_steps,
                remainder,
                output,
                0,
                step_count,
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
                last_ff_torque,
                last_ff_q,
                last_ff_w,
                last_ref_torque,
                ctrl_log_flags,
                sm_trace,
                ctrl_log,
                cmd_wheel_log,
                cmd_dipole_log,
                sensor_errors,
                orbit_rt,
            )
        base_out = (
            (elapsed, output, clean, reading, estimates)
            if np.any(est_rt.kinds != 0) or orbit_rt.kind
            else (elapsed, output, clean, reading)
            if sensor_every
            else (elapsed, output)
        )
        if obc_every > 0 or adcs_sm_every > 0:
            base_out = (*base_out, sm_trace)
        if ctrl_log_flags:
            base_out = (*base_out, ctrl_log, cmd_wheel_log, cmd_dipole_log)
        return base_out

    def step(
        self,
        state: State,
        satellite: Satellite,
        environment: Environment,
        dynamics: DynamicsConfig,
    ) -> State:
        if self._configuration != (id(satellite), id(environment), id(dynamics)):
            self._runtime = _prepare(satellite, environment, dynamics)
            self._configuration = (id(satellite), id(environment), id(dynamics))
        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("coupled runtime was not prepared")
        y = pack_state(state, runtime.wheel_commands.size)
        if runtime.wheel_commands.size:
            _project_wheel_momentum(y, runtime)
        # A single step holds the constant-torque and leak-force draw of
        # seed 0, step 0, like integrate() over one step.
        refresh_body_disturbances(runtime, 0, 0)
        result = _rk4_step(y, state.orbit.julian_date, self.dt, runtime)
        return unpack_state(result, state, self.dt)
