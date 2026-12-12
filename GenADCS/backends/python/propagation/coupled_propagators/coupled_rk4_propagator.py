"""Fixed-step RK4 integration of the prepared coupled dynamics."""

import numpy as np
from numba import njit

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.magnetic_field_model.chaos8.chaos8 import (
    chaos8_field_inertial_tesla,
)
from GenADCS.backends.python.environment.magnetic_field_model.igrf14.igrf14 import (
    igrf14_field_inertial_tesla,
)
from GenADCS.backends.python.environment.magnetic_field_model.wmm.wmm import (
    wmm_field_inertial_tesla,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    prepare_augmented_estimator,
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
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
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
from GenADCS.backends.python.hardware.satellite import Satellite
from GenADCS.backends.python.propagation._control_loop import (
    init_control_loop_state,
    prepare_control_loop,
    record_control_row,
    step_control_and_sm,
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
from ._state_layout import pack_state, unpack_state

# Keep the _Runtime re-export so existing Numba disk caches can be unpickled.


@njit(cache=True)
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


@njit(cache=True)
def _estimator_references(pos: np.ndarray, jd: float, p: _Runtime, config: SensorConfig, aug_meta: np.ndarray) -> np.ndarray:
    refs = attitude_references(pos, jd, p, config)
    if aug_meta[3] == 1 and p.magnetic_kind != 0 and not np.any(config[0] == 1):
        if p.magnetic_kind == 1:
            refs[0] = igrf14_field_inertial_tesla(
                pos, jd, p.magnetic_times, p.magnetic_g, p.magnetic_h
            )
        elif p.magnetic_kind == 3:
            refs[0] = wmm_field_inertial_tesla(
                pos, jd, p.magnetic_times[0], p.magnetic_g, p.magnetic_h
            )
        else:
            refs[0] = chaos8_field_inertial_tesla(
                pos,
                jd,
                p.magnetic_times,
                p.magnetic_g,
                p.magnetic_h,
                p.magnetic_static_g,
                p.magnetic_static_h,
                p.magnetic_include_static,
            )
    return refs


@njit(cache=True)
def _estimator_actuator_state(
    y: np.ndarray,
    q_est: np.ndarray,
    p: _Runtime,
    references,
) -> tuple[np.ndarray, np.ndarray]:
    applied_torque = np.zeros(3)
    wheel_momentum = np.zeros(3)
    for w_i in range(p.wheel_commands.size):
        applied_torque += p.wheel_axes[w_i] * p.wheel_commands[w_i]
        wheel_momentum += p.wheel_axes[w_i] * y[13 + w_i]
    if p.dipole_commands.size > 0 and references is not None:
        mag_i = references[0]
        if np.all(np.isfinite(mag_i)):
            mtq_dipole = np.zeros(3)
            for m_i in range(p.dipole_commands.size):
                mtq_dipole += p.mtq_axes[m_i] * p.dipole_commands[m_i]
            applied_torque += np.cross(mtq_dipole, quaternion_to_dcm(q_est) @ mag_i)
    return applied_torque, wheel_momentum


@njit(cache=True)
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
    estimator_kind: int,
    estimate_q: np.ndarray,
    estimate_w: np.ndarray,
    estimate_p: np.ndarray,
    acceleration_psd: np.ndarray,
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
    aug_state: np.ndarray,
    aug_psd: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
    nom_inertia: np.ndarray,
    ukf_params: np.ndarray,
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
        if (
            sensor_every > 0
            and completed <= full_steps
            and completed % sensor_every == 0
        ):
            index = completed // sensor_every
            sample_sensors(
                y,
                initial_jd + completed * dt / SECONDS_PER_DAY,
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
                initial_jd + completed * dt / SECONDS_PER_DAY,
                dt * sensor_every,
                reading[index],
                sensor_config,
                estimates[index],
            )
            goal_y = goal_state(y, orbit)
            if estimator_kind in (6, 7, 8):
                refs = _estimator_references(orbit[0:3], initial_jd + completed * dt / SECONDS_PER_DAY, p, sensor_config, aug_meta)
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
                    references=attitude_references(orbit[0:3], initial_jd + completed * dt / SECONDS_PER_DAY, p, sensor_config),
                    ukf_params=ukf_params,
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
                    y[7:10],
                    initial_jd + completed * dt / SECONDS_PER_DAY,
                    p,
                    sensor_config,
                    # The orbit estimate keeps the last columns.
                    estimates[:, : estimates.shape[1] - orbit_record_width(orbit_rt)],
                    index,
                )
        on_obc = obc_every > 0 and completed <= full_steps and completed % obc_every == 0
        on_adcs = (
            adcs_sm_every > 0 and completed <= full_steps and completed % adcs_sm_every == 0
        )
        on_ctrl = (
            sensor_every > 0 and completed <= full_steps and completed % sensor_every == 0
        )
        if on_obc or on_adcs or (on_ctrl and ctrl_rt.enabled):
            r_idx = completed // sensor_every if sensor_every > 0 else 0
            dt_ctrl = dt * sensor_every if sensor_every > 0 else dt
            dt_obc = dt * obc_every if obc_every > 0 else dt
            cov_tr = np.trace(estimate_p) if estimator_kind else np.nan
            (
                sm_scalars[0],
                sm_scalars[1],
                sm_scalars[2],
                sm_scalars[3],
                sm_scalars[4],
                sm_scalars[5],
                ff_t,
                ff_q,
                ff_w,
                ref_t,
            ) = step_control_and_sm(
                y,
                completed * dt,
                initial_jd + completed * dt / SECONDS_PER_DAY,
                dt_ctrl,
                dt_obc,
                on_obc,
                on_adcs,
                on_ctrl,
                p,
                sensor_config,
                reading[r_idx],
                estimator_kind,
                estimate_q,
                estimate_w,
                ctrl_rt,
                adcs_sm_runtime,
                obc_runtime,
                obc_work,
                adcs_work,
                ctrl_work,
                default_ctrl_idx,
                int(sm_scalars[0]),
                int(sm_scalars[1]),
                int(sm_scalars[2]),
                int(sm_scalars[3]),
                int(sm_scalars[4]),
                int(sm_scalars[5]),
                rw_enabled,
                mtq_enabled,
                base_wheel_max,
                base_mtq_max,
                last_ff_torque,
                last_ff_q,
                last_ff_w,
                last_ref_torque,
                cov_tr,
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
        full_steps = int(np.floor(tf / self.dt))
        remainder = tf - full_steps * self.dt
        if remainder <= 1e-12 * max(1.0, tf):
            remainder = 0.0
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
            satellite.adcs.sensors if sensor_every else [], self.dt * sensor_every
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
        ) = prepare_control_loop(satellite, runtime, wheel_torque_limits, bus_inertia)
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
            if estimator_kind in (6, 7, 8):
                refs = _estimator_references(orbit[0:3], state.orbit.julian_date, runtime, sensor_config, aug_meta)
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
                    references=attitude_references(orbit[0:3], state.orbit.julian_date, runtime, sensor_config),
                    ukf_params=ukf_params,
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
                    runtime,
                    sensor_config,
                    # The orbit estimate keeps the last columns.
                    estimates[:, : estimates.shape[1] - orbit_record_width(orbit_rt)],
                    0,
                )
            if ctrl_rt.enabled:
                cov_tr = np.trace(estimate_p) if estimator_kind else np.nan
                (
                    sm_scalars[0],
                    sm_scalars[1],
                    sm_scalars[2],
                    sm_scalars[3],
                    sm_scalars[4],
                    sm_scalars[5],
                    ff_t,
                    ff_q,
                    ff_w,
                    ref_t,
                ) = step_control_and_sm(
                    y,
                    0.0,
                    state.orbit.julian_date,
                    self.dt * sensor_every,
                    self.dt * obc_every if obc_every > 0 else self.dt,
                    False,
                    False,
                    True,
                    runtime,
                    sensor_config,
                    reading[0],
                    estimator_kind,
                    estimate_q,
                    estimate_w,
                    ctrl_rt,
                    adcs_sm_runtime,
                    obc_runtime,
                    obc_work,
                    adcs_work,
                    ctrl_work,
                    default_ctrl_idx,
                    int(sm_scalars[0]),
                    int(sm_scalars[1]),
                    int(sm_scalars[2]),
                    int(sm_scalars[3]),
                    int(sm_scalars[4]),
                    int(sm_scalars[5]),
                    rw_enabled,
                    mtq_enabled,
                    base_wheel_max,
                    base_mtq_max,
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
                _integrate_chunk(
                    y,
                    state.orbit.julian_date,
                    self.dt,
                    full_steps,
                    remainder,
                    runtime,
                    output,
                    0,
                    0,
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
                    aug_state,
                    aug_psd,
                    aug_meta,
                    sensor_bias_map,
                    nom_inertia,
                    ukf_params,
                    sensor_errors,
                    orbit_rt,
                )
                bar.update(1)
            with tqdm(total=step_count, desc="Running Python (Numba)", unit="step") as bar:
                for start in range(0, step_count, progress_chunk_steps):
                    count = min(progress_chunk_steps, step_count - start)
                    y = _integrate_chunk(
                        y,
                        state.orbit.julian_date,
                        self.dt,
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
                        aug_state,
                        aug_psd,
                        aug_meta,
                        sensor_bias_map,
                        nom_inertia,
                        ukf_params,
                        sensor_errors,
                        orbit_rt,
                    )
                    bar.update(count)
        elif step_count:
            _integrate_chunk(
                y,
                state.orbit.julian_date,
                self.dt,
                full_steps,
                remainder,
                runtime,
                output,
                0,
                step_count,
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
                aug_state,
                aug_psd,
                aug_meta,
                sensor_bias_map,
                nom_inertia,
                ukf_params,
                sensor_errors,
                orbit_rt,
            )
        base_out = (
            (elapsed, output, clean, reading, estimates)
            if estimator_kind or orbit_rt.kind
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
