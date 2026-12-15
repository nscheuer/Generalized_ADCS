"""One estimator tick of the coupled loops: switch, update and record.

The RK4 and DOP853 loops call :func:`estimator_tick` at every sensor tick,
after the OBC and ADCS state machines have stepped, so a mode change switches
the estimator on the tick it happens (as in the C++ and Rust backends).
"""

import numpy as np
from numba import njit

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
    EST_AUGMENTED_MEKF,
    EST_AUGMENTED_SRUKF,
    EST_AUGMENTED_UKF,
    EST_NONE,
    prediction_interval,
    EstimatorTable,
    live_augmented,
    live_covariance,
    switch_estimator,
    update_augmented_estimator,
    update_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    EXPECTED_READING_FLAG,
    SensorConfig,
    attitude_references,
    count_missing_expected_readings,
    expected_reading_width,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)

from GenADCS.backends.python.propagation._sensor_history import history_index

from ._coupled_dynamics import RuntimeParameters as _Runtime


def allocate_estimates(
    rows: int,
    table: EstimatorTable,
    config: SensorConfig,
    record_missing: bool,
    orbit_width: int,
) -> tuple[int, np.ndarray]:
    """Return the covariance offset and the final estimate history in one allocation."""
    cov_start, cov_width = table.record_layout()
    # Include inactive modes. Both tick functions return before writing when
    # there is no estimator, but orbit_tick still receives a row at every tick.
    width = 0
    if any(table.kinds) or orbit_width:
        width = 96 + table.max_augmented_size
        if cov_start != 7:
            width += cov_width
        if record_missing:
            width += expected_reading_width(config)
        width += orbit_width  # Orbit data always occupies the last columns.
    return cov_start, np.full((rows, width), np.nan)


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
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


@njit(cache=True, nogil=True)
def estimator_tick(
    est_idx: int,
    mode: int,
    reset: bool,
    est_work: np.ndarray,
    est_rt,
    live,
    y: np.ndarray,
    jd: float,
    dt: float,
    p: _Runtime,
    sensor_config: SensorConfig,
    reading_row: np.ndarray,
    estimator_flags: int,
    estimates: np.ndarray,
    index: int,
    cov_start: int,
    orbit_pos: np.ndarray,
    orbit_width: int,
    history_every: int = 1,
) -> int:
    """Switch to table row ``est_idx``, update it with ``reading_row`` and record.

    Returns the estimator kind (0: none, nothing updated or recorded). The
    covariance is recorded row-major from column ``cov_start``: its first
    ``n**2`` columns, the rest of a wider layout staying NaN. Augmented
    states go to columns ``96:96 + aug_len`` and stay NaN while a plain
    filter runs. Measurement references and missing-reading counters use
    ``orbit_pos``, the estimated position when available and selected, or
    the true ``y[7:10]`` otherwise. The last ``orbit_width`` columns hold
    the orbit estimate and stay untouched. A plain filter predicts with the
    process model of its own row, ``est_rt.models[est_idx]``.
    """
    # Keep index on the physical sensor clock for callback timestamps.
    row = history_index(index, history_every, estimates.shape[0])
    kind = switch_estimator(est_idx, mode, reset, est_work, est_rt, live)
    changes = est_rt.thruster_changes
    if kind == EST_NONE:
        if changes.size:
            changes[0, 0] = 0
        return kind
    covariance = live_covariance(est_rt, live, est_idx)
    if kind == EST_AUGMENTED_MEKF or kind == EST_AUGMENTED_UKF or kind == EST_AUGMENTED_SRUKF:
        aug_state = live_augmented(est_rt, live, est_idx)
        aug_len = est_rt.aug_lens[est_idx]
        aug_meta = est_rt.aug_metas[est_idx]
        refs = _estimator_references(orbit_pos, jd, p, sensor_config, aug_meta)
        applied_t, wheel_h = _estimator_actuator_state(y, live.q, p, refs)
        update_augmented_estimator(
            live.q,
            live.w,
            aug_state,
            covariance,
            live.psd,
            est_rt.aug_psds[est_idx, :aug_len],
            aug_meta,
            est_rt.bias_maps[est_idx],
            est_rt.nom_inertias[est_idx],
            applied_t,
            wheel_h,
            dt,
            reading_row,
            sensor_config,
            references=refs,
            estimator_kind=kind,
            ukf_params=est_rt.ukf_params[est_idx],
            flags=estimator_flags,
            diagnostics=estimates[row, 43:78],
        )
        if estimator_flags & 4:
            estimates[row, 78:87] = covariance[:3, :3].ravel()
        if estimator_flags & 8:
            estimates[row, 87:96] = np.ascontiguousarray(covariance[3:6, 3:6]).ravel()
        if aug_len > 0:
            estimates[row, 96 : 96 + aug_len] = aug_state
        live.aug[:aug_len] = aug_state
    else:
        # The row's own process model: its propagation mode, inertia,
        # disturbance torques and control noise.
        model = est_rt.models[est_idx]
        dt, inputs = prediction_interval(
            changes, kind, live.q, live.w, covariance, live.psd,
            est_rt.ukf_params[est_idx], model, y, index * dt, jd, dt, p,
        )
        update_estimator(
            kind,
            live.q,
            live.w,
            covariance,
            live.psd,
            dt,
            reading_row,
            sensor_config,
            estimator_flags,
            y[:4],
            y[4:7],
            estimates[row, 43:],
            references=attitude_references(orbit_pos, jd, p, sensor_config),
            custom=live.custom,
            # Sensor samples lie on a uniform grid, including DOP853 stops.
            time_s=index * dt,
            ukf_params=est_rt.ukf_params[est_idx],
            weights=est_rt.weights[est_idx],
            memory=live.mem,
            model=model,
            inputs=inputs,
        )
    if changes.size:
        changes[0, 0] = 0
    # The update worked on contiguous copies; store the covariance back.
    n = covariance.shape[0]
    live.p[: n * n] = covariance.ravel()
    if estimator_flags & 1:
        estimates[row, :4] = live.q
    if estimator_flags & 2:
        estimates[row, 4:7] = live.w
    if estimator_flags & 1024:
        estimates[row, cov_start : cov_start + n * n] = covariance.ravel()
    if estimator_flags & EXPECTED_READING_FLAG:
        count_missing_expected_readings(
            kind,
            live.q,
            covariance,
            reading_row,
            orbit_pos,
            jd,
            p,
            sensor_config,
            # The orbit estimate keeps the last columns.
            estimates[:, : estimates.shape[1] - orbit_width],
            row,
            history_index(index - 1, history_every, estimates.shape[0]) if index else -1,
        )
    return kind
