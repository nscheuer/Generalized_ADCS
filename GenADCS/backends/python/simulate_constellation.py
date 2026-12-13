"""Constellation simulation entry point for the Python (Numba) backend."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import math

from numba import njit
import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.shared.simulationresult import SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.record import record_samples
from GenADCS.backends.shared.validation import validate_simulation_config

from .config import DynamicsConfig
from .environment import Environment
from .hardware import Satellite
from .propagation._control_loop import (
    init_control_loop_state,
    prepare_control_loop,
    record_control_row,
    step_ctrl,
)
from .hardware.ADCS_subsystem.estimator.runtime import (
    prepare_augmented_estimator,
    prepare_determination_weights,
    prepare_estimator,
    prepare_ukf_params,
    update_augmented_estimator,
    update_estimator,
)
from .hardware.ADCS_subsystem.sensors.sensor_sampling import (
    EXPECTED_READING_FLAG,
    SENSOR_NAMES,
    attitude_references,
    count_missing_expected_readings,
    expected_reading_width,
    prepare_sensor_errors,
    prepare_sensors,
    sample_sensors,
    sensor_ticks,
)
from .helpers.input_output.resultsformat import ResultsFormat
from .helpers.random.philox import validate_seed
from .propagation.coupled_propagators.coupled_rk4_propagator import (
    CoupledRK4Propagator,
    _estimator_actuator_state,
    _estimator_references,
    _integrate_chunk,
    _prepare,
    _project_wheel_momentum,
    pack_state,
)
from .simulate import recorded_rows
from .solver import CoupledSolver, Solver
from .state import State

__all__ = ["simulate_constellation"]


@njit(cache=True)
def _integrate_constellation_chunk(
    ys,
    initial_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    runtimes,
    outputs,
    start: int,
    count: int,
    record_every: int,
    sensor_everys: np.ndarray,
    sensor_configs,
    cleans,
    readings,
    seeds: np.ndarray,
    est_rts,
    est_inherits: np.ndarray,
    est_works,
    estimate_qs,
    estimate_ws,
    estimate_ps,
    acceleration_psds,
    estimates_all,
    estimator_flags: int,
    ctrl_rts,
    adcs_sm_runtimes,
    obc_runtimes,
    obc_works,
    adcs_works,
    ctrl_works,
    default_ctrl_idxs: np.ndarray,
    obc_everys: np.ndarray,
    adcs_sm_everys: np.ndarray,
    rw_enableds,
    mtq_enableds,
    base_wheel_maxs,
    base_mtq_maxs,
    sm_scalars_all,
    last_ff_torques,
    last_ff_qs,
    last_ff_ws,
    last_ref_torques,
    ctrl_log_flags: int,
    sm_traces,
    ctrl_logs,
    cmd_wheel_logs,
    cmd_dipole_logs,
    aug_states,
    aug_psds,
    aug_metas,
    sensor_bias_maps,
    nom_inertias,
    sensor_errorss,
) -> None:
    """Advance all satellites synchronously inside a single Numba loop."""
    n_sats = len(ys)
    for row in range(start, start + count):
        for i in range(n_sats):
            y_next = _integrate_chunk(
                ys[i],
                initial_jd,
                dt,
                full_steps,
                remainder,
                runtimes[i],
                outputs[i],
                row,
                1,
                record_every,
                int(sensor_everys[i]),
                sensor_configs[i],
                cleans[i],
                readings[i],
                int(seeds[i]),
                est_rts[i],
                int(est_inherits[i]),
                est_works[i],
                estimate_qs[i],
                estimate_ws[i],
                estimate_ps[i],
                acceleration_psds[i],
                estimates_all[i],
                estimator_flags,
                ctrl_rts[i],
                adcs_sm_runtimes[i],
                obc_runtimes[i],
                obc_works[i],
                adcs_works[i],
                ctrl_works[i],
                int(default_ctrl_idxs[i]),
                int(obc_everys[i]),
                int(adcs_sm_everys[i]),
                rw_enableds[i],
                mtq_enableds[i],
                base_wheel_maxs[i],
                base_mtq_maxs[i],
                sm_scalars_all[i],
                last_ff_torques[i],
                last_ff_qs[i],
                last_ff_ws[i],
                last_ref_torques[i],
                ctrl_log_flags,
                sm_traces[i],
                ctrl_logs[i],
                cmd_wheel_logs[i],
                cmd_dipole_logs[i],
                aug_states[i],
                aug_psds[i],
                aug_metas[i],
                sensor_bias_maps[i],
                nom_inertias[i],
                sensor_errorss[i],
            )
            ys[i][:] = y_next


def _normalize_inputs(
    satellites: Satellite | Sequence[Satellite],
    dynamics: DynamicsConfig | Sequence[DynamicsConfig],
    states: Sequence[State],
) -> tuple[list[Satellite], list[DynamicsConfig], list[State]]:
    state_list = list(states)
    if not state_list:
        raise ValueError("states must be a nonempty sequence of State instances")
    n_sats = len(state_list)

    if isinstance(satellites, Satellite):
        sat_list = [satellites] * n_sats
    else:
        sat_list = list(satellites)
        if len(sat_list) != n_sats:
            raise ValueError(f"expected {n_sats} satellites to match states, got {len(sat_list)}")

    if isinstance(dynamics, DynamicsConfig):
        dyn_list = [dynamics] * n_sats
    else:
        dyn_list = list(dynamics)
        if len(dyn_list) != n_sats:
            raise ValueError(f"expected {n_sats} dynamics configs to match states, got {len(dyn_list)}")

    return sat_list, dyn_list, state_list


def simulate_constellation(
    satellites: Satellite | Sequence[Satellite],
    environment: Environment,
    dynamics: DynamicsConfig | Sequence[DynamicsConfig],
    states: Sequence[State],
    solver: CoupledSolver | Solver,
    backend: str = "Python",
    resultsformat: ResultsFormat | None = None,
    seed: int | np.integer = 0,
) -> SimulationResult:
    """Simulate a constellation of satellites synchronously.

    ``satellites`` and ``dynamics`` may each be a single instance (broadcast to
    all spacecraft) or a sequence matching ``states``.  ``backend`` may be
    ``"Python"``, ``"C"`` (also ``"cpp"``/``"C++"``), or ``"Rust"``.
    """
    backend = normalize_backend(backend)
    if backend == "C":
        from GenADCS.backends.cpp.simulate_constellation import (
            simulate_constellation as cpp_simulate_constellation,
        )

        return cpp_simulate_constellation(
            satellites,
            environment,
            dynamics,
            states,
            solver,
            backend=backend,
            resultsformat=resultsformat,
            seed=seed,
        )
    if backend == "Rust":
        from GenADCS.backends.rust.simulate_constellation import (
            simulate_constellation as rust_simulate_constellation,
        )

        return rust_simulate_constellation(
            satellites,
            environment,
            dynamics,
            states,
            solver,
            backend=backend,
            resultsformat=resultsformat,
            seed=seed,
        )
    if isinstance(solver, Solver):
        if solver.coupled is None:
            raise TypeError("simulate_constellation requires a CoupledSolver with CoupledRK4Propagator")
        solver = solver.coupled
    if not isinstance(solver, CoupledSolver) or not isinstance(solver.propagator, CoupledRK4Propagator):
        raise TypeError("simulate_constellation currently supports CoupledSolver(CoupledRK4Propagator(...))")

    sat_list, dyn_list, state_list = _normalize_inputs(satellites, dynamics, states)
    n_sats = len(sat_list)

    epoch_jd = float(state_list[0].orbit.julian_date)
    for idx, st in enumerate(state_list):
        if abs(float(st.orbit.julian_date) - epoch_jd) > 1e-12:
            raise ValueError(f"all states must share the same julian_date (sat {idx} differs)")

    for sat in sat_list:
        validate_simulation_config(sat, "Python")
        if isinstance(sat.adcs.N, bool) or sat.adcs.N < 1:
            raise ValueError("ADCSSubsystem.N must be a positive integer")

    if resultsformat is None:
        resultsformat = ResultsFormat()
    for sat in sat_list:
        if sat.adcs.estimator is not None and sat.adcs.estimator.record:
            resultsformat = replace(
                resultsformat, **{name: True for name in sat.adcs.estimator.record}
            )

    base_seed = int(validate_seed(seed))
    dt = float(solver.propagator.dt)
    tf = float(solver.tf)
    if not np.isfinite(tf) or tf < 0.0:
        raise ValueError("tf must be finite and nonnegative seconds")

    full_steps = int(np.floor(tf / dt))
    remainder = tf - full_steps * dt
    if remainder <= 1e-12 * max(1.0, tf):
        remainder = 0.0
    step_count = full_steps + int(remainder > 0.0)

    record_every = resultsformat.N
    if isinstance(record_every, bool) or record_every < 1:
        raise ValueError("resultsformat.N must be a positive integer")

    sampled_steps = np.arange(0, step_count + 1, record_every, dtype=np.int64)
    terminal_extra = sampled_steps[-1] != step_count
    elapsed = np.minimum(sampled_steps.astype(np.float64) * dt, tf)
    if terminal_extra:
        elapsed = np.append(elapsed, tf)
    else:
        elapsed[-1] = tf

    diagnostic_names = (
        "estimated_attitude",
        "estimated_rate",
        "estimated_attitude_covariance",
        "estimated_rate_covariance",
        "measurement_innovation",
        "measurement_innovation_covariance",
        "normalized_innovation_squared",
        "normalized_estimation_error_squared",
        "measurement_residual",
        "kalman_gain",
        "estimated_covariance",
        "expected_reading_missing",
    )
    estimator_flags = sum(
        1 << i for i, name in enumerate(diagnostic_names) if getattr(resultsformat, name)
    )
    ctrl_log_flags = (
        (1 if (resultsformat.goal_attitude or resultsformat.goal_rate) else 0)
        | (2 if resultsformat.feedforward_torque else 0)
        | (4 if resultsformat.feedforward_attitude else 0)
        | (8 if resultsformat.feedforward_rate else 0)
        | (16 if resultsformat.reference_torque else 0)
        | (32 if resultsformat.commanded_wheel_torque else 0)
        | (64 if resultsformat.commanded_magnetic_dipole else 0)
    )

    # Per-satellite workspaces
    ys, runtimes, outputs = [], [], []
    sensor_everys = np.zeros(n_sats, dtype=np.int64)
    sensor_configs, cleans, readings = [], [], []
    seeds = np.zeros(n_sats, dtype=np.int64)
    est_rts, est_inherits, est_works = [], np.zeros(n_sats, dtype=np.int64), []
    estimate_qs, estimate_ws, estimate_ps, acceleration_psds, estimates_all = [], [], [], [], []
    ctrl_rts, adcs_sm_runtimes, obc_runtimes = [], [], []
    obc_works, adcs_works, ctrl_works = [], [], []
    default_ctrl_idxs = np.zeros(n_sats, dtype=np.int64)
    obc_everys = np.zeros(n_sats, dtype=np.int64)
    adcs_sm_everys = np.zeros(n_sats, dtype=np.int64)
    rw_enableds, mtq_enableds, base_wheel_maxs, base_mtq_maxs = [], [], [], []
    sm_scalars_all = []
    last_ff_torques, last_ff_qs, last_ff_ws, last_ref_torques = [], [], [], []
    sm_traces, ctrl_logs, cmd_wheel_logs, cmd_dipole_logs = [], [], [], []
    aug_states, aug_psds, aug_metas, sensor_bias_maps, nom_inertias = [], [], [], [], []
    sensor_errorss = []

    for i, (sat, dyn, st) in enumerate(zip(sat_list, dyn_list, state_list)):
        rt = _prepare(sat, environment, dyn)
        y = pack_state(st, rt.wheel_commands.size)
        if rt.wheel_commands.size:
            _project_wheel_momentum(y, rt)
        out = np.empty((len(elapsed), y.size), dtype=np.float64)
        out[0, :] = y

        s_every = (
            sat.adcs.N
            if sat.adcs.sensors
            or sat.adcs.estimator is not None
            or sat.adcs.controller is not None
            or sat.adcs.state_machine is not None
            else 0
        )
        sensor_everys[i] = s_every
        s_cfg = prepare_sensors(sat.adcs.sensors if s_every else [], environment)
        s_err = prepare_sensor_errors(sat.adcs.sensors if s_every else [], dt * s_every)
        width = max(1, int(np.sum(s_cfg[-2])))
        s_rows = full_steps // s_every + 1 if s_every else 1
        clean = np.full((s_rows, width), np.nan)
        reading = np.full_like(clean, np.nan)
        sat_seed = int(validate_seed((base_seed + i * 0x9E3779B97F4A7C15) & 0x7FFF_FFFF_FFFF_FFFF))
        seeds[i] = sat_seed

        est_kind, est_q, est_w, est_p, acc_psd = prepare_estimator(sat.adcs.estimator)
        aug_state, aug_psd, aug_meta, s_bias_map, nom_inertia = prepare_augmented_estimator(
            sat.adcs.estimator, sat.adcs.sensors, rt.inertia
        )
        ukf_params = prepare_ukf_params(sat.adcs.estimator)
        cov_extra = est_p.size if est_kind in (2, 6, 7, 8) else 0
        estimates = np.full((s_rows, 96 + aug_state.size + cov_extra), np.nan)
        if estimator_flags & EXPECTED_READING_FLAG:
            # One more column per fine Sun or Earth sensor, after everything
            # else, matching the single-satellite propagators.
            estimates = np.hstack(
                (
                    estimates,
                    np.full((s_rows, expected_reading_width(s_cfg)), np.nan),
                )
            )

        wheel_torque_limits = np.asarray(
            [w.max_torque for w in sat.adcs.reaction_wheels], dtype=np.float64
        )
        bus_inertia = rt.inertia.copy()
        for w_i in range(rt.wheel_axes.shape[0]):
            bus_inertia -= rt.wheel_inertias[w_i] * np.outer(rt.wheel_axes[w_i], rt.wheel_axes[w_i])

        (
            ctrl_rt,
            adcs_sm_rt,
            obc_rt,
            def_ctrl_idx,
            obc_every,
            adcs_sm_every,
            rw_en,
            mtq_en,
            base_w_max,
            base_m_max,
            est_rt,
            est_inherit,
            rt,
        ) = prepare_control_loop(sat, rt, wheel_torque_limits, bus_inertia)
        if sat.adcs.state_machine is not None and any(
            m.estimator is not None for m in sat.adcs.state_machine.modes
        ):
            raise NotImplementedError(
                "per-mode estimator switching is not supported in constellation "
                "simulations; give each satellite one subsystem estimator"
            )
        # The t=0 update above already ran the subsystem estimator, so the
        # chunk kernel must not reload the table row over it.
        est_rts.append(est_rt)
        est_inherits[i] = est_inherit
        est_works.append(np.array([est_inherit], dtype=np.int64))

        (
            obc_work,
            adcs_work,
            ctrl_work,
            act_obc_mode,
            act_adcs_mode,
            act_adcs_goal,
            pend_cmd_mode,
            pend_cmd_goal,
        ) = init_control_loop_state(
            y,
            epoch_jd,
            dt,
            rt,
            s_cfg,
            ctrl_rt,
            adcs_sm_rt,
            obc_rt,
            obc_every,
            adcs_sm_every,
            rw_en,
            mtq_en,
            base_w_max,
            base_m_max,
            est_kind,
            est_q,
            est_p,
        )
        sm_scalars = np.array(
            [-1, act_obc_mode, act_adcs_mode, act_adcs_goal, pend_cmd_mode, pend_cmd_goal],
            dtype=np.int64,
        )
        last_ff_t = np.full(3, np.nan, dtype=np.float64)
        last_ff_q = np.full(4, np.nan, dtype=np.float64)
        last_ff_w = np.full(3, np.nan, dtype=np.float64)
        last_ref_t = np.full(3, np.nan, dtype=np.float64)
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
            np.full((len(elapsed), rt.wheel_commands.size), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 32)
            else np.empty((0, 0), dtype=np.float64)
        )
        cmd_dipole_log = (
            np.full((len(elapsed), rt.dipole_commands.size), np.nan, dtype=np.float64)
            if (ctrl_log_flags & 64)
            else np.empty((0, 0), dtype=np.float64)
        )

        if s_every:
            sample_sensors(y, epoch_jd, rt, s_cfg, clean[0], reading[0], sat_seed, 0, s_err)
            if est_kind in (6, 7, 8):
                refs = _estimator_references(y[7:10], epoch_jd, rt, s_cfg, aug_meta)
                applied_t, wheel_h = _estimator_actuator_state(y, est_q, rt, refs)
                update_augmented_estimator(
                    est_q, est_w, aug_state, est_p, acc_psd, aug_psd, aug_meta,
                    s_bias_map, nom_inertia, applied_t, wheel_h, 0.0, reading[0], s_cfg,
                    references=refs, estimator_kind=est_kind, ukf_params=ukf_params,
                )
                if estimator_flags & 1:
                    estimates[0, :4] = est_q
                if estimator_flags & 2:
                    estimates[0, 4:7] = est_w
                if estimator_flags & 1024:
                    estimates[0, 7:43] = est_p[:6, :6].ravel()
                    cov_start = 96 + aug_state.size
                    estimates[0, cov_start : cov_start + est_p.size] = est_p.ravel()
                if estimator_flags & 4:
                    estimates[0, 78:87] = est_p[:3, :3].ravel()
                if estimator_flags & 8:
                    estimates[0, 87:96] = est_p[3:6, 3:6].ravel()
                if aug_state.size > 0:
                    estimates[0, 96 : 96 + aug_state.size] = aug_state
            elif est_kind:
                update_estimator(
                    est_kind, est_q, est_w, est_p, acc_psd, 0.0, reading[0], s_cfg,
                    estimator_flags, y[:4], y[4:7], estimates[0, 43:],
                    references=attitude_references(y[7:10], epoch_jd, rt, s_cfg),
                    ukf_params=ukf_params,
                    weights=prepare_determination_weights(
                        sat.adcs.estimator, len(sat.adcs.sensors)
                    ),
                )
                if estimator_flags & 1:
                    estimates[0, :4] = est_q
                if estimator_flags & 2:
                    estimates[0, 4:7] = est_w
                if estimator_flags & 1024:
                    if est_kind == 2:
                        estimates[0, 96:145] = est_p.ravel()
                    else:
                        estimates[0, 7:43] = est_p.ravel()
            if est_kind and estimator_flags & EXPECTED_READING_FLAG:
                count_missing_expected_readings(
                    est_kind, est_q, est_p, reading[0], y[7:10], epoch_jd,
                    rt, s_cfg, estimates, 0,
                )
            if ctrl_rt.enabled:
                (
                    sm_scalars[0], ff_t, ff_q, ff_w, ref_t,
                ) = step_ctrl(
                    y, 0.0, epoch_jd, dt * s_every, True, rt, s_cfg, reading[0],
                    est_kind, est_q, est_w, ctrl_rt, adcs_sm_rt, ctrl_work,
                    def_ctrl_idx, int(sm_scalars[0]), int(sm_scalars[2]), int(sm_scalars[3]),
                    last_ff_t, last_ff_q, last_ff_w, last_ref_t,
                )
                last_ff_t[:] = ff_t
                last_ff_q[:] = ff_q
                last_ff_w[:] = ff_w
                last_ref_t[:] = ref_t

        if obc_every > 0 or adcs_sm_every > 0 or ctrl_log_flags:
            record_control_row(
                0, y, epoch_jd, rt, adcs_sm_rt, obc_every, adcs_sm_every,
                int(sm_scalars[1]), int(sm_scalars[2]), int(sm_scalars[3]),
                ctrl_log_flags, sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log,
                last_ff_t, last_ff_q, last_ff_w, last_ref_t,
            )

        ys.append(y)
        runtimes.append(rt)
        outputs.append(out)
        sensor_configs.append(s_cfg)
        cleans.append(clean)
        readings.append(reading)
        estimate_qs.append(est_q)
        estimate_ws.append(est_w)
        estimate_ps.append(est_p)
        acceleration_psds.append(acc_psd)
        estimates_all.append(estimates)
        ctrl_rts.append(ctrl_rt)
        adcs_sm_runtimes.append(adcs_sm_rt)
        obc_runtimes.append(obc_rt)
        obc_works.append(obc_work)
        adcs_works.append(adcs_work)
        ctrl_works.append(ctrl_work)
        default_ctrl_idxs[i] = def_ctrl_idx
        obc_everys[i] = obc_every
        adcs_sm_everys[i] = adcs_sm_every
        rw_enableds.append(rw_en)
        mtq_enableds.append(mtq_en)
        base_wheel_maxs.append(base_w_max)
        base_mtq_maxs.append(base_m_max)
        sm_scalars_all.append(sm_scalars)
        last_ff_torques.append(last_ff_t)
        last_ff_qs.append(last_ff_q)
        last_ff_ws.append(last_ff_w)
        last_ref_torques.append(last_ref_t)
        sm_traces.append(sm_trace)
        ctrl_logs.append(ctrl_log)
        cmd_wheel_logs.append(cmd_wheel_log)
        cmd_dipole_logs.append(cmd_dipole_log)
        aug_states.append(aug_state)
        aug_psds.append(aug_psd)
        aug_metas.append(aug_meta)
        sensor_bias_maps.append(s_bias_map)
        nom_inertias.append(nom_inertia)
        sensor_errorss.append(s_err)

    chunk_args = (
        tuple(ys), epoch_jd, dt, full_steps, remainder, tuple(runtimes), tuple(outputs),
    )
    tail_args = (
        record_every, sensor_everys, tuple(sensor_configs), tuple(cleans), tuple(readings),
        seeds, tuple(est_rts), est_inherits, tuple(est_works),
        tuple(estimate_qs), tuple(estimate_ws), tuple(estimate_ps),
        tuple(acceleration_psds), tuple(estimates_all), estimator_flags,
        tuple(ctrl_rts), tuple(adcs_sm_runtimes), tuple(obc_runtimes),
        tuple(obc_works), tuple(adcs_works), tuple(ctrl_works),
        default_ctrl_idxs, obc_everys, adcs_sm_everys,
        tuple(rw_enableds), tuple(mtq_enableds), tuple(base_wheel_maxs), tuple(base_mtq_maxs),
        tuple(sm_scalars_all), tuple(last_ff_torques), tuple(last_ff_qs), tuple(last_ff_ws),
        tuple(last_ref_torques), ctrl_log_flags,
        tuple(sm_traces), tuple(ctrl_logs), tuple(cmd_wheel_logs), tuple(cmd_dipole_logs),
        tuple(aug_states), tuple(aug_psds), tuple(aug_metas),
        tuple(sensor_bias_maps), tuple(nom_inertias),
        tuple(sensor_errorss),
    )

    if solver.progress and step_count:
        from tqdm import tqdm

        chunk = max(1, int(solver.progress_chunk_steps))
        with tqdm(total=1, desc="Compiling Numba constellation kernels", unit="stage") as bar:
            _integrate_constellation_chunk(*chunk_args, 0, 0, *tail_args)
            bar.update(1)
        with tqdm(total=step_count, desc=f"Integrating {n_sats} satellites", unit="step") as bar:
            for start in range(0, step_count, chunk):
                count = min(chunk, step_count - start)
                _integrate_constellation_chunk(*chunk_args, start, count, *tail_args)
                bar.update(count)
    else:
        _integrate_constellation_chunk(*chunk_args, 0, step_count, *tail_args)

    sat_results: dict[str, SatelliteResult] = {}
    on_grid = recorded_rows(elapsed, dt, resultsformat.N)
    times_out = elapsed[on_grid]

    for i, (sat, dyn) in enumerate(zip(sat_list, dyn_list)):
        s_every = int(sensor_everys[i])
        counts, starts = sensor_configs[i][-2:]
        sensor_rows: dict[str, np.ndarray] = {}
        ticks = sensor_ticks(times_out, dt, s_every)
        for kind, name in enumerate(SENSOR_NAMES):
            width = counts[kind]
            for suffix, source in (
                ("_clean", cleans[i] if s_every else None),
                ("_reading", readings[i] if s_every else None),
            ):
                values = np.full((len(times_out), width), np.nan)
                if source is not None:
                    for row_idx, tick in enumerate(ticks):
                        if 0 <= tick < source.shape[0]:
                            values[row_idx] = source[tick, starts[kind] : starts[kind] + width]
                sensor_rows[name + suffix] = values

        # Estimate diagnostics, sliced like the single-satellite Python, C++
        # and Rust backends record them.
        est_kind_i = prepare_estimator(sat.adcs.estimator)[0]
        if sat.adcs.estimator is not None:
            est_p_i = estimate_ps[i]
            aug_state_i = aug_states[i]
            if est_kind_i in (6, 7, 8):
                # Augmented: the full covariance follows the augmented state.
                cov_start = 96 + aug_state_i.size
                cov_stop = cov_start + est_p_i.size
            elif est_kind_i == 2:
                # EKF: the 7x7 quaternion covariance sits after the
                # diagnostics, which start at column 43.
                cov_start, cov_stop = 96, 96 + est_p_i.size
            else:
                cov_start, cov_stop = 7, 7 + est_p_i.size
            est_all = estimates_all[i]
            slices_est = [
                ("estimated_attitude", 0, 4),
                ("estimated_rate", 4, 7),
                ("estimated_covariance", cov_start, cov_stop),
                ("estimated_attitude_covariance", 78, 87),
                ("estimated_rate_covariance", 87, 96),
                ("measurement_innovation", 43, 46),
                ("measurement_innovation_covariance", 46, 55),
                ("normalized_innovation_squared", 55, 56),
                ("normalized_estimation_error_squared", 56, 57),
                ("measurement_residual", 57, 60),
                ("kalman_gain", 60, 78),
                # One column per fine Sun or Earth sensor, after everything else.
                (
                    "expected_reading_missing",
                    est_all.shape[1] - expected_reading_width(sensor_configs[i]),
                    est_all.shape[1],
                ),
            ]
            if est_kind_i in (6, 7, 8):
                aug_meta_i = aug_metas[i]
                n_bias = int(aug_meta_i[0])
                slices_est.append(("estimated_sensor_biases", 96, 96 + n_bias))
                if aug_meta_i[1] == 1:
                    idx_j = int(aug_meta_i[2])
                    slices_est.append(("estimated_inertia", 96 + idx_j, 96 + idx_j + 6))
                if aug_meta_i[3] == 1:
                    idx_d = int(aug_meta_i[4])
                    slices_est.append(
                        ("estimated_residual_dipole", 96 + idx_d, 96 + idx_d + 3)
                    )
                if aug_meta_i[5] == 1:
                    idx_t = int(aug_meta_i[6])
                    slices_est.append(
                        ("estimated_external_torque", 96 + idx_t, 96 + idx_t + 3)
                    )
            for name, start, stop in slices_est:
                if not getattr(resultsformat, name, False):
                    continue
                values = np.full((len(times_out), stop - start), np.nan)
                for row_idx, tick in enumerate(ticks):
                    if 0 <= tick < est_all.shape[0]:
                        values[row_idx] = est_all[tick, start:stop]
                sensor_rows[name] = values
        else:
            # No estimator at all: record the requested estimate diagnostics
            # as NaN at the standard (MEKF) widths, but only when a core
            # estimate field is requested. This mirrors the C++ backend,
            # whose sampler allocates the estimate columns only when one of
            # the five core fields is present (otherwise record() raises
            # "requires an estimator").
            core_estimate_fields = (
                "estimated_attitude",
                "estimated_rate",
                "estimated_covariance",
                "estimated_attitude_covariance",
                "estimated_rate_covariance",
            )
            if any(getattr(resultsformat, name, False) for name in core_estimate_fields):
                for name, width in (
                    ("estimated_attitude", 4),
                    ("estimated_rate", 3),
                    ("estimated_covariance", 36),
                    ("estimated_attitude_covariance", 9),
                    ("estimated_rate_covariance", 9),
                    ("measurement_innovation", 3),
                    ("measurement_innovation_covariance", 9),
                    ("normalized_innovation_squared", 1),
                    ("normalized_estimation_error_squared", 1),
                    ("measurement_residual", 3),
                    ("kalman_gain", 18),
                ):
                    if getattr(resultsformat, name, False):
                        sensor_rows[name] = np.full((len(times_out), width), np.nan)
                if getattr(resultsformat, "expected_reading_missing", False):
                    sensor_rows["expected_reading_missing"] = np.full(
                        (len(times_out), expected_reading_width(sensor_configs[i])), np.nan
                    )

        if getattr(resultsformat, "obc_mode", False):
            sensor_rows["obc_mode"] = sm_traces[i][on_grid, 0:1].astype(np.float64)
        if getattr(resultsformat, "adcs_mode", False):
            sensor_rows["adcs_mode"] = sm_traces[i][on_grid, 1:2].astype(np.float64)
        if getattr(resultsformat, "adcs_goal", False):
            sensor_rows["adcs_goal"] = sm_traces[i][on_grid, 2:3].astype(np.float64)

        single = record_samples(
            times_out,
            outputs[i][on_grid],
            resultsformat,
            sat,
            environment,
            dyn,
            epoch_jd,
            "Python",
            sensor_rows,
        )
        sat_results[f"sat_{i:03d}"] = single.satellites["sat_000"]

    return SimulationResult(
        epoch_jd=epoch_jd,
        N=resultsformat.N,
        backend="Python",
        satellites=sat_results,
    )
