"""Constellation simulation entry point for the Python (Numba) backend."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from typing import Any, cast

import numpy as np
from numba import config, literal_unroll, njit, typed, typeof

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.wheel_speed import sample_wheel_speeds
from GenADCS.backends.shared.constellation import constellation_epoch, member_threads
from GenADCS.backends.shared.montecarlo import _noise_seed  # pyright: ignore[reportPrivateUsage] -- shared Monte Carlo seed helper.
from GenADCS.backends.shared.montecarlo_model import SatelliteWithDipole
from GenADCS.backends.shared.onboard_inputs import (
    FleetInputs,
    flight_view,
    member_inputs,
    member_scope,
)
from GenADCS.backends.shared.preparation import prepare_run, run_options
from GenADCS.backends.shared.simulationresult import SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult.record import (
    check_fleet_biases,
    drop_unrequested_fields,
    fleet_member_biases,
    record_samples,
    with_actuator_logs,
)
from GenADCS.backends.shared.simulationresult.resultsformat import (
    fleet_results_format,
    with_orbit_record,
)
from GenADCS.backends.shared.space_weather import (
    fleet_weather_checked,
    warn_if_constellation_leaves_space_weather,
)
from GenADCS.backends.shared.validation import (
    member_estimator_models,
    normalize_model_satellites,
    warn_if_initial_wheel_momentum_clipped,
    warn_if_j_gravity_unused,
    warn_if_mekf_step_unreliable,
    warn_if_tf_off_record_grid,
    warn_if_thruster_wildcard,
)

from .config import DynamicsConfig
from .environment import Environment
from .hardware import Satellite
from .hardware.ADCS_subsystem.actuators.reaction_wheel import max_torque_limits
from .hardware.ADCS_subsystem.controllers.runtime import ControllerRuntime
from .hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    goal_state,
    missing_goal_orbit,
    orbit_record_width,
    orbit_tick_py,
    prepare_orbit_runtime,
)
from .hardware.ADCS_subsystem.estimator.runtime import (
    EstimatorRuntime,
    new_estimator_work,
    switch_estimator,
)
from .hardware.ADCS_subsystem.sensors.sensor_sampling import (
    SensorConfig,
    prepare_sensor_errors,
    prepare_sensors,
    sample_sensors_py,
    sensor_ticks,
)
from .helpers.input_output.resultsformat import ResultsFormat
from .helpers.math.time._time_grid import recorded_elapsed, split_duration
from .helpers.random.philox import validate_seed
from .propagation import CoupledDOP853Propagator
from .propagation._control_loop import (
    allocate_control_logs,
    init_control_loop_state,
    model_bus_inertia,
    prepare_control_loop,
    record_control_row_py,
    step_ctrl_py,
)
from .propagation._sensor_history import history_rows, history_stride
from .propagation.coupled_propagators._coupled_dynamics import (
    SIGNAL_CHUNK_STEPS,
    check_integration_state,
    refresh_body_disturbances,
)
from .propagation.coupled_propagators._estimator_tick import allocate_estimates
from .propagation.coupled_propagators.coupled_rk4_propagator import (
    CoupledRK4Propagator,
    _integrate_chunk,
    _prepare,
    _project_wheel_momentum,
    _stage_runtime,  # pyright: ignore[reportPrivateUsage] -- stage runtime shared with the coupled propagators.
    estimator_tick_py,
    integrate_rk4_chunk_py,
    new_feedforward,
    pack_state,
)
from .simulate import (
    _log_flags,
    _record_attitude_estimates,
    _record_controls,
    _record_orbit_estimates,
    _record_sensors,
    recorded_rows,
    simulate,
    thruster_enabled_rows,
)
from .solver import CoupledSolver, Solver
from .state import State

# Tests patch ``sample_sensors`` on this module to prove fleet validation runs
# before any member starts. ``_initial_tick`` therefore calls the module
# global (the Python dispatcher); later ticks run inside the Numba chunk and
# call ``sample_sensors_py`` directly.
sample_sensors = sample_sensors_py

__all__ = ["simulate_constellation"]


def _custom_groups(members: list[Any]) -> tuple[tuple[Any, ...], np.ndarray]:
    """Group like Numba signatures without changing the tick order."""
    groups = {}
    route = np.empty((len(members), 2), dtype=np.int64)
    for i, member in enumerate(members):
        # With JIT off a single Python list can hold any mix of layouts.
        key = None if config.DISABLE_JIT else typeof(member)
        if key not in groups:
            groups[key] = (len(groups), typed.List())
        index, group = groups[key]
        route[i] = index, len(group)
        group.append(member)
    return tuple(group for _, group in groups.values()), route


@njit(cache=True, nogil=True)
def _integrate_custom_chunk(groups, route, stride, start, count):
    """Visit custom laws in time order, breaking ties in satellite order."""
    for row in range(start, start + count, stride):
        size = min(stride, start + count - row)
        for i in range(len(route)):
            # Only distinct runtime types are unrolled, never the fleet size.
            index = 0
            for group in literal_unroll(groups):
                if index == route[i, 0]:
                    head, tail = group[route[i, 1]]
                    head[0][:] = _integrate_chunk(*head, row, size, *tail)
                index += 1  # noqa: SIM113 - Numba must unroll the heterogeneous tuple directly.


def _integrate_constellation_chunk(
    members: Sequence[tuple[tuple[Any, ...], tuple[Any, ...]]],
    start: int,
    count: int,
    pool: ThreadPoolExecutor | None = None,
    own: int | None = None,
) -> None:
    """Advance each member by ``count`` integration steps from ``start``.

    Numba specialises the compiled kernel for individual member types,
    avoiding a separate signature for every fleet size and member mix.
    With a thread ``pool`` the members run side by side, except that member
    ``own`` stays on the calling thread. The first failure in member order
    is raised, as without threads.
    """

    cast(Any, _integrate_chunk)

    def run(i: int) -> None:
        head, tail = members[i]
        head[0][:] = integrate_rk4_chunk_py(head, tail, start, count)

    if pool is None:
        for i in range(len(members)):
            run(i)
        return
    jobs: dict[int, Future[None]] = {
        i: pool.submit(run, i) for i in range(len(members)) if i != own
    }
    failures: dict[int, BaseException] = {}
    if own is not None:
        try:
            run(own)
        except Exception as exc:  # noqa: BLE001 -- raised below in member order
            failures[own] = exc
    wait(jobs.values())
    for i, job in jobs.items():
        if (error := job.exception()) is not None:
            failures[i] = error
    if failures:
        raise failures[min(failures)]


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
            raise ValueError(
                f"expected {n_sats} dynamics configs to match states, got {len(dyn_list)}"
            )

    return sat_list, dyn_list, state_list


def _simulate_native(
    backend: str,
    satellites: Satellite | Sequence[Satellite],
    environment: Environment,
    dynamics: DynamicsConfig | Sequence[DynamicsConfig],
    states: Sequence[State],
    solver: CoupledSolver | Solver,
    resultsformat: ResultsFormat | None,
    seed: int,
    onboard_inputs: FleetInputs,
    native_kwargs: dict[str, Any],
) -> SimulationResult:
    """Hand the whole constellation to the C++ (``"C"``) or Rust backend."""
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
            onboard_inputs=onboard_inputs,
            **native_kwargs,
        )
    from GenADCS.backends.rust.simulate_constellation import (
        simulate_constellation as rust_simulate_constellation,  # pyright: ignore[reportUnknownVariableType] -- untyped wrapper.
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
        onboard_inputs=onboard_inputs,
        **native_kwargs,
    )


def _select_solver(solver: object) -> tuple[CoupledSolver | Solver, float, bool]:
    """Return the solver that runs, its base step and whether RK4 runs the fleet together."""
    if isinstance(solver, Solver) and solver.coupled is not None:
        solver = solver.coupled
    if isinstance(solver, Solver):
        if solver.orbital is None or solver.attitude is None:
            raise TypeError("split simulation requires orbital and attitude solvers")
        return solver, solver.orbital.dt, False
    # The configured types are not enforced at run time.
    propagator: object = solver.propagator if isinstance(solver, CoupledSolver) else None
    if isinstance(solver, CoupledSolver) and isinstance(
        propagator, (CoupledRK4Propagator, CoupledDOP853Propagator)
    ):
        return solver, solver.dt, isinstance(propagator, CoupledRK4Propagator)
    raise TypeError("simulate_constellation requires coupled RK4, DOP853 or a split Solver")


def _prepare_member_runs(
    sat_list: list[Satellite],
    dyn_list: list[DynamicsConfig],
    model_list: list[Any],
    overrides: list[Any],
    environment: Environment,
    configured_solver: CoupledSolver | Solver,
    resultsformat: ResultsFormat,
    backend: str,
    synchronous: bool,
) -> list[list[tuple[Any, Any]]]:
    """Check every member's configuration and collect its estimator models."""
    entries_by_satellite: list[list[tuple[Any, Any]]] = []
    for sat, dyn, model, pairs in zip(sat_list, dyn_list, model_list, overrides, strict=True):
        entries_by_satellite.append(
            prepare_run(
                sat,
                environment,
                dyn,
                configured_solver,
                resultsformat,
                backend,
                model,
                pairs,
            )
        )
        # Other solvers delegate to simulate(), which issues its own warning.
        if synchronous:
            warn_if_mekf_step_unreliable(sat, configured_solver)
        if isinstance(sat.adcs.N, bool) or sat.adcs.N < 1:
            raise ValueError("ADCSSubsystem.N must be a positive integer")
        if sat.adcs.state_machine is not None and any(
            m.estimator is not None for m in sat.adcs.state_machine.modes
        ):
            raise NotImplementedError(
                "per-mode estimator switching is not supported in constellation "
                "simulations; give each satellite one subsystem estimator"
            )
    return entries_by_satellite


def _prepare_members(
    sat_list: list[Satellite],
    dyn_list: list[DynamicsConfig],
    state_list: list[State],
    model_list: list[Any],
    entries_by_satellite: list[list[tuple[Any, Any]]],
    inputs: Sequence[Any],
    environment: Environment,
    dt: float,
    base_seed: int,
    synchronous: bool,
) -> tuple[np.ndarray, list[tuple[np.ndarray, int, SensorConfig, Any, Any, Any]]]:
    """Prepare every member's runtime, sensors and control loop; returns the seeds.

    The whole fleet is checked before any member is sampled or controlled.
    Only the synchronous RK4 loop keeps the prepared members.
    """
    seeds = np.empty(len(sat_list), dtype=np.uint64)
    prepared: list[tuple[np.ndarray, int, SensorConfig, Any, Any, Any]] = []
    for i, (sat, dyn, st) in enumerate(zip(sat_list, dyn_list, state_list, strict=True)):
        rt = _prepare(sat, environment, dyn)
        if synchronous:
            # Other solvers delegate to simulate(), which issues its own warning.
            warn_if_initial_wheel_momentum_clipped(sat, st)
            warn_if_thruster_wildcard(sat)
        y = pack_state(st, rt.wheel_commands.size)
        if rt.wheel_commands.size:
            _project_wheel_momentum(y, rt)
        check_integration_state(y, rt.radius)
        model_sat = None if model_list[i] is sat else model_list[i]
        entry_models = entries_by_satellite[i]

        flight = flight_view(sat, inputs[i], i)
        s_every = (
            sat.adcs.N
            if sat.adcs.sensors
            or getattr(flight, "_wheel_speed_config", None) is not None
            or sat.adcs.estimator is not None
            or sat.adcs.controller is not None
            or sat.adcs.state_machine is not None
            else 0
        )
        s_cfg = prepare_sensors(sat.adcs.sensors if s_every else [], environment)
        s_err = prepare_sensor_errors(
            sat.adcs.sensors if s_every else [], dt * s_every, environment
        )

        sat_seed = validate_seed(_noise_seed(base_seed, i))
        seeds[i] = sat_seed

        wheel_torque_limits = max_torque_limits(sat.adcs.reaction_wheels)
        bus_inertia = model_bus_inertia(rt)

        control = prepare_control_loop(
            flight,
            rt,
            wheel_torque_limits,
            bus_inertia,
            s_cfg,
            environment,
            model_sat,
            entry_models
            if model_sat is not None or any(model is not None for _, model in entry_models)
            else None,
            member=i,
        )
        orbit_rt = prepare_orbit_runtime(
            getattr(sat.adcs, "orbit_estimator", None),
            getattr(flight.adcs, "use_estimated_orbit", True),
            (model_sat if model_sat is not None else sat).adcs.sensors,
            flight,
            model_sat,
        )
        if synchronous:
            prepared.append((y, s_every, s_cfg, s_err, control, orbit_rt))
    return seeds, prepared


def _simulate_each_member(
    sat_list: list[Satellite],
    dyn_list: list[DynamicsConfig],
    state_list: list[State],
    model_list: list[Any],
    overrides: list[Any],
    inputs: Sequence[Any],
    environment: Environment,
    configured_solver: CoupledSolver | Solver,
    requested_format: ResultsFormat,
    seeds: np.ndarray,
    epoch_jd: float,
    record_every: int,
) -> SimulationResult:
    """Run one complete simulate() per member, in input order.

    Single simulations own their workspaces. The whole fleet was checked
    before any estimator or controller receives its first tick.
    """
    satellites_out: dict[str, SatelliteResult] = {}
    for i, (sat, dyn, st, model) in enumerate(
        zip(sat_list, dyn_list, state_list, model_list, strict=True)
    ):
        member_format = with_orbit_record(requested_format, sat)
        with (
            member_scope(i),
            fleet_weather_checked(environment, st),
            fleet_member_biases(sat, member_format),
        ):
            single = simulate(
                sat,
                environment,
                dyn,
                st,
                configured_solver,
                resultsformat=member_format,
                seed=seeds[i],
                model_satellite=model,
                estimator_models=overrides[i],
                onboard_inputs=inputs[i],
            )
        satellites_out[f"sat_{i:03d}"] = single.satellites["sat_000"]
    return SimulationResult(
        epoch_jd=epoch_jd, N=record_every, backend="Python", satellites=satellites_out
    )


class _Member:
    """One spacecraft's compiled-loop arguments and the records read back after it."""

    def __init__(
        self,
        kernel: tuple[tuple[Any, ...], tuple[Any, ...]],
        s_every: int,
        history_every: int,
        s_cfg: SensorConfig,
        clean: np.ndarray,
        reading: np.ndarray,
        est_table: Any,
        estimates: np.ndarray,
        live: Any,
        ctrl_rt: ControllerRuntime,
        obc_rt: Any,
        orbit_rt: Any,
        output: np.ndarray,
        logs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        self.kernel = kernel
        self.s_every = s_every
        self.history_every = history_every
        self.s_cfg = s_cfg
        self.clean = clean
        self.reading = reading
        self.est_table = est_table
        self.estimates = estimates
        self.live = live
        self.ctrl_rt = ctrl_rt
        self.obc_rt = obc_rt
        self.orbit_rt = orbit_rt
        self.output = output
        self.sm_trace, self.ctrl_log, self.cmd_wheel_log, self.cmd_dipole_log = logs

    def is_custom(self) -> bool:
        """Custom laws and live OBC sessions keep their tick order and thread.

        Check the prepared tables so selectable modes count too.
        """
        return bool(
            len(self.ctrl_rt.custom.kernels)
            or len(self.live.custom.kernels)
            or len(self.ctrl_rt.custom.pointing_kernels)
            or self.obc_rt.session_times.size
        )


def _initial_tick(
    y: np.ndarray,
    epoch_jd: float,
    dt: float,
    s_every: int,
    rt: Any,
    s_cfg: SensorConfig,
    clean: np.ndarray,
    reading: np.ndarray,
    sat_seed: np.uint64,
    s_err: Any,
    orbit_rt: Any,
    estimates: np.ndarray,
    estimator_flags: int,
    cov_start: int,
    est_idx: int,
    mode: int,
    est_rt: Any,
    est_work: np.ndarray,
    live: Any,
    ctrl_rt: ControllerRuntime,
    adcs_sm_rt: Any,
    ctrl_work: np.ndarray,
    def_ctrl_idx: int,
    sm_scalars: np.ndarray,
    feedforward: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Sample, estimate and control at t = 0, as the single-satellite propagators do."""
    last_ff_t, last_ff_q, last_ff_w, last_ref_t = feedforward
    sample_sensors(y, epoch_jd, rt, s_cfg, clean[0], reading[0], sat_seed, 0, s_err)
    sample_wheel_speeds(orbit_rt.wheels, y, sat_seed, 0, 0.0)
    orbit = orbit_tick_py(orbit_rt, y, epoch_jd, 0.0, reading[0], s_cfg, estimates[0])
    est_kind = estimator_tick_py(
        est_idx,
        mode,
        False,
        est_work,
        est_rt,
        live,
        y,
        epoch_jd,
        0.0,
        rt,
        s_cfg,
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
        ) = step_ctrl_py(
            y,
            0.0,
            epoch_jd,
            dt * s_every,
            True,
            rt,
            s_cfg,
            reading[0],
            est_kind,
            live.q,
            live.w,
            ctrl_rt,
            adcs_sm_rt,
            ctrl_work,
            def_ctrl_idx,
            int(sm_scalars[0]),
            int(sm_scalars[2]),
            int(sm_scalars[3]),
            last_ff_t,
            last_ff_q,
            last_ff_w,
            last_ref_t,
            goal_state(y, orbit),
            missing_goal_orbit(orbit_rt),
            orbit_rt=orbit_rt,
            est_work=est_work,
            loaded_kind=est_rt.kinds[est_idx],
        )
        last_ff_t[:] = ff_t
        last_ff_q[:] = ff_q
        last_ff_w[:] = ff_w
        last_ref_t[:] = ref_t


def _init_member(
    prepared: tuple[np.ndarray, int, SensorConfig, Any, Any, Any],
    sat: Satellite,
    sat_seed: np.uint64,
    epoch_jd: float,
    dt: float,
    full_steps: int,
    remainder: float,
    rows: int,
    record_every: int,
    estimator_flags: int,
    ctrl_log_flags: int,
) -> _Member:
    """Allocate one member's workspaces and run its tick at t = 0."""
    y, s_every, s_cfg, s_err, control, orbit_rt = prepared
    out = np.empty((rows, y.size), dtype=np.float64)
    out[0, :] = y
    width = max(1, int(np.sum(s_cfg[-2])))
    history_every = history_stride(s_every, record_every)
    s_rows = history_rows(full_steps, s_every, history_every)
    clean = np.full((s_rows, width), np.nan)
    reading = np.full_like(clean, np.nan)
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
        est_table,
        rt,
    ) = control
    live = est_table.allocate_live(rt.wheel_commands.size)
    cov_start, estimates = allocate_estimates(
        s_rows,
        est_table,
        s_cfg,
        estimator_flags,
        orbit_record_width(orbit_rt),
    )
    # [loaded table row, ADCS mode of the last switch].
    est_work = new_estimator_work(getattr(sat, "obc", None))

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
        cast(EstimatorRuntime, est_rt),
        cast(int, est_inherit),
        orbit_rt,
    )
    sm_scalars = np.array(
        [-1, act_obc_mode, act_adcs_mode, act_adcs_goal, pend_cmd_mode, pend_cmd_goal],
        dtype=np.int64,
    )
    feedforward = new_feedforward()
    logs = allocate_control_logs(
        rows,
        rt.wheel_commands.size,
        rt.dipole_commands.size,
        obc_every > 0 or adcs_sm_every > 0,
        ctrl_log_flags,
    )

    # The estimator of the initial mode starts from its own prior, as in
    # the single-satellite propagators.
    est_idx = (
        adcs_sm_rt.mode_default_estimator[act_adcs_mode] if adcs_sm_rt.enabled else est_inherit
    )
    switch_estimator(est_idx, act_adcs_mode, True, est_work, est_rt, live)
    if rt.disturbance_factors.shape[0]:
        refresh_body_disturbances(rt, cast(int, sat_seed), 0)
    if s_every:
        _initial_tick(
            y,
            epoch_jd,
            dt,
            s_every,
            rt,
            s_cfg,
            clean,
            reading,
            sat_seed,
            s_err,
            orbit_rt,
            estimates,
            estimator_flags,
            cov_start,
            est_idx,
            act_adcs_mode,
            est_rt,
            est_work,
            live,
            ctrl_rt,
            adcs_sm_rt,
            ctrl_work,
            def_ctrl_idx,
            sm_scalars,
            feedforward,
        )

    if obc_every > 0 or adcs_sm_every > 0 or ctrl_log_flags:
        record_control_row_py(
            0,
            y,
            epoch_jd,
            rt,
            adcs_sm_rt,
            obc_every,
            adcs_sm_every,
            int(sm_scalars[1]),
            int(sm_scalars[2]),
            int(sm_scalars[3]),
            ctrl_log_flags,
            *logs,
            *feedforward,
        )

    # Name lookup is complete. Keep labels out of the compiled signature
    # so varying mode counts do not create a layout per spacecraft.
    adcs_sm_rt = adcs_sm_rt._replace(mode_names=(), goal_names=())
    obc_rt = obc_rt._replace(mode_names=())
    kernel = (
        (y, epoch_jd, dt, full_steps, remainder, rt, out),
        (
            record_every,
            int(s_every),
            s_cfg,
            clean,
            reading,
            sat_seed,
            est_rt,
            int(est_inherit),
            est_work,
            live,
            int(cov_start),
            estimates,
            estimator_flags,
            ctrl_rt,
            adcs_sm_rt,
            obc_rt,
            obc_work,
            adcs_work,
            ctrl_work,
            int(def_ctrl_idx),
            int(obc_every),
            int(adcs_sm_every),
            rw_en,
            mtq_en,
            base_w_max,
            base_m_max,
            sm_scalars,
            *feedforward,
            ctrl_log_flags,
            *logs,
            s_err,
            orbit_rt,
            int(history_every),
            _stage_runtime(rt),
        ),
    )
    return _Member(
        kernel,
        s_every,
        history_every,
        s_cfg,
        clean,
        reading,
        est_table,
        estimates,
        live,
        ctrl_rt,
        obc_rt,
        orbit_rt,
        out,
        logs,
    )


def _integrate_members(
    members: list[_Member], solver: CoupledSolver | Solver, step_count: int
) -> None:
    """Advance every member through all steps, in chunks Python can interrupt.

    Custom laws run in time order, with simultaneous ticks in satellite order.
    The other members run on one thread each.
    """
    kernels = [m.kernel for m in members]
    # Custom laws may share a callback or the thread's random stream.
    # A live OBC needs the same thread that owns its command session.
    custom = {i for i, m in enumerate(members) if m.is_custom()}
    if len(custom) > 1:
        # An interval (start, end] this long contains at most one distinct
        # sensor tick time, even when a progress chunk starts off-grid.
        stride = math.gcd(*(int(members[i].s_every) for i in custom))
        groups, route = _custom_groups([m for i, m in enumerate(kernels) if i in custom])
        independent = [m for i, m in enumerate(kernels) if i not in custom]
    else:
        stride, groups, route, independent = 0, (), None, kernels
    independent_members = cast(Sequence[tuple[tuple[Any, ...], tuple[Any, ...]]], independent)

    # A single custom member stays on this thread, whose random stream its
    # compiled law may use. Without Numba the threads would only take turns.
    own = next(iter(custom)) if len(custom) == 1 else None
    threads = 1 if cast(Any, config).DISABLE_JIT else member_threads(len(independent_members))

    def advance(start: int, count: int) -> None:
        if threads > 1:
            _integrate_constellation_chunk(independent_members, start, count, pool, own)
        elif independent_members:
            _integrate_constellation_chunk(independent_members, start, count)
        if groups:
            _integrate_custom_chunk(groups, route, stride, start, count)

    with ThreadPoolExecutor(threads) if threads > 1 else nullcontext() as pool:
        if solver.progress and step_count:
            from tqdm import tqdm

            chunk = max(1, int(solver.progress_chunk_steps))
            with tqdm(total=1, desc="Compiling Numba constellation kernels", unit="stage") as bar:
                advance(0, 0)
                bar.update(1)
            with tqdm(
                total=step_count, desc=f"Integrating {len(members)} satellites", unit="step"
            ) as bar:
                for start in range(0, step_count, chunk):
                    count = min(chunk, step_count - start)
                    advance(start, count)
                    bar.update(count)
        else:
            # Return from Numba periodically so Python can deliver pending Ctrl-C.
            for start in range(0, step_count, SIGNAL_CHUNK_STEPS):
                count = min(SIGNAL_CHUNK_STEPS, step_count - start)
                advance(start, count)


def _member_result(
    member: _Member,
    sat: Satellite,
    dyn: DynamicsConfig,
    environment: Environment,
    resultsformat: ResultsFormat,
    requested_format: ResultsFormat,
    on_grid: np.ndarray,
    times_out: np.ndarray,
    epoch_jd: float,
    dt: float,
    seed: int,
    ctrl_log_flags: int,
) -> SatelliteResult:
    """Record one member's states, sensors, estimates and control logs."""
    s_every = int(member.s_every)
    ticks = sensor_ticks(times_out, dt, s_every)
    ticks //= member.history_every
    sensor_rows = _record_sensors(
        resultsformat,
        member.s_cfg,
        ticks,
        member.clean if s_every else None,
        member.reading if s_every else None,
    )

    if len(member.est_table.kinds) > 1:
        _record_attitude_estimates(
            sensor_rows,
            resultsformat,
            member.estimates,
            ticks,
            member.est_table,
            member.s_cfg,
            orbit_record_width(member.orbit_rt),
        )

    sm_trace = member.sm_trace
    if getattr(resultsformat, "obc_mode", False):
        sensor_rows["obc_mode"] = sm_trace[on_grid, 0:1].astype(np.float64)
    if getattr(resultsformat, "adcs_mode", False):
        sensor_rows["adcs_mode"] = sm_trace[on_grid, 1:2].astype(np.float64)
    if getattr(resultsformat, "adcs_goal", False):
        sensor_rows["adcs_goal"] = sm_trace[on_grid, 2:3].astype(np.float64)
    # Integration collects the union of logs. Each member needs only its own.
    member_format = with_orbit_record(
        with_actuator_logs(requested_format, sat, environment, "Python"), sat
    )
    if member_format.thruster_enabled and sm_trace.shape[0]:
        sensor_rows["thruster_enabled"] = thruster_enabled_rows(
            sm_trace[on_grid, 3], len(sat.adcs.thrusters)
        )

    if getattr(sat.adcs, "orbit_estimator", None) is not None:
        _record_orbit_estimates(sensor_rows, member_format, member.estimates, ticks)
    if ctrl_log_flags:
        _record_controls(
            sensor_rows,
            member_format,
            on_grid,
            member.ctrl_log,
            member.cmd_wheel_log,
            member.cmd_dipole_log,
        )
    single = record_samples(
        times_out,
        member.output[on_grid],
        member_format,
        sat,
        environment,
        dyn,
        epoch_jd,
        "Python",
        sensor_rows,
        seed=seed,
        dt=dt,
    )
    return single.satellites["sat_000"]


@records_configuration(constellation=True)
def simulate_constellation(
    satellites: Satellite | Sequence[Satellite],
    environment: Environment,
    dynamics: DynamicsConfig | Sequence[DynamicsConfig],
    states: Sequence[State],
    solver: CoupledSolver | Solver,
    backend: str = "Python",
    resultsformat: ResultsFormat | None = None,
    seed: int | np.integer = 0,
    model_satellites: Satellite
    | SatelliteWithDipole
    | Sequence[Satellite | SatelliteWithDipole | None]
    | None = None,
    estimator_models: Sequence[Any] | None = None,
    *,
    onboard_inputs: FleetInputs = None,
) -> SimulationResult:
    """Simulate a constellation of satellites with a shared epoch and recording grid.

    ``satellites`` and ``dynamics`` may each be a single instance (broadcast to
    all spacecraft) or a sequence matching ``states``.  ``backend`` may be
    ``"Python"``, ``"C"`` (also ``"cpp"``), or ``"Rust"`` (also ``"rust"``).

    Coupled RK4 advances members together except for native fleets with
    per-estimator overrides, which use one native solver per member.
    Python custom controllers and
    estimators run in time order, with simultaneous ticks in satellite order.
    DOP853 and split solvers run one complete simulation per member in input
    order. Keep custom state and random streams independent across members.
    Python constellations support one subsystem attitude estimator per member.

    Other members run on one thread each, up to the number of processors, and
    the results do not depend on that number. Members run one after another
    inside Monte Carlo workers, and in Python when Numba compilation is off.

    Requested estimates and diagnostics are sampled on each member's sensor
    ticks and are NaN between ticks. Control commands hold their last values
    on the output grid until the next update.

    ``model_satellites`` (one, broadcast, or one per state; ``None`` entries
    allowed) is the hardware each spacecraft's controller and estimator
    assume, as ``model_satellite`` in :func:`simulate`. For ``estimator_models``
    pass one mapping or iterable of pairs per spacecraft, in state order.
    A ``None`` entry keeps that spacecraft's default. An explicit
    ``(estimator, None)`` pair selects its physical hardware.
    """
    backend, seed = run_options(backend, seed)
    native_kwargs: dict[str, Any] = (
        {} if model_satellites is None else {"model_satellites": model_satellites}
    )
    if estimator_models is not None:
        native_kwargs["estimator_models"] = estimator_models
    if backend in ("C", "Rust"):
        return _simulate_native(
            backend,
            satellites,
            environment,
            dynamics,
            states,
            solver,
            resultsformat,
            seed,
            onboard_inputs,
            native_kwargs,
        )
    configured_solver = solver
    solver, dt, synchronous = _select_solver(solver)

    sat_list, dyn_list, state_list = _normalize_inputs(satellites, dynamics, states)
    n_sats = len(sat_list)
    inputs = member_inputs(onboard_inputs, n_sats)
    model_list = normalize_model_satellites(model_satellites, sat_list)
    overrides = member_estimator_models(estimator_models, n_sats)

    epoch_jd = constellation_epoch(state_list)
    warn_if_constellation_leaves_space_weather(
        environment, dyn_list, epoch_jd, solver, satellites=sat_list
    )
    if synchronous:
        warn_if_j_gravity_unused(environment, dyn_list, solver)

    resultsformat = fleet_results_format(resultsformat, sat_list)
    entries_by_satellite = _prepare_member_runs(
        sat_list,
        dyn_list,
        model_list,
        overrides,
        environment,
        configured_solver,
        resultsformat,
        backend,
        synchronous,
    )

    check_fleet_biases(resultsformat, sat_list, entries_by_satellite)
    # The AOCS force and torque fields are rebuilt from the actuator logs.
    requested_format = resultsformat
    if synchronous:
        for sat in sat_list:
            resultsformat = cast(
                ResultsFormat, with_actuator_logs(resultsformat, sat, environment, "Python")
            )

    if solver.tf is None or not np.isfinite(solver.tf) or solver.tf < 0.0:
        raise ValueError("tf must be finite and nonnegative seconds")
    tf = float(solver.tf)

    record_every = resultsformat.N
    if isinstance(record_every, bool) or record_every < 1:
        raise ValueError("resultsformat.N must be a positive integer")
    # Other solvers delegate to simulate(), which issues its own warning.
    if synchronous:
        warn_if_tf_off_record_grid(solver, resultsformat)

    estimator_flags, ctrl_log_flags = _log_flags(resultsformat, sat_list)
    # Check the entire fleet before sampling or controlling its first member.
    seeds, prepared = _prepare_members(
        sat_list,
        dyn_list,
        state_list,
        model_list,
        entries_by_satellite,
        inputs,
        environment,
        dt,
        seed,
        synchronous,
    )

    if not synchronous:
        return _simulate_each_member(
            sat_list,
            dyn_list,
            state_list,
            model_list,
            overrides,
            inputs,
            environment,
            configured_solver,
            requested_format,
            seeds,
            epoch_jd,
            record_every,
        )

    full_steps, remainder = split_duration(tf, dt)
    step_count = full_steps + int(remainder > 0.0)
    elapsed = recorded_elapsed(step_count, record_every, dt, tf)

    members = [
        _init_member(
            entry,
            sat_list[i],
            seeds[i],
            epoch_jd,
            dt,
            full_steps,
            remainder,
            len(elapsed),
            record_every,
            estimator_flags,
            ctrl_log_flags,
        )
        for i, entry in enumerate(prepared)
    ]
    _integrate_members(members, solver, step_count)

    on_grid = recorded_rows(elapsed, dt, resultsformat.N)
    times_out = elapsed[on_grid]
    sat_results: dict[str, SatelliteResult] = {
        f"sat_{i:03d}": _member_result(
            members[i],
            sat,
            dyn,
            environment,
            resultsformat,
            requested_format,
            on_grid,
            times_out,
            epoch_jd,
            dt,
            int(seeds[i]),
            ctrl_log_flags,
        )
        for i, (sat, dyn) in enumerate(zip(sat_list, dyn_list))
    }

    return drop_unrequested_fields(
        SimulationResult(
            epoch_jd=epoch_jd,
            N=resultsformat.N,
            backend="Python",
            satellites=sat_results,
        ),
        requested_format,
        resultsformat,
    )
