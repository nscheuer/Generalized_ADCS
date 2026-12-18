"""Constellation simulation entry point for the Python (Numba) backend."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
import math
from typing import Any, cast

import numpy as np
from numba import config, literal_unroll, njit, typed, typeof

from GenADCS.backends.shared.onboard_inputs import (
    FleetInputs,
    flight_view,
    member_inputs,
    member_scope,
)
from GenADCS.backends.shared.preparation import prepare_run, run_options
from GenADCS.backends.shared.montecarlo import _noise_seed
from GenADCS.backends.shared.montecarlo_model import SatelliteWithDipole
from GenADCS.backends.shared.simulationresult.configuration import records_configuration
from GenADCS.backends.shared.simulationresult import SatelliteResult, SimulationResult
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
from GenADCS.backends.shared.constellation import constellation_epoch, member_threads
from GenADCS.backends.shared.validation import (
    member_estimator_models,
    normalize_model_satellites,
    warn_if_j_gravity_unused,
    warn_if_mekf_step_unreliable,
)

from .config import DynamicsConfig
from .environment import Environment
from .hardware import Satellite
from .propagation import CoupledDOP853Propagator
from .propagation._sensor_history import history_rows, history_stride
from .propagation._control_loop import (
    init_control_loop_state,
    model_bus_inertia,
    prepare_control_loop,
    record_control_row,
    step_ctrl,
)
from .hardware.ADCS_subsystem.actuators.reaction_wheel import max_torque_limits
from .hardware.ADCS_subsystem.estimator.runtime import (
    EstimatorRuntime,
    EstimatorTable,
    new_estimator_work,
    switch_estimator,
)
from .hardware.ADCS_subsystem.sensors.sensor_sampling import (
    SensorConfig,
    SensorErrors,
    prepare_sensor_errors,
    prepare_sensors,
    sample_sensors,
    sensor_ticks,
)
from .hardware.ADCS_subsystem.estimator.orbit_estimator.runtime import (
    OrbitRuntime,
    goal_state,
    missing_goal_orbit,
    orbit_record_width,
    orbit_tick,
    prepare_orbit_runtime,
)
from .helpers.input_output.resultsformat import ResultsFormat
from .helpers.math.time._time_grid import split_duration
from .helpers.random.philox import validate_seed
from .propagation.coupled_propagators._control_history import control_history
from .propagation.coupled_propagators._coupled_dynamics import (
    SIGNAL_CHUNK_STEPS,
    check_integration_state,
    refresh_body_disturbances,
)
from .propagation.coupled_propagators._estimator_tick import allocate_estimates
from .propagation.coupled_propagators.coupled_rk4_propagator import (
    CoupledRK4Propagator,
    _integrate_chunk,
    _stage_runtime,
    estimator_tick,
    _prepare,
    _project_wheel_momentum,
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

__all__ = ["simulate_constellation"]


# The validation pass prepares every member before the first OBC or sensor tick.
_PreparedMember = tuple[np.ndarray, int, SensorConfig, SensorErrors, Any, OrbitRuntime]
_KernelArgs = tuple[tuple[Any, ...], tuple[Any, ...]]


def _custom_groups(members: list[_KernelArgs]) -> tuple[tuple[Any, ...], np.ndarray]:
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
    members: Sequence[_KernelArgs],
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

    integrate = cast(Any, _integrate_chunk)

    def run(i: int) -> None:
        head, tail = members[i]
        head[0][:] = integrate(*head, start, count, *tail)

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
            raise ValueError(f"expected {n_sats} dynamics configs to match states, got {len(dyn_list)}")

    return sat_list, dyn_list, state_list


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
            onboard_inputs=onboard_inputs,
            **native_kwargs,
        )
    configured_solver = solver
    if isinstance(solver, Solver) and solver.coupled is not None:
        solver = solver.coupled
    if isinstance(solver, Solver):
        if solver.orbital is None or solver.attitude is None:
            raise TypeError("split simulation requires orbital and attitude solvers")
        dt = solver.orbital.dt
        synchronous = False
    elif isinstance(solver, CoupledSolver) and isinstance(
        solver.propagator, (CoupledRK4Propagator, CoupledDOP853Propagator)
    ):
        dt = solver.dt
        synchronous = isinstance(solver.propagator, CoupledRK4Propagator)
    else:
        raise TypeError("simulate_constellation requires coupled RK4, DOP853 or a split Solver")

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

    check_fleet_biases(resultsformat, sat_list, entries_by_satellite)
    # The AOCS force and torque fields are rebuilt from the actuator logs.
    requested_format = resultsformat
    if synchronous:
        for sat in sat_list:
            resultsformat = with_actuator_logs(resultsformat, sat, environment, "Python")

    base_seed = seed
    if solver.tf is None or not np.isfinite(solver.tf) or solver.tf < 0.0:
        raise ValueError("tf must be finite and nonnegative seconds")
    tf = float(solver.tf)

    record_every = resultsformat.N
    if isinstance(record_every, bool) or record_every < 1:
        raise ValueError("resultsformat.N must be a positive integer")

    estimator_flags, ctrl_log_flags = _log_flags(resultsformat, sat_list)
    seeds = np.empty(n_sats, dtype=np.uint64)
    prepared: list[_PreparedMember] = []
    # Check the entire fleet before sampling or controlling its first member.
    for i, (sat, dyn, st) in enumerate(zip(sat_list, dyn_list, state_list, strict=True)):
        rt = _prepare(sat, environment, dyn)
        y = pack_state(st, rt.wheel_commands.size)
        if rt.wheel_commands.size:
            _project_wheel_momentum(y, rt)
        check_integration_state(y, rt.radius)
        model_sat = None if model_list[i] is sat else model_list[i]
        entry_models = entries_by_satellite[i]

        s_every = (
            sat.adcs.N
            if sat.adcs.sensors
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

        flight = flight_view(sat, inputs[i], i)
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
        )
        if synchronous:
            prepared.append((y, s_every, s_cfg, s_err, control, orbit_rt))

    if not synchronous:
        # Single simulations own their workspaces. Complete fleet validation
        # above before any estimator or controller receives its first tick.
        satellites_out = {}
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

    full_steps, remainder = split_duration(tf, dt)
    step_count = full_steps + int(remainder > 0.0)

    sampled_steps = np.arange(0, step_count + 1, record_every, dtype=np.int64)
    terminal_extra = sampled_steps[-1] != step_count
    elapsed = np.minimum(sampled_steps.astype(np.float64) * dt, tf)
    if terminal_extra:
        elapsed = np.append(elapsed, tf)
    else:
        elapsed[-1] = tf

    workspaces = [
        _RK4Member.initialize(
            sat,
            member,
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
        for i, (sat, member) in enumerate(zip(sat_list, prepared, strict=True))
    ]
    _advance_rk4_fleet(workspaces, solver, step_count)

    sat_results: dict[str, SatelliteResult] = {}
    on_grid = recorded_rows(elapsed, dt, record_every)
    times_out = elapsed[on_grid]

    for i, (sat, dyn, workspace) in enumerate(zip(sat_list, dyn_list, workspaces, strict=True)):
        sat_results[f"sat_{i:03d}"] = workspace.result(
            sat,
            dyn,
            environment,
            int(seeds[i]),
            epoch_jd,
            dt,
            on_grid,
            times_out,
            requested_format,
            cast(ResultsFormat, resultsformat),
            ctrl_log_flags,
        )

    return drop_unrequested_fields(
        SimulationResult(
            epoch_jd=epoch_jd,
            N=record_every,
            backend="Python",
            satellites=sat_results,
        ),
        requested_format,
        resultsformat,
    )


@dataclass(slots=True)
class _RK4Member:
    """Host-side workspace for one member, including its views of the recorded histories.

    Only the two argument tuples cross the compiled boundary. They surround the variable
    start and count arguments in _integrate_chunk, exactly as for a single spacecraft.
    """

    kernel: _KernelArgs
    custom: bool
    states: np.ndarray
    sensor_every: int
    history_every: int
    sensors: SensorConfig
    clean: np.ndarray
    readings: np.ndarray
    estimates: np.ndarray
    estimators: EstimatorTable
    orbit: OrbitRuntime
    modes: np.ndarray
    controls: np.ndarray
    wheels: np.ndarray
    dipoles: np.ndarray

    @classmethod
    def initialize(
        cls,
        sat: Satellite,
        prepared: _PreparedMember,
        sat_seed: int,
        epoch_jd: float,
        dt: float,
        full_steps: int,
        remainder: float,
        samples: int,
        record_every: int,
        estimator_flags: int,
        ctrl_log_flags: int,
    ) -> _RK4Member:
        """Allocate this member's histories and execute its initial tick in the selected mode."""
        y, s_every, s_cfg, s_err, control, orbit_rt = prepared
        out = np.empty((samples, y.size), dtype=np.float64)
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
        last_ff_t = np.full(3, np.nan, dtype=np.float64)
        last_ff_q = np.full(4, np.nan, dtype=np.float64)
        last_ff_w = np.full(3, np.nan, dtype=np.float64)
        last_ref_t = np.full(3, np.nan, dtype=np.float64)
        sm_trace, ctrl_log, cmd_wheel_log, cmd_dipole_log = control_history(
            samples,
            obc_every > 0 or adcs_sm_every > 0,
            ctrl_log_flags,
            rt.wheel_commands.size,
            rt.dipole_commands.size,
        )

        # The estimator of the initial mode starts from its own prior, as in
        # the single-satellite propagators.
        est_idx = (
            adcs_sm_rt.mode_default_estimator[act_adcs_mode] if adcs_sm_rt.enabled else est_inherit
        )
        switch_estimator(est_idx, act_adcs_mode, True, est_work, est_rt, live)
        if rt.disturbance_factors.shape[0]:
            refresh_body_disturbances(rt, sat_seed, 0)
        if s_every:
            sample_sensors(y, epoch_jd, rt, s_cfg, clean[0], reading[0], sat_seed, 0, s_err)
            orbit = orbit_tick(orbit_rt, y, epoch_jd, 0.0, reading[0], s_cfg, estimates[0])
            est_kind = estimator_tick(
                est_idx,
                act_adcs_mode,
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
                ) = step_ctrl(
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

        if obc_every > 0 or adcs_sm_every > 0 or ctrl_log_flags:
            record_control_row(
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
                sm_trace,
                ctrl_log,
                cmd_wheel_log,
                cmd_dipole_log,
                last_ff_t,
                last_ff_q,
                last_ff_w,
                last_ref_t,
            )

        # Keep labels outside the compiled signature so mode counts can differ.
        head = (y, epoch_jd, dt, full_steps, remainder, rt, out)
        tail = (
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
            adcs_sm_rt._replace(mode_names=(), goal_names=()),
            obc_rt._replace(mode_names=()),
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
            last_ff_t,
            last_ff_q,
            last_ff_w,
            last_ref_t,
            ctrl_log_flags,
            sm_trace,
            ctrl_log,
            cmd_wheel_log,
            cmd_dipole_log,
            s_err,
            orbit_rt,
            int(history_every),
            _stage_runtime(rt),
        )
        # Check prepared tables so custom laws in selectable modes count too.
        custom = bool(
            len(ctrl_rt.custom.kernels)
            or len(live.custom.kernels)
            or len(ctrl_rt.custom.pointing_kernels)
            or obc_rt.session_times.size
        )
        return cls(
            kernel=(head, tail),
            custom=custom,
            states=out,
            sensor_every=int(s_every),
            history_every=history_every,
            sensors=s_cfg,
            clean=clean,
            readings=reading,
            estimates=estimates,
            estimators=est_table,
            orbit=orbit_rt,
            modes=sm_trace,
            controls=ctrl_log,
            wheels=cmd_wheel_log,
            dipoles=cmd_dipole_log,
        )

    def result(
        self,
        sat: Satellite,
        dyn: DynamicsConfig,
        environment: Environment,
        seed: int,
        epoch_jd: float,
        dt: float,
        on_grid: np.ndarray,
        times_out: np.ndarray,
        requested_format: ResultsFormat,
        resultsformat: ResultsFormat,
        ctrl_log_flags: int,
    ) -> SatelliteResult:
        """Select this member's recorded rows after the shared integration."""
        s_every = self.sensor_every
        ticks = sensor_ticks(times_out, dt, s_every)
        ticks //= self.history_every
        sensor_rows = _record_sensors(
            resultsformat,
            self.sensors,
            ticks,
            self.clean if s_every else None,
            self.readings if s_every else None,
        )

        if len(self.estimators.kinds) > 1:
            _record_attitude_estimates(
                sensor_rows,
                resultsformat,
                self.estimates,
                ticks,
                self.estimators,
                self.sensors,
                orbit_record_width(self.orbit),
            )

        if getattr(resultsformat, "obc_mode", False):
            sensor_rows["obc_mode"] = self.modes[on_grid, 0:1].astype(np.float64)
        if getattr(resultsformat, "adcs_mode", False):
            sensor_rows["adcs_mode"] = self.modes[on_grid, 1:2].astype(np.float64)
        if getattr(resultsformat, "adcs_goal", False):
            sensor_rows["adcs_goal"] = self.modes[on_grid, 2:3].astype(np.float64)
        # Integration collects the union of logs. Each member needs only its own.
        member_format = with_orbit_record(
            with_actuator_logs(requested_format, sat, environment, "Python"), sat
        )
        if member_format.thruster_enabled and self.modes.shape[0]:
            sensor_rows["thruster_enabled"] = thruster_enabled_rows(
                self.modes[on_grid, 3], len(sat.adcs.thrusters)
            )

        if getattr(sat.adcs, "orbit_estimator", None) is not None:
            _record_orbit_estimates(sensor_rows, member_format, self.estimates, ticks)
        if ctrl_log_flags:
            _record_controls(
                sensor_rows, member_format, on_grid, self.controls, self.wheels, self.dipoles
            )
        single = record_samples(
            times_out,
            self.states[on_grid],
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


def _advance_rk4_fleet(
    workspaces: Sequence[_RK4Member], solver: CoupledSolver | Solver, step_count: int
) -> None:
    """Route custom laws in tick order and advance independent members side by side."""
    n_sats = len(workspaces)
    members = [member.kernel for member in workspaces]

    # Custom laws may share a callback or the thread's random stream.
    # A live OBC needs the same thread that owns its command session.
    custom = {i for i, member in enumerate(workspaces) if member.custom}
    if len(custom) > 1:
        # An interval (start, end] this long contains at most one distinct
        # sensor tick time, even when a progress chunk starts off-grid.
        stride = math.gcd(*(workspaces[i].sensor_every for i in custom))
        groups, route = _custom_groups([m for i, m in enumerate(members) if i in custom])
        independent_members = [m for i, m in enumerate(members) if i not in custom]
    else:
        stride, groups, route, independent_members = 0, (), None, members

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
                total=step_count, desc=f"Integrating {n_sats} satellites", unit="step"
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
