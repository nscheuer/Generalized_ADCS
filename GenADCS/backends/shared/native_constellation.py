"""The constellation run shared by the C++ and Rust backends."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from .onboard_inputs import FleetInputs, flight_view, member_inputs, member_scope
from .preparation import prepare_run, run_options
from .constellation import (
    constellation_epoch,
    member_threads,
    normalize_native_inputs,
    run_members,
)
from .montecarlo import _mute_progress, _noise_seed
from .simulationresult import SimulationResult
from .simulationresult.record import (
    check_fleet_biases,
    drop_unrequested_fields,
    fleet_member_biases,
    record_samples,
    with_actuator_logs,
)
from .simulationresult.resultsformat import ResultsFormat, fleet_results_format, with_orbit_record
from .space_weather import (
    fleet_weather_checked,
    warn_if_constellation_leaves_space_weather,
)
from .validation import (
    member_estimator_models,
    normalize_model_satellites,
    warn_if_j_gravity_unused,
    warn_if_initial_wheel_momentum_clipped,
    warn_if_mekf_step_unreliable,
    warn_if_thruster_wildcard,
    warn_if_tf_off_record_grid,
)


class Members(NamedTuple):
    """One entry per satellite. ``models`` holds ``None`` where the truth is assumed."""

    satellites: list
    dynamics: list
    states: list
    models: list
    seeds: list[int]


def simulate_native_constellation(
    satellites,
    environment,
    dynamics,
    states: Sequence,
    solver,
    backend: str,
    resultsformat: ResultsFormat | None,
    seed: int | np.integer,
    model_satellites,
    *,
    estimator_models=None,
    onboard_inputs: FleetInputs = None,
    expected: str,
    integrate_rk4: Callable,
    simulate: Callable,
) -> SimulationResult:
    """Check the inputs, run every member and assemble the results.

    :param expected: Backend name this entry point accepts, ``"C"`` or ``"Rust"``.
    :param integrate_rk4: ``(members, environment, epoch_jd, solver, resultsformat)`` to the
        raw ``(times, states, sensor_rows)`` of each member and the backend's ``recorded_rows``.
    :param simulate: Native single-member solver for separate filter models, DOP853 and split runs.
    """
    backend, seed = run_options(backend, seed, expected)

    sat_list, dyn_list, state_list = normalize_native_inputs(satellites, dynamics, states)
    epoch_jd = constellation_epoch(state_list)
    warn_if_constellation_leaves_space_weather(
        environment, dyn_list, epoch_jd, solver, satellites=sat_list
    )
    warn_if_j_gravity_unused(environment, dyn_list, solver)

    model_list = normalize_model_satellites(model_satellites, sat_list)
    overrides = member_estimator_models(estimator_models, len(sat_list))
    resultsformat = fleet_results_format(resultsformat, sat_list)
    coupled_solver = solver.coupled if type(solver).__name__ == "Solver" else solver
    synchronous = (
        coupled_solver is not None
        and type(coupled_solver.propagator).__name__ == "CoupledRK4Propagator"
    )
    # Even with one shared RK4 log, every member must supply the requested fields.
    policies = member_inputs(onboard_inputs, len(sat_list))
    flights = []
    assumed = []
    entries_by_satellite = []
    for sat, dyn, model_sat, pairs in zip(sat_list, dyn_list, model_list, overrides, strict=True):
        i = len(flights)
        flight = flight_view(sat, policies[i], i)
        flights.append(flight)
        entries = prepare_run(
            sat, environment, dyn, solver, resultsformat, backend, model_sat, pairs
        )
        entries_by_satellite.append(entries)
        # Only the batched path uses this shared hardware. Its controllers
        # read the nominal mounting and actuators, unchanged by default.
        assumed.append(
            entries[0][1]
            if model_sat is None and entries
            else (flight if model_sat is sat else model_sat)
        )
        # Other solvers delegate to simulate(), which issues its own warning.
        if synchronous:
            warn_if_mekf_step_unreliable(sat, solver)
            warn_if_initial_wheel_momentum_clipped(sat, state_list[i])
            warn_if_thruster_wildcard(sat)

    check_fleet_biases(resultsformat, sat_list, entries_by_satellite)
    seeds = [_noise_seed(int(seed), i) for i in range(len(sat_list))]
    # The batched RK4 kernel has only one model slot per spacecraft.
    # The native single-member kernels support separate estimator models.
    if synchronous and not any(overrides):
        # Other runs delegate to simulate(), which issues its own warning.
        warn_if_tf_off_record_grid(solver, resultsformat)
        members = Members(flights, dyn_list, state_list, assumed, seeds)
        return _run_rk4(
            members, environment, epoch_jd, coupled_solver, resultsformat, backend, integrate_rk4
        )

    # Each worker runs a whole member, including every propagation step.
    progress = bool(getattr(solver, "progress", False))
    quiet = _mute_progress(solver) if member_threads(len(sat_list)) > 1 else solver

    def run(i: int):
        sat, model_sat = sat_list[i], model_list[i]
        member_format = with_orbit_record(resultsformat, sat)
        with (
            member_scope(i),
            fleet_weather_checked(environment, state_list[i]),
            fleet_member_biases(sat, member_format),
        ):
            return simulate(
                sat,
                environment,
                dyn_list[i],
                state_list[i],
                quiet,
                backend=backend,
                resultsformat=member_format,
                seed=seeds[i],
                **({"estimator_models": overrides[i]} if overrides[i] else {}),
                onboard_inputs=policies[i],
                **({} if model_sat is None else {"model_satellite": model_sat}),
            )

    singles = run_members(run, len(sat_list), backend, progress)
    return _result(epoch_jd, resultsformat, backend, singles)


def _run_rk4(members, environment, epoch_jd, solver, requested_format, backend, integrate_rk4):
    # The AOCS force and torque fields are rebuilt from the actuator logs.
    resultsformat = requested_format
    for sat in members.satellites:
        resultsformat = with_actuator_logs(resultsformat, sat, environment, backend)
    raw_results, recorded_rows = integrate_rk4(
        members, environment, epoch_jd, solver, resultsformat
    )

    dt = float(solver.propagator.dt)
    singles = []
    for sat, dyn, seed, (times, vectors, sensor_rows) in zip(
        members.satellites, members.dynamics, members.seeds, raw_results, strict=True
    ):
        # Integration collects the union of logs. Each member needs only its own.
        member_format = with_orbit_record(
            with_actuator_logs(requested_format, sat, environment, backend), sat
        )
        times = np.asarray(times, dtype=float)
        vectors = np.asarray(vectors, dtype=float)
        on_grid = recorded_rows(times, dt, resultsformat.N)
        rows = (
            ({name: np.asarray(values)[on_grid] for name, values in sensor_rows.items()},)
            if sensor_rows
            else ()
        )
        singles.append(
            record_samples(
                times[on_grid],
                vectors[on_grid],
                member_format,
                sat,
                environment,
                dyn,
                epoch_jd,
                backend,
                *rows,
                seed=seed,
                dt=dt,
            )
        )
    return drop_unrequested_fields(
        _result(epoch_jd, resultsformat, backend, singles), requested_format, resultsformat
    )


def _result(epoch_jd, resultsformat, backend, singles) -> SimulationResult:
    return SimulationResult(
        epoch_jd=epoch_jd,
        N=resultsformat.N,
        backend=backend,
        satellites={
            f"sat_{i:03d}": single.satellites["sat_000"] for i, single in enumerate(singles)
        },
    )
