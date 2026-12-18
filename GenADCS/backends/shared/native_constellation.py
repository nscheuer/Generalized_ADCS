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
    drop_unrequested_fields,
    record_samples,
    with_actuator_logs,
)
from .simulationresult.resultsformat import ResultsFormat, fleet_results_format, with_orbit_record
from .space_weather import (
    fleet_weather_checked,
    warn_if_constellation_leaves_space_weather,
)
from .validation import (
    normalize_model_satellites,
    warn_if_j_gravity_unused,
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
    onboard_inputs: FleetInputs = None,
    expected: str,
    integrate_rk4: Callable,
    simulate: Callable,
) -> SimulationResult:
    """Check the inputs, run every member and assemble the results.

    :param expected: Backend name this entry point accepts, ``"C"`` or ``"Rust"``.
    :param integrate_rk4: ``(members, environment, epoch_jd, solver, resultsformat)`` to the
        raw ``(times, states, sensor_rows)`` of each member and the backend's ``recorded_rows``.
    :param simulate: The backend's single-satellite ``simulate``, used for every other solver.
    """
    backend, seed = run_options(backend, seed, expected)

    sat_list, dyn_list, state_list = normalize_native_inputs(satellites, dynamics, states)
    epoch_jd = constellation_epoch(state_list)
    warn_if_constellation_leaves_space_weather(
        environment, dyn_list, epoch_jd, solver, satellites=sat_list
    )
    warn_if_j_gravity_unused(environment, dyn_list, solver)

    model_list = normalize_model_satellites(model_satellites, sat_list)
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
    for sat, dyn, model_sat in zip(sat_list, dyn_list, model_list, strict=True):
        entries = prepare_run(sat, environment, dyn, solver, resultsformat, backend, model_sat)
        # A member's estimators share one model. Its controllers read only the
        # nominal mounting and the actuators, which the default leaves as they are.
        i = len(flights)
        flight = flight_view(sat, policies[i], i)
        flights.append(flight)
        assumed.append(
            entries[0][1]
            if model_sat is None and entries
            else (flight if model_sat is sat else model_sat)
        )

    seeds = [_noise_seed(int(seed), i) for i in range(len(sat_list))]
    if synchronous:
        members = Members(flights, dyn_list, state_list, assumed, seeds)
        return _run_rk4(
            members, environment, epoch_jd, coupled_solver, resultsformat, backend, integrate_rk4
        )

    # Adaptive DOP853 and the split Solver run one satellite at a time.
    progress = bool(getattr(solver, "progress", False))
    quiet = _mute_progress(solver) if member_threads(len(sat_list)) > 1 else solver

    def run(i: int):
        sat, model_sat = sat_list[i], model_list[i]
        with member_scope(i), fleet_weather_checked(environment, state_list[i]):
            return simulate(
                sat,
                environment,
                dyn_list[i],
                state_list[i],
                quiet,
                backend=backend,
                resultsformat=with_orbit_record(resultsformat, sat),
                seed=seeds[i],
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
