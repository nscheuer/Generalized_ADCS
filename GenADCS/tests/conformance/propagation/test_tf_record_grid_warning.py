"""simulate() warns once, on every backend, when tf is not a recorded row.

Rows are recorded at whole steps k of the solver step dt with k a multiple of
ResultsFormat.N. A tf off that grid is integrated but not recorded.
"""

import math
import warnings
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
    simulate_constellation,
)

BACKENDS = ("Python", "C", "Rust")
MESSAGE = "is not a multiple of the recording interval"


def _inputs() -> tuple[Any, Any, Any]:
    earth = Earth()
    radius = 6_878_137.0
    speed = math.sqrt(earth.gravitational_parameter / radius)
    state = State(
        attitude=AttitudeState(
            orientation=np.array([1.0, 0.0, 0.0, 0.0]), rates=np.array([0.0, 0.0, 0.01])
        ),
        orbit=OrbitalState.from_cartesian(
            (radius, 0.0, 0.0), (0.0, speed, 0.0), julian_date=2_461_000.5
        ),
    )
    geometry = SatelliteGeometry(mass=6.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    return Satellite(geometry, ADCSSubsystem()), Environment(planetary_body=earth), state


def _run(backend: str, solver: Any, every: int) -> tuple[np.ndarray, list[str]]:
    satellite, environment, state = _inputs()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = simulate(
            satellite,
            environment,
            DynamicsConfig(forces=[], torques=[]),
            state,
            solver,
            backend=backend,
            resultsformat=ResultsFormat(N=every),
        )
    times = np.asarray(result.satellites["sat_000"].times_s, dtype=float)
    return times, [str(w.message) for w in caught if MESSAGE in str(w.message)]


def _rk4(dt: float, tf: float) -> CoupledSolver:
    return CoupledSolver(CoupledRK4Propagator(dt), tf=tf, progress=False)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "dt,tf,every",
    [
        (0.5, 2.0, 1),
        (0.5, 2.0, 2),
        (0.5, 2.0, 4),
        # 0.3 / 0.1 is not exactly 3 in binary, but tf is step 3.
        (0.1, 0.3, 1),
        (0.1, 0.3, 3),
        (0.25, 0.0, 2),
    ],
)
def test_tf_on_the_record_grid_does_not_warn(
    backend: str, dt: float, tf: float, every: int
) -> None:
    times, messages = _run(backend, _rk4(dt, tf), every)
    assert messages == []
    assert abs(float(times[-1]) - tf) <= 1e-15 * tf


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "dt,tf,every,last",
    [
        # tf is not a whole step.
        (0.5, 2.25, 1, 2.0),
        # tf is step 4, not a multiple of N = 3.
        (0.5, 2.0, 3, 1.5),
        # tf = 1.375 s, the saving_results.md example: dt * N = 0.5 s.
        (0.25, 1.375, 2, 1.0),
    ],
)
def test_tf_off_the_record_grid_warns_once(
    backend: str, dt: float, tf: float, every: int, last: float
) -> None:
    times, messages = _run(backend, _rk4(dt, tf), every)
    assert len(messages) == 1
    assert f"last recorded row is at {last:.12g} s" in messages[0]
    assert abs(float(times[-1]) - last) <= 1e-15 * last


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_and_dop853_solvers_warn_too(backend: str) -> None:
    split = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.5)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.5)),
        tf=2.25,
        progress=False,
    )
    dop853 = CoupledSolver(CoupledDOP853Propagator(dt=0.5, max_step=0.5), tf=2.25, progress=False)
    for solver in (split, dop853, Solver(coupled=_rk4(0.5, 2.25))):
        times, messages = _run(backend, solver, 1)
        assert len(messages) == 1
        assert times[-1] == 2.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_warns_once_per_run(backend: str) -> None:
    satellite, environment, state = _inputs()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulate_constellation(
            [satellite, satellite],
            environment,
            DynamicsConfig(forces=[], torques=[]),
            [state, state],
            _rk4(0.5, 2.25),
            backend=backend,
            resultsformat=ResultsFormat(N=1),
        )
    assert len([w for w in caught if MESSAGE in str(w.message)]) == 1
