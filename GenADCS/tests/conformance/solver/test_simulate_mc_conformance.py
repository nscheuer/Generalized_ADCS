"""Monte Carlo input and time-grid contracts shared by all simulation backends."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.shared import montecarlo

_Setup = tuple[g.Satellite, g.Environment, g.DynamicsConfig, g.State, g.CoupledSolver]


@pytest.fixture
def setup_mc() -> _Setup:
    satellite = g.Satellite(
        geometry=g.SatelliteGeometry(mass=10.0, inertia=np.eye(3)),
        adcs=g.ADCSSubsystem(N=1),
    )
    state = g.State(
        attitude=g.AttitudeState(orientation=np.array([1.0, 0.0, 0.0, 0.0]), rates=np.zeros(3)),
        orbit=g.OrbitalState.from_cartesian(
            np.array([7e6, 0.0, 0.0]), np.array([0.0, 7546.0, 0.0]), julian_date=2460000.5,
        ),
    )
    solver = g.CoupledSolver(g.CoupledRK4Propagator(dt=0.5), tf=5.0, progress=True)
    return satellite, g.Environment(planetary_body=g.Earth()), g.DynamicsConfig(), state, solver


@pytest.mark.parametrize("short", ["satellite", "dynamics"])
def test_rejects_short_constellation_inputs(setup_mc: _Setup, short: str) -> None:
    sat, env, dyn, state, solver = setup_mc
    satellites = [sat] if short == "satellite" else [sat, sat]
    dynamics = [dyn] if short == "dynamics" else [dyn, dyn]
    with pytest.raises(ValueError, match=short):
        g.simulate_mc(satellites, env, dynamics, [state, state], solver, n_runs=1)


def test_rejects_two_sources_of_orbit_epoch(setup_mc: _Setup) -> None:
    _, _, _, state, _ = setup_mc
    with pytest.raises(ValueError, match="julian_date"):
        g.MCConfig(orbit=state.orbit, julian_date=2460005.5)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_nested_coupled_duration(setup_mc: _Setup, backend: str) -> None:
    sat, env, dyn, state, coupled = setup_mc
    solver = g.Solver(dynamics=dyn, coupled=coupled, progress=False)
    res = g.simulate_mc(
        sat, env, dyn, state, solver, g.MCConfig(dt=0.25, tf=1.0),
        n_runs=1, backend=backend,
    )
    assert not res.failures
    np.testing.assert_array_equal(res[0].satellites["sat_000"].times_s, [0, 0.25, 0.5, 0.75, 1])
    assert solver.coupled is coupled
    assert coupled.dt == 0.5 and coupled.tf == 5.0 and coupled.progress


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_constellation_timing_is_shared_per_field(setup_mc: _Setup, backend: str) -> None:
    sat, env, dyn, state, solver = setup_mc
    configs = [g.MCConfig(), g.MCConfig(dt=0.25), g.MCConfig(dt=0.125, tf=1.0)]
    res = g.simulate_mc(sat, env, dyn, [state] * 3, solver, configs, n_runs=1, backend=backend)
    assert not res.failures
    assert res.parameters is not None
    assert res.parameters["run_000"] == {"dt": 0.25, "tf": 1.0}
    assert len(res[0].satellites) == 3
    for trajectory in res[0].satellites.values():
        np.testing.assert_array_equal(trajectory.times_s, [0, 0.25, 0.5, 0.75, 1])


def test_spawned_worker_receives_simulation_inputs(setup_mc: _Setup, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fork can mask a missing initializer by inheriting the parent's inputs.
    monkeypatch.setattr(
        montecarlo, "ProcessPoolExecutor",
        partial(ProcessPoolExecutor, mp_context=get_context("spawn")),
    )
    sat, env, dyn, state, solver = setup_mc
    # The first run warms up in the parent. Of the two worker runs, only
    # the last gets a momentum for a wheel that the satellite does not have.
    momenta = iter([np.empty(0), np.empty(0), np.array([0.01])])
    res = g.simulate_mc(
        sat, env, dyn, state, solver, g.MCConfig(tf=1.0, h=lambda rng: next(momenta)),
        n_runs=3, backend="Python", max_workers=2,
    )
    assert res.failures is not None
    assert [(f["index"], f["error"]) for f in res.failures] == [(2, "ValueError")]
    assert "wheel momenta" in res.failures[0]["message"]
    assert len(res) == 2
    np.testing.assert_array_equal(res[1].satellites["sat_000"].times_s, [0, 0.5, 1])
