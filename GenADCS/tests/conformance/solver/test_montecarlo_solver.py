"""Monte Carlo changes a per-run solver and the plant, leaving the design alone."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.dynamics import ConstantTorqueModel, StaticGravityGradientModel

BACKENDS = ("Python", "C", "Rust")


def _scene() -> tuple[g.Satellite, g.Environment, g.State]:
    sat = g.Satellite(g.SatelliteGeometry(mass=5.0, inertia=0.125 * np.eye(3)))
    state = g.State(
        g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500.0, 0], 2461000.5),
    )
    return sat, g.Environment(), state


def _solver(backend: str, kind: str, dynamics: Any = None) -> Any:
    package = {"Python": "python", "C": "cpp", "Rust": "rust"}[backend]
    solvers = import_module(f"GenADCS.backends.{package}.solver")
    props = import_module(f"GenADCS.backends.{package}.propagation")
    if kind == "split":
        return solvers.Solver(
            orbital=solvers.OrbitalSolver(props.KeplerianOrbitalPropagator(0.5)),
            attitude=solvers.AttitudeSolver(props.RK4AttitudePropagator(0.5)),
            dynamics=g.DynamicsConfig() if dynamics is None else dynamics,
            ignore_thruster_force=True,
            tf=2.0,
        )
    prop = (
        props.CoupledDOP853Propagator(0.5, rtol=2e-10, atol=1e-11, max_step=0.4, min_step=3e-6)
        if kind == "DOP853"
        else props.CoupledRK4Propagator(0.5)
    )
    coupled = solvers.CoupledSolver(prop, tf=2.0)
    return coupled if dynamics is None else solvers.Solver(dynamics=dynamics, coupled=coupled)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ("RK4", "DOP853", "split"))
def test_timing_draws_on_backend_solvers(backend: str, kind: str) -> None:
    sat, env, state = _scene()
    solver = _solver(backend, kind)
    result = g.simulate_mc(
        sat,
        env,
        g.DynamicsConfig(),
        state,
        solver,
        g.MCConfig(dt=0.25, tf=1.0),
        n_runs=1,
        max_workers=1,
        backend=backend,
    )
    assert not result.failures
    np.testing.assert_array_equal(result[0].satellites["sat_000"].times_s, [0, 0.25, 0.5, 0.75, 1])
    used = result[0].to_inputs()["solver"]
    assert used.tf == 1.0 and solver.tf == 2.0
    assert solver.progress and not used.progress
    if kind == "split":
        assert used.orbital.dt == used.attitude.dt == 0.25
        assert solver.orbital.dt == solver.attitude.dt == 0.5
        assert used.ignore_thruster_force
    else:
        assert used.dt == 0.25 and solver.dt == 0.5
        if kind == "DOP853":
            prop = used.propagator
            assert prop.rtol == 2e-10 and np.all(prop.atol == 1e-11)
            assert prop.max_step == 0.4 and prop.min_step == 3e-6


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ("RK4", "DOP853", "split"))
def test_duplicate_nominal_models_do_not_override_redraws(backend: str, kind: str) -> None:
    sat, env, state = _scene()
    torque = 2e-4
    nominal = StaticGravityGradientModel(sat.geometry)
    dyn = g.DynamicsConfig(torques=[nominal, ConstantTorqueModel([torque, 0, 0])])
    solver = _solver(backend, kind, dyn)
    inertias = iter([0.125, 0.150])

    def draw(_rng: np.random.Generator) -> np.ndarray:
        return next(inertias) * np.eye(3)

    result = g.simulate_mc(
        sat,
        env,
        dyn,
        state,
        solver,
        g.MCConfig(inertia=draw),
        n_runs=2,
        max_workers=1,
        backend=backend,
        resultsformat=g.ResultsFormat(satellite_rate=True),
    )
    assert not result.failures
    for i, inertia in enumerate([0.125, 0.150]):
        # A spherical inertia makes the gravity gradient vanish. The constant
        # torque still acts, so the final rate is the impulse divided by J.
        expected = torque * 2.0 / inertia
        rates = result[i].satellites["sat_000"].fields["satellite_rate"]
        np.testing.assert_allclose(rates[-1], [expected, 0, 0], rtol=0, atol=1e-14)
        run = result[i].to_inputs()
        np.testing.assert_array_equal(run["dynamics"].torques[0].inertia_b, inertia * np.eye(3))
    assert solver.dynamics is dyn
    np.testing.assert_array_equal(nominal.inertia_b, 0.125 * np.eye(3))


@pytest.mark.parametrize("backend", BACKENDS)
def test_conflict_with_any_fleet_member_is_rejected_before_drawing(backend: str) -> None:
    sat, env, state = _scene()
    dyn = g.DynamicsConfig(torques=[ConstantTorqueModel([0.001, 0, 0])])
    different = g.DynamicsConfig(torques=[ConstantTorqueModel([-0.001, 0, 0])])
    solver = _solver(backend, "RK4", dyn)
    with pytest.raises(ValueError, match="Solver.dynamics"):
        g.simulate_mc(
            sat,
            env,
            [dyn, different],
            [state, state],
            solver,
            g.MCConfig(tf=1.0),
            n_runs=1,
            max_workers=1,
            backend=backend,
        )
