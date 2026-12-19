"""Standalone propagation must round the elapsed interval only once."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from GenADCS.tests.conformance.configuration.conftest import load_backend

JD = 2_461_000.5


def _state(backend: SimpleNamespace) -> Any:
    return backend.state.State(
        backend.state.AttitudeState((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.01)),
        backend.state.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), JD),
    )


@pytest.mark.parametrize(("dt", "steps"), [(0.1, 600), (1e-5, 100)])
def test_kepler_epoch(propagation_backend: SimpleNamespace, dt: float, steps: int) -> None:
    backend = propagation_backend
    orbit = backend.propagation.KeplerianOrbitalPropagator(dt)
    state = _state(backend)
    env, dynamics = backend.environment.Environment(), backend.config.DynamicsConfig()
    for _ in range(steps):
        state = orbit.step(state, env, dynamics)
    assert state.orbit.julian_date == JD + (steps * dt) / 86400.0


@pytest.mark.parametrize(("dt", "steps"), [(0.1, 600), (1e-5, 100)])
def test_cpp_orbital_solver_epoch(dt: float, steps: int) -> None:
    # Only the C++ solver exposes step() as well as the propagator itself.
    backend = load_backend("cpp")
    propagator = backend.propagation.KeplerianOrbitalPropagator(dt)
    solver = backend.solver.OrbitalSolver(propagator)
    state = _state(backend)
    env, dynamics = backend.env.Environment(), backend.config.DynamicsConfig()
    for _ in range(steps):
        state = solver.step(state, env, dynamics)
    assert state.orbit.julian_date == JD + (steps * dt) / 86400.0


@pytest.mark.parametrize("kind", ["CoupledRK4Propagator", "CoupledDOP853Propagator"])
def test_coupled_epoch(propagation_backend: SimpleNamespace, kind: str) -> None:
    backend = propagation_backend
    dt = 0.1
    stepper = getattr(backend.propagation, kind)(dt=dt)
    state = _state(backend)
    satellite = backend.hardware.Satellite(
        backend.hardware.SatelliteGeometry(mass=6.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    )
    env = backend.environment.Environment()
    dynamics = backend.config.DynamicsConfig(forces=[], torques=[])
    for _ in range(10):
        state = stepper.step(state, satellite, env, dynamics)
    assert state.orbit.julian_date == JD + (10 * dt) / 86400.0


def test_resumed_epoch_belongs_to_the_state(propagation_backend: SimpleNamespace) -> None:
    backend = propagation_backend
    env, dynamics = backend.environment.Environment(), backend.config.DynamicsConfig()
    # At this Julian date, 15 microseconds rounds to zero and 30 to one tick.
    dt = 15e-6
    stepper = backend.propagation.KeplerianOrbitalPropagator(dt)
    one = stepper.step(_state(backend), env, dynamics)
    assert one.orbit.julian_date == JD
    fresh = backend.propagation.KeplerianOrbitalPropagator(dt)
    # An unrelated orbit with the same rounded epoch starts at zero elapsed.
    assert fresh.step(_state(backend), env, dynamics).orbit.julian_date == JD
    two = fresh.step(one, env, dynamics)
    assert two.orbit.julian_date == JD + 2 * dt / 86400.0
    # An explicit edit starts a new sequence without the old remainder.
    one.orbit.julian_date = JD + 1.0
    assert stepper.step(one, env, dynamics).orbit.julian_date == JD + 1.0
