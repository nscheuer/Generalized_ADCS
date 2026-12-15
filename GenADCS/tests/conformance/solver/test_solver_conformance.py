from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from GenADCS.backends.shared.validation import (
    resolve_estimator_models,
    validate_simulation_config,
)


def _setup(backend: SimpleNamespace):
    env = backend.environment.Environment()
    mu = env.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    speed = float(np.sqrt(mu / radius))
    state = backend.state.State(
        backend.state.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.1]),
        backend.state.OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, speed, 0.0], 2451545.0
        ),
    )
    sat = backend.hardware.Satellite(
        backend.hardware.SatelliteGeometry(10.0, np.eye(3))
    )
    dyn = backend.config.DynamicsConfig()
    return state, sat, env, dyn


def test_validate_once_per_simulation(
    solver_backend: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both the public dispatcher and direct calls validate exactly once."""
    state, sat, env, dyn = _setup(solver_backend)
    solver = solver_backend.solver.CoupledSolver(
        solver_backend.propagation.CoupledRK4Propagator(0.25), tf=0.5
    )
    backend = {"python": "Python", "cpp": "C", "rust": "Rust"}[solver_backend.name]
    check = Mock(wraps=validate_simulation_config)
    resolve = Mock(wraps=resolve_estimator_models)
    for name in {"python", solver_backend.name}:
        module = import_module(f"GenADCS.backends.{name}.simulate")
        monkeypatch.setattr(module, "validate_simulation_config", check)
        monkeypatch.setattr(module, "resolve_estimator_models", resolve)

    import_module("GenADCS").simulate(sat, env, dyn, state, solver, backend=backend)
    check.assert_called_once_with(sat, backend, solver, dyn)
    resolve.assert_called_once_with(sat, None, None, backend)
    check.reset_mock()
    resolve.reset_mock()
    solver_backend.simulate(sat, env, dyn, state, solver)
    check.assert_called_once_with(sat, backend, solver, dyn)
    resolve.assert_called_once_with(sat, None, None, backend)


def test_coupled_and_uncoupled_simulate_contract(
    solver_backend: SimpleNamespace,
) -> None:
    state, sat, env, dyn = _setup(solver_backend)

    coupled_solver = solver_backend.solver.Solver(
        dynamics=dyn,
        coupled=solver_backend.solver.CoupledSolver(
            solver_backend.propagation.CoupledRK4Propagator(0.25),
            tf=0.5,
        ),
    )
    fmt = solver_backend.ResultsFormat(
        satellite_position=True, satellite_velocity=True
    )
    coupled_res = solver_backend.simulate(
        sat, env, dyn, state, coupled_solver, resultsformat=fmt
    )
    coupled_samples = coupled_res.satellites["sat_000"]
    np.testing.assert_allclose(coupled_samples.times_s, [0.0, 0.25, 0.5])
    assert coupled_samples.fields["satellite_position"][-1, 1] > 0.0

    split_solver = solver_backend.solver.Solver(
        dynamics=dyn,
        orbital=solver_backend.solver.OrbitalSolver(
            solver_backend.propagation.KeplerianOrbitalPropagator(0.25)
        ),
        attitude=solver_backend.solver.AttitudeSolver(
            solver_backend.propagation.RK4AttitudePropagator(0.25)
        ),
        tf=0.5,
    )
    split_res = solver_backend.simulate(
        sat, env, dyn, state, split_solver, resultsformat=fmt
    )
    split_samples = split_res.satellites["sat_000"]
    np.testing.assert_allclose(split_samples.times_s, [0.0, 0.25, 0.5])
    assert split_samples.fields["satellite_position"][-1, 1] > 0.0


def test_uncoupled_simulate_commands_controller_at_step_zero(
    solver_backend: SimpleNamespace,
) -> None:
    """The split solver drives the first ADCS period with the t=0 control law."""
    hw = solver_backend.hardware
    goals = import_module(
        f"GenADCS.backends.{solver_backend.name}.hardware.ADCS_subsystem.goals"
    )
    dt, n_adcs, kp, wheel_inertia = 0.05, 4, 0.5, 1e-3
    inertia = np.diag([0.15, 0.12, 0.08])
    q0 = np.array([np.cos(0.3), 0.6 * np.sin(0.3), 0.8 * np.sin(0.3), 0.0])
    hold = hw.ADCSMode(
        name="hold",
        goal=goals.QuaternionGoal(np.array([1.0, 0.0, 0.0, 0.0])),
        controller=hw.AttitudeController(
            feedback=hw.MRPFeedbackLinearized(kp=kp * np.eye(3), kd=1.4 * np.eye(3)),
            feedforward=hw.Passthrough(),
            allocator=hw.L2Allocator(),
            desaturation=hw.NoDesaturation(),
        ),
    )
    adcs = hw.ADCSSubsystem(
        N=n_adcs,
        reaction_wheels=[
            hw.ReactionWheel(np.zeros(3), axis, wheel_inertia, 0.2, 1.0)
            for axis in np.eye(3)
        ],
        state_machine=hw.ADCSStateMachine(initial="hold", modes=[hold]),
    )
    sat = hw.Satellite(hw.SatelliteGeometry(12.0, inertia), adcs=adcs)
    state = solver_backend.state.State(
        solver_backend.state.AttitudeState(q0, np.zeros(3)),
        solver_backend.state.OrbitalState.from_cartesian(
            [6_878_137.0, 0.0, 0.0], [0.0, 7612.6, 0.0], 2461000.5
        ),
        solver_backend.state.InternalState(wheel_momentum=np.zeros(3)),
    )
    dyn = solver_backend.config.DynamicsConfig()
    solver = solver_backend.solver.Solver(
        dynamics=dyn,
        orbital=solver_backend.solver.OrbitalSolver(
            solver_backend.propagation.KeplerianOrbitalPropagator(dt)
        ),
        attitude=solver_backend.solver.AttitudeSolver(
            solver_backend.propagation.RK4AttitudePropagator(dt)
        ),
        tf=2 * n_adcs * dt,
    )
    res = solver_backend.simulate(
        sat,
        solver_backend.environment.Environment(),
        dyn,
        state,
        solver,
        resultsformat=solver_backend.ResultsFormat(
            satellite_rate=True, commanded_wheel_torque=True
        ),
    )
    fields = res.satellites["sat_000"].fields

    # Hand-evaluated MRP feedback-linearized law at w = w_d = 0, sigma_d = 0.
    sigma = -q0[1:] / (1.0 + q0[0])
    s2 = sigma @ sigma
    cross = np.array(
        [[0.0, -sigma[2], sigma[1]], [sigma[2], 0.0, -sigma[0]], [-sigma[1], sigma[0], 0.0]]
    )
    b_matrix = (1.0 - s2) * np.eye(3) + 2.0 * cross + 2.0 * np.outer(sigma, sigma)
    nu = 4.0 * (b_matrix.T / (1.0 + s2) ** 2) @ (-kp * sigma)
    tau_c = (inertia - wheel_inertia * np.eye(3)) @ nu

    np.testing.assert_allclose(
        fields["commanded_wheel_torque"][0], tau_c, rtol=1e-12, atol=1e-15
    )
    # Zero total momentum: the bus accelerates at exactly nu until the next tick.
    np.testing.assert_allclose(
        fields["satellite_rate"][n_adcs], nu * n_adcs * dt, rtol=1e-9, atol=1e-15
    )


def test_solver_validation_contract(solver_backend: SimpleNamespace) -> None:
    orbital = solver_backend.solver.OrbitalSolver(
        solver_backend.propagation.KeplerianOrbitalPropagator(0.25)
    )
    with pytest.raises(ValueError):
        solver_backend.solver.Solver(orbital=orbital, tf=1.0)
    with pytest.raises(ValueError):
        solver_backend.solver.Solver()
    with pytest.raises(ValueError):
        solver_backend.solver.CoupledSolver(
            solver_backend.propagation.CoupledRK4Propagator(0.25), tf=-1.0
        )
