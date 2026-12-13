"""Split-solver attitude accuracy against an independent scipy reference.

The reference integrates one coupled ODE (a rigid body under gravity-gradient
torque on a two-body orbit, with direction-cosine kinematics) with scipy
DOP853. It shares no code with any backend.
"""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

MU = 3.986004415e14  # Earth(): TT-compatible GM, IERS Conventions (2010)
INERTIA = np.diag([12.0, 15.0, 20.0])
POSITION = np.array([6.9e6, 0.0, 0.0])
VELOCITY = np.array([0.0, 5.9e3, 5.2e3])
RATE = np.array([0.002, -0.003, 0.004])
TF = 2400.0


def _cross_matrix(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _reference_body_from_inertial() -> np.ndarray:
    def derivative(_time: float, y: np.ndarray) -> np.ndarray:
        body_from_inertial = y[:9].reshape(3, 3)
        rate, position, velocity = y[9:12], y[12:15], y[15:18]
        radius = np.linalg.norm(position)
        radial_b = body_from_inertial @ position
        torque = 3.0 * MU / radius**5 * np.cross(radial_b, INERTIA @ radial_b)
        rate_dot = np.linalg.solve(INERTIA, torque - np.cross(rate, INERTIA @ rate))
        return np.concatenate(
            [
                (-_cross_matrix(rate) @ body_from_inertial).ravel(),
                rate_dot,
                velocity,
                -MU * position / radius**3,
            ]
        )

    solution = solve_ivp(
        derivative,
        (0.0, TF),
        np.concatenate([np.eye(3).ravel(), RATE, POSITION, VELOCITY]),
        method="DOP853",
        rtol=1e-13,
        atol=1e-13,
    )
    return solution.y[:9, -1].reshape(3, 3)


def _body_from_inertial(q: np.ndarray) -> np.ndarray:
    w, vector = q[0], np.asarray(q[1:])
    return (
        (w * w - vector @ vector) * np.eye(3)
        + 2.0 * np.outer(vector, vector)
        + 2.0 * w * _cross_matrix(vector)
    )


def _split_attitude_error_rad(
    backend: SimpleNamespace, dt: float, reference: np.ndarray
) -> float:
    environment = backend.environment.Environment()
    assert environment.planetary_body.gravitational_parameter == MU
    geometry = backend.hardware.SatelliteGeometry(10.0, INERTIA)
    dynamics = backend.config.DynamicsConfig(
        torques=[
            import_module(
                f"GenADCS.backends.{backend.name}.dynamics"
            ).StaticGravityGradientModel(geometry)
        ]
    )
    state = backend.state.State(
        backend.state.AttitudeState([1.0, 0.0, 0.0, 0.0], RATE),
        backend.state.OrbitalState.from_cartesian(POSITION, VELOCITY, 2461000.5),
    )
    solver = backend.solver.Solver(
        dynamics=dynamics,
        orbital=backend.solver.OrbitalSolver(
            backend.propagation.KeplerianOrbitalPropagator(dt)
        ),
        attitude=backend.solver.AttitudeSolver(
            backend.propagation.RK4AttitudePropagator(dt)
        ),
        tf=TF,
    )
    result = backend.simulate(
        backend.hardware.Satellite(geometry),
        environment,
        dynamics,
        state,
        solver,
        resultsformat=backend.ResultsFormat(),
    )
    samples = result.satellites["sat_000"]
    assert samples.times_s[-1] == pytest.approx(TF)
    attitude = _body_from_inertial(samples.fields["satellite_attitude"][-1])
    # Small-angle rotation error between two direction-cosine matrices.
    return float(np.linalg.norm(attitude - reference) / np.sqrt(2.0))


def test_split_rk4_attitude_is_fourth_order_under_gravity_gradient(
    solver_backend: SimpleNamespace,
) -> None:
    reference = _reference_body_from_inertial()
    coarse = _split_attitude_error_rad(solver_backend, 40.0, reference)
    fine = _split_attitude_error_rad(solver_backend, 20.0, reference)
    # Halving dt must cut the error about 16 times. With the orbit frozen
    # across the stages the scheme is first order: 2.8e-4 rad at dt = 20 s
    # here, 2.5 times less than at dt = 40 s.
    assert fine < 1e-6, (coarse, fine)
    assert 3.8 <= np.log2(coarse / fine) <= 4.2, (coarse, fine)
