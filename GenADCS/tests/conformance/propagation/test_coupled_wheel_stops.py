"""A blocked motor must not keep a second wheel from leaving its stop."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine


def _solver(kind: str) -> g.Solver | g.CoupledSolver:
    if kind == "split":
        return g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(0.5)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(0.5)),
            tf=30.0,
            progress=False,
        )
    prop = g.CoupledRK4Propagator(0.5) if kind == "rk4" else g.CoupledDOP853Propagator(0.5)
    return g.CoupledSolver(prop, tf=30.0, progress=False)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("kind", ("rk4", "dop853", "split"))
@pytest.mark.parametrize("case", ("lower", "upper", "reordered", "rotated", "weak"))
def test_release_at_coupled_stops(backend: str, kind: str, case: str) -> None:
    # In the wheel frame J_xy = -0.03. Wheel Y is held, so its command cannot
    # affect X. The all-free acceleration would drive X outward for the strong
    # Y command but inward for the weak one.
    axes = np.eye(3)
    if case == "rotated":
        axes[:2, :2] = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
    inertia = np.diag([0.1] * 3)
    inertia[0, 1] = inertia[1, 0] = -0.03
    order = [1, 0, 2] if case == "reordered" else [0, 1, 2]
    sign = -1.0 if case == "upper" else 1.0
    commands = sign * np.array([-2e-7, 2e-5 if case == "weak" else 2e-4, 0.0])
    limits = [0.01, 0.003, 0.01]
    initial = -sign * np.array([limits[0], limits[1], 0.0])
    wheels = [
        g.ReactionWheel((0.0, 0.0, 0.0), tuple(axes[i]), 0.001, 0.001, limits[i]) for i in order
    ]
    mode = ADCSMode(
        "spin",
        goal=g.AngularRateGoal(axes.T @ commands / 0.01),
        controller=g.AttitudeController(g.QuaternionPD(0.001, 0.01)),
    )
    adcs = g.ADCSSubsystem(
        reaction_wheels=wheels,
        state_machine=ADCSStateMachine(initial="spin", modes=[mode]),
        N=61,  # hold the initial command throughout
    )
    result = g.simulate(
        g.Satellite(g.SatelliteGeometry(5.0, axes.T @ inertia @ axes), adcs),
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        g.State(
            g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
            g.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461000.5),
            g.InternalState(wheel_momentum=initial[order]),
        ),
        _solver(kind),
        backend=backend,
        onboard_inputs=g.OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
        resultsformat=g.ResultsFormat(
            reaction_wheel_torque=True,
            AOCS_torque=True,
            total_torque=True,
            commanded_wheel_torque=True,
        ),
    ).satellites["sat_000"]
    # The Y equation gives alpha_y = 0.3 alpha_x. This is parallel to H(0)
    # by construction, so omega cross H stays zero. The X equation gives
    # (0.1 - 0.001 - 0.03 * 0.3) alpha_x = u_x for the entire run.
    alpha = commands[0] / 0.09 * np.array([1.0, 0.3, 0.0])
    h_dot = np.array([-commands[0] - 0.001 * alpha[0], 0.0, 0.0])
    time = result.times_s[:, None]
    fields = result.fields
    np.testing.assert_allclose(fields["satellite_rate"], time * (alpha @ axes), atol=1e-13)
    np.testing.assert_allclose(
        fields["satellite_wheel_momenta"] - initial[order], time * h_dot[order], atol=1e-14
    )
    np.testing.assert_allclose(fields["commanded_wheel_torque"][0], commands[order], atol=1e-14)
    for field in ("reaction_wheel_torque", "AOCS_torque", "total_torque"):
        np.testing.assert_allclose(fields[field] - commands[0] * axes[0], 0.0, atol=1e-14)
