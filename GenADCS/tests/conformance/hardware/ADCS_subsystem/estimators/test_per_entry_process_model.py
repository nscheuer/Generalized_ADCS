"""Conformance: every estimator carries its own process model.

A satellite spins freely while its filters only predict (no sensors). An ADCS
state machine switches between two ``AttitudeMEKF`` modes: one predicts at
constant rate, the other with the rigid-body dynamics of its *own* inertia,
which differs from the satellite's. Expected values come from closed forms
and a hand-built transition matrix, never from GenADCS estimator code:

* At constant rate the estimated body rate does not change. A dynamics
  filter with an axisymmetric inertia ``diag(It, It, I3)`` and no torque turns
  the transverse rate with the angular frequency ``(I3 - It) / It * w_z``
  (Euler's equations; the symmetry-axis rate stays fixed).
* With the carried covariance ``P`` and the estimated rate ``w`` at the start of
  a tick, the dynamics filter predicts ``Phi P Phi^T`` for the error
  ``[dtheta, dw]`` with ``q_true = Exp(dtheta) q``, where ``Phi = expm(F dt)`` and
  ``F = [[-[w]x, -I], [0, J^-1([J w]x - [w]x J)]]`` (the process noise of 1e-20
  does not show). The constant-rate filter after the second switch must not
  apply that model.

If the process model belonged to the run instead of to the table entry, the
dynamics mode would predict at constant rate (the subsystem model) or the
constant-rate mode would turn the rate, and every check below would fail.
Python runs per-mode estimators in the coupled solvers only.
"""

import numpy as np
import pytest
from scipy.linalg import expm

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
)
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
RUNS = (
    ("Python", "rk4"),
    ("Python", "dop853"),
    ("C", "split"),
    ("C", "rk4"),
    ("C", "dop853"),
    ("Rust", "split"),
    ("Rust", "rk4"),
    ("Rust", "dop853"),
)
DT = 1.0
W0 = np.array([0.03, -0.01, 0.04])
TRUE_INERTIA = np.diag([0.10, 0.10, 0.05])
FILTER_INERTIA = np.diag([0.20, 0.20, 0.04])
NO_NOISE = 1e-20
FIRST_SWITCH, SECOND_SWITCH, TICKS = 5, 9, 12


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _transition(w: np.ndarray, inertia: np.ndarray) -> np.ndarray:
    """``expm(F dt)`` of the torque-free left-error dynamics, by hand."""
    f = np.zeros((6, 6))
    f[:3, :3] = -_skew(w)
    f[:3, 3:] = -np.eye(3)
    f[3:, 3:] = np.linalg.inv(inertia) @ (_skew(inertia @ w) - _skew(w) @ inertia)
    return expm(f * DT)


def _prior(scale: float, seed: int) -> np.ndarray:
    a = np.random.default_rng(seed).normal(size=(6, 6))
    return scale * (a @ a.T / 6.0 + 0.5 * np.eye(6))


def _solver(name: str) -> object:
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=float(TICKS) * DT,
            progress=False,
        )
    propagator = CoupledRK4Propagator if name == "rk4" else CoupledDOP853Propagator
    return CoupledSolver(propagator(DT), tf=float(TICKS) * DT, progress=False)


def _run(backend: str, solver: str) -> dict:
    modes = [
        ADCSMode(
            name="const",
            estimator=AttitudeMEKF(
                IDENTITY, W0, _prior(1e-2, 1), NO_NOISE, propagation="constant_rate"
            ),
        ),
        ADCSMode(
            name="dyn",
            estimator=AttitudeMEKF(
                IDENTITY, np.zeros(3), _prior(2e-2, 2), NO_NOISE,
                propagation="dynamics", inertia=FILTER_INERTIA,
            ),
        ),
    ]
    machine = ADCSStateMachine(
        initial="const",
        modes=modes,
        timeline=[(FIRST_SWITCH * DT, "dyn"), (SECOND_SWITCH * DT, "const")],
    )
    satellite = Satellite(
        SatelliteGeometry(4.0, TRUE_INERTIA, []),
        ADCSSubsystem(sensors=[], state_machine=machine),
    )
    state = State(
        AttitudeState(IDENTITY, tuple(W0)),
        OrbitalState.from_cartesian((6_878_137.0, 0.0, 0.0), (0.0, 5_383.0, 5_383.0), 2_461_000.5),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver),
        backend=backend,
        seed=1,
        resultsformat=ResultsFormat(
            N=1, estimated_attitude=True, estimated_rate=True, estimated_covariance=True,
            adcs_mode=True,
        ),
    )
    return result.satellites["sat_000"].fields


@pytest.mark.parametrize(("backend", "solver"), RUNS)
def test_each_mode_predicts_with_its_own_process_model(backend: str, solver: str) -> None:
    fields = _run(backend, solver)
    modes = np.asarray(fields["adcs_mode"])[:, 0]
    expected_modes = [0] * FIRST_SWITCH + [1] * (SECOND_SWITCH - FIRST_SWITCH) + [0] * (
        TICKS - SECOND_SWITCH + 1
    )
    np.testing.assert_array_equal(modes, expected_modes)
    rate = np.asarray(fields["estimated_rate"])
    covariance = np.asarray(fields["estimated_covariance"])[:, :36].reshape(-1, 6, 6)

    # The constant-rate mode keeps the rate; the dynamics mode turns the
    # transverse rate with its own inertia, from the rate it was handed.
    lam = (FILTER_INERTIA[2, 2] - FILTER_INERTIA[0, 0]) / FILTER_INERTIA[0, 0] * W0[2]
    for tick in range(FIRST_SWITCH):
        np.testing.assert_allclose(rate[tick], W0, rtol=0, atol=1e-12)
    for tick in range(FIRST_SWITCH, SECOND_SWITCH):
        t = (tick - FIRST_SWITCH + 1) * DT
        expected = np.array(
            [
                W0[0] * np.cos(lam * t) - W0[1] * np.sin(lam * t),
                W0[0] * np.sin(lam * t) + W0[1] * np.cos(lam * t),
                W0[2],
            ]
        )
        np.testing.assert_allclose(rate[tick], expected, rtol=0, atol=1e-8)
    turned = rate[SECOND_SWITCH - 1]
    assert np.linalg.norm(turned - W0) > 1e-3  # the turn is large enough to tell the models apart
    for tick in range(SECOND_SWITCH, TICKS + 1):
        np.testing.assert_allclose(rate[tick], turned, rtol=0, atol=1e-12)

    # The covariance of each dynamics tick is the hand-built transition of
    # the filter's own inertia applied to the previous covariance.
    for tick in range(FIRST_SWITCH, SECOND_SWITCH):
        phi = _transition(rate[tick - 1], FILTER_INERTIA)
        expected = phi @ covariance[tick - 1] @ phi.T
        np.testing.assert_allclose(
            covariance[tick], expected, rtol=1e-6, atol=1e-6 * np.max(np.abs(expected))
        )
    # Back in the constant-rate mode the rate error does not couple to the
    # rate through the inertia: the rate block of the covariance is unchanged
    # by a tick (no process noise to speak of).
    for tick in range(SECOND_SWITCH, TICKS + 1):
        np.testing.assert_allclose(
            covariance[tick][3:, 3:], covariance[tick - 1][3:, 3:], rtol=1e-9, atol=1e-15
        )
