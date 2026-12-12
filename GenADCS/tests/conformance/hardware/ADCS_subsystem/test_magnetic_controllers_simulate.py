"""``BCross``, ``Lovera`` and ``Wisniewski`` through ``simulate()`` on every backend.

Each law is written here in NumPy from its documented formula and applied to
that run's own recorded readings and state, so no backend is the reference
for another:

* ``BCross``: ``m = k (w x B) / |B|^2`` from the gyroscope and magnetometer
  readings;
* ``Lovera``: ``m = B x tau / |B|^2`` with ``tau = -eps^2 Kp e - eps Kd w``;
* ``Wisniewski``: ``m = (B / |B|) x tau`` with ``tau = -Kp e - Kd w``;

where ``e`` is minus the vector part of ``q (x) q_goal^-1`` taken on the short
way round, ``w`` is the body rate (the goal is at rest) and ``B`` is the
magnetometer reading. There is no estimator, so the attitude laws use the true
state. The three magnetorquers lie along the body axes and never saturate, so
the commands equal the dipole.

A second test checks that C++ and Rust reproduce the Python history.
"""

from functools import lru_cache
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
    IGRF14,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    BCross,
    Lovera,
    Wisniewski,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "dop853", "split")
LAWS = ("bcross", "lovera", "wisniewski")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
DT = 0.5
EVERY = 2  # control period in solver steps
TF = 60.0
MAX_DIPOLE = 5.0  # A m^2, never reached
INERTIA = np.diag((0.08, 0.06, 0.03))
INITIAL_ATTITUDE = np.array([np.cos(0.25), np.sin(0.25) * 0.6, 0.0, np.sin(0.25) * 0.8])
INITIAL_RATE = (0.02, -0.015, 0.01)
GOAL = np.array([np.cos(0.1), 0.0, np.sin(0.1), 0.0])
BCROSS_GAIN = 2.0e-4
# Lovera divides by |B|^2 and Wisniewski does not, so their gains differ by
# about 1/|B| (|B| is near 4e-5 T) for dipoles of the same size.
LOVERA_KP = np.diag((2.0e-5, 3.0e-5, 4.0e-5))
LOVERA_KD = np.diag((4.0e-4, 5.0e-4, 6.0e-4))
EPSILON = 0.7
WISNIEWSKI_KP = np.diag((0.2, 0.3, 0.4))
WISNIEWSKI_KD = np.diag((4.0, 5.0, 6.0))


def _controller(law: str) -> Any:
    if law == "bcross":
        return BCross(gain=BCROSS_GAIN)
    if law == "lovera":
        return Lovera(kp=LOVERA_KP, kd=LOVERA_KD, epsilon=EPSILON)
    return Wisniewski(kp=WISNIEWSKI_KP, kd=WISNIEWSKI_KD)


def _solver(name: str) -> CoupledSolver | Solver:
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=TF,
            progress=False,
        )
    propagator = CoupledRK4Propagator if name == "rk4" else CoupledDOP853Propagator
    return CoupledSolver(propagator(DT), tf=TF, progress=False)


@lru_cache(maxsize=None)
def _run(law: str, solver_name: str, backend: str) -> dict[str, np.ndarray]:
    sensors = [
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-16, np.zeros(3)),
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-10, np.zeros(3)),
    ]
    state_machine = ADCSStateMachine(
        initial="control",
        modes=[
            ADCSMode(name="control", goal=QuaternionGoal(tuple(GOAL)), controller=_controller(law))
        ],
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=6.0, inertia=INERTIA, panels=[]),
        adcs=ADCSSubsystem(
            magnetorquers=[
                Magnetorquer((0.0, 0.0, 0.0), tuple(axis), MAX_DIPOLE) for axis in np.eye(3)
            ],
            sensors=sensors,
            N=EVERY,
            state_machine=state_machine,
        ),
    )
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    radius = 6_900_000.0
    speed = np.sqrt(environment.planetary_body.gravitational_parameter / radius)
    state = State(
        attitude=AttitudeState(orientation=INITIAL_ATTITUDE, rates=INITIAL_RATE),
        orbit=OrbitalState.from_cartesian(
            position=(radius, 0.0, 0.0),
            velocity=(0.0, speed * np.cos(1.0), speed * np.sin(1.0)),
            julian_date=2_461_000.5,
        ),
    )
    return simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver_name),
        backend=backend,
        seed=4,
        resultsformat=ResultsFormat(
            N=EVERY,
            satellite_attitude=True,
            satellite_rate=True,
            magnetometer_reading=True,
            gyroscope_reading=True,
            commanded_magnetic_dipole=True,
        ),
    ).satellites["sat_000"].fields


def _attitude_error(attitude: np.ndarray) -> np.ndarray:
    """Minus the vector part of ``q (x) q_goal^-1`` (Hamilton, scalar first)."""
    w, v = attitude[:, 0], attitude[:, 1:]
    gw, gv = GOAL[0], -GOAL[1:]
    scalar = w * gw - v @ gv
    vector = w[:, None] * gv + gw * v + np.cross(v, gv)
    return -np.sign(scalar)[:, None] * vector


def _expected_dipole(law: str, fields: dict[str, np.ndarray]) -> np.ndarray:
    field = fields["magnetometer_reading"]
    field_squared = np.sum(field * field, axis=1, keepdims=True)
    if law == "bcross":
        return BCROSS_GAIN * np.cross(fields["gyroscope_reading"], field) / field_squared
    error = _attitude_error(fields["satellite_attitude"])
    rate = fields["satellite_rate"]
    if law == "lovera":
        torque = -(EPSILON**2) * error @ LOVERA_KP.T - EPSILON * rate @ LOVERA_KD.T
        return np.cross(field, torque) / field_squared
    torque = -error @ WISNIEWSKI_KP.T - rate @ WISNIEWSKI_KD.T
    return np.cross(field / np.sqrt(field_squared), torque)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("law", LAWS)
def test_commanded_dipole_follows_the_documented_law(
    law: str, solver_name: str, backend: str
) -> None:
    fields = _run(law, solver_name, backend)
    rows = int(round(TF / (DT * EVERY))) + 1
    command = fields["commanded_magnetic_dipole"]
    assert command.shape == (rows, 3)
    expected = _expected_dipole(law, fields)
    # The commands are well above rounding and below the actuator limit, so
    # neither a zero command nor a clipped one can pass.
    assert np.abs(expected).max(axis=0).min() > 1e-2
    assert np.abs(expected).max() < 0.9 * MAX_DIPOLE
    # Same arithmetic on the same recorded numbers: worst seen 2e-16 A m^2.
    np.testing.assert_allclose(command, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("law", LAWS)
def test_closed_loop_history_agrees_across_backends(law: str, solver_name: str) -> None:
    python = _run(law, solver_name, "Python")
    for backend in ("C", "Rust"):
        native = _run(law, solver_name, backend)
        for name in (
            "satellite_attitude",
            "satellite_rate",
            "magnetometer_reading",
            "gyroscope_reading",
            "commanded_magnetic_dipole",
        ):
            # Worst difference seen 3e-12 (C++ dipole, A m^2), on commands of
            # 0.1 to 0.4 A m^2 fed back for 60 s.
            np.testing.assert_allclose(
                native[name], python[name], rtol=0.0, atol=1e-10,
                err_msg=f"{backend} {name}",
            )
