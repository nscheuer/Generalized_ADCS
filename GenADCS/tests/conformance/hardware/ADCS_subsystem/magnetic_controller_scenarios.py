"""Shared magnetic controller simulations for law and backend comparisons."""

from functools import cache
from typing import Any

import numpy as np

from GenADCS import OnboardInputs
from GenADCS import (
    IGRF14,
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
    Magnetorquer,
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
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    BCross,
    Lovera,
    Wisniewski,
    WisniewskiPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "dop853", "split")
LAWS = ("bcross", "lovera", "wisniewski", "wisniewski_pd")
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
# Lovera divides by |B|^2 and WisniewskiPD does not, so their gains differ by
# about 1/|B| (|B| is near 4e-5 T) for dipoles of the same size.
LOVERA_KP = np.diag((2.0e-5, 3.0e-5, 4.0e-5))
LOVERA_KD = np.diag((4.0e-4, 5.0e-4, 6.0e-4))
EPSILON = 0.7
WISNIEWSKI_PD_KP = np.diag((0.2, 0.3, 0.4))
WISNIEWSKI_PD_KD = np.diag((4.0, 5.0, 6.0))
# Sliding-mode Wisniewski: torque gains in 1/s (lambda_s) and N m (lambda_q).
WISNIEWSKI_LAMBDA_S = np.array([[0.010, 0.001, 0.0], [0.0, 0.012, 0.0], [0.002, 0.0, 0.015]])
WISNIEWSKI_LAMBDA_Q = np.diag((2.0e-3, 3.0e-3, 4.0e-3))


def _controller(law: str, compensate: bool) -> Any:
    if law == "bcross":
        return BCross(gain=BCROSS_GAIN)
    if law == "lovera":
        return Lovera(kp=LOVERA_KP, kd=LOVERA_KD, epsilon=EPSILON, gyro_compensation=compensate)
    if law == "wisniewski":
        return Wisniewski(
            lambda_s=WISNIEWSKI_LAMBDA_S,
            lambda_q=WISNIEWSKI_LAMBDA_Q,
            gyro_compensation=compensate,
        )
    return WisniewskiPD(kp=WISNIEWSKI_PD_KP, kd=WISNIEWSKI_PD_KD, gyro_compensation=compensate)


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


@cache
def run_magnetic_controller(
    law: str, solver_name: str, backend: str, compensate: bool = False
) -> dict[str, np.ndarray]:
    sensors = [
        Magnetometer(
            np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-16, np.zeros(3)
        ),
        Gyroscope(
            np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-10, np.zeros(3)
        ),
    ]
    state_machine = ADCSStateMachine(
        initial="control",
        modes=[
            ADCSMode(
                name="control",
                goal=QuaternionGoal(tuple(GOAL)),
                controller=_controller(law, compensate),
            )
        ],
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=6.0, inertia=INERTIA, panels=[]),
        adcs=ADCSSubsystem(
            magnetorquers=[
                Magnetorquer((0.0, 0.0, 0.0), tuple(axis), MAX_DIPOLE)
                for axis in np.eye(3)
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
    return (
        simulate(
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
                reference_torque=True,
            ),
            onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal"),
        )
        .satellites["sat_000"]
        .fields
    )
