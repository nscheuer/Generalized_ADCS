"""Shared CHAOS8 magnetometer simulation for reference and backend comparisons."""

from functools import cache

import numpy as np

from GenADCS import (
    CHAOS8,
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
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "dop853", "split")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
POSITION_M = (-5_000_000.0, -3_000_000.0, 4_200_000.0)
VELOCITY_M_S = (3_000.0, -6_000.0, -700.0)
EPOCH_UTC_JD = 2_460_310.5  # 2024-01-01T00:00 UTC
DT = 1.0
TF = 60.0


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
def clean_readings(include_static: bool, solver_name: str, backend: str) -> np.ndarray:
    magnetometer = Magnetometer(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-18, np.zeros(3)
    )
    satellite = Satellite(
        SatelliteGeometry(mass=6.0, inertia=np.diag((0.08, 0.06, 0.03)), panels=[]),
        ADCSSubsystem(sensors=[magnetometer]),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), magnetic_field=CHAOS8(include_static)),
        DynamicsConfig(forces=[], torques=[]),
        State(
            AttitudeState(IDENTITY, (0.01, -0.02, 0.015)),
            OrbitalState.from_cartesian(POSITION_M, VELOCITY_M_S, EPOCH_UTC_JD),
        ),
        _solver(solver_name),
        backend=backend,
        resultsformat=ResultsFormat(magnetometer_clean=True),
    )
    return result.satellites["sat_000"].fields["magnetometer_clean"]
