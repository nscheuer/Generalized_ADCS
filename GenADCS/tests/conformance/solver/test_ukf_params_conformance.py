"""Every backend's simulate() honours the UKF alpha/beta/kappa.

With a magnetometer and a wide prior the first update is nonlinear, and a
direct kernel step moves the first estimate by about 0.07 per quaternion
component between alpha = 1e-3 and alpha = 1. A simulate() run must move by
the same order, whichever propagator runs it.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from GenADCS import OnboardInputs

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import DE421, IGRF14, Earth, Environment
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeBatchedUKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    rotation_vector_to_quaternion,
)
from GenADCS.backends.python.propagation import (
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    KeplerianOrbitalPropagator,
    RK4AttitudePropagator,
)
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import (
    AttitudeSolver,
    CoupledSolver,
    OrbitalSolver,
    Solver,
)
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
DT = 0.25

FILTERS = {
    "ukf": AttitudeSequentialUKF,
    "srukf": AttitudeSequentialSRUKF,
    "batched_ukf": AttitudeBatchedUKF,
}
SOLVERS: dict[str, Callable[[], Any]] = {
    "coupled_rk4": lambda: CoupledSolver(CoupledRK4Propagator(dt=DT), tf=DT),
    "coupled_dop853": lambda: CoupledSolver(CoupledDOP853Propagator(DT), tf=DT),
    "split": lambda: Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
        attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
        tf=DT,
    ),
}


def _first_estimate(backend: str, estimator_cls: Any, solver: Any, alpha: float) -> np.ndarray:
    sensors: list[Sensor] = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-4, np.zeros(3)),
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-12, np.zeros(3)),
    ]
    estimator = estimator_cls(
        rotation_vector_to_quaternion(np.array([0.6, -0.5, 0.4])),
        np.array([0.01, -0.02, 0.015]),
        np.diag([0.5, 0.5, 0.5, 1e-2, 1e-2, 1e-2]),
        1e-8,
        alpha=alpha,
    )
    result = simulate(
        Satellite(
            SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05]), []),
            ADCSSubsystem(sensors=sensors, estimator=estimator),
        ),
        Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        State(
            AttitudeState(IDENTITY, np.array([0.01, -0.015, 0.02])),
            OrbitalState.from_cartesian(
                (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
            ),
        ),
        solver,
        backend=backend,
        onboard_inputs=OnboardInputs(orbit="ideal"),
        resultsformat=ResultsFormat(estimated_attitude=True),
        seed=7,
    )
    return result.satellites["sat_000"].fields["estimated_attitude"][0]


@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("filter_name", FILTERS)
@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_simulate_honours_ukf_alpha(backend: str, filter_name: str, solver_name: str) -> None:
    estimator_cls = FILTERS[filter_name]
    make_solver = SOLVERS[solver_name]
    q_default = _first_estimate(backend, estimator_cls, make_solver(), 1.0)
    q_small = _first_estimate(backend, estimator_cls, make_solver(), 1e-3)
    assert np.abs(q_small - q_default).max() > 1e-2
