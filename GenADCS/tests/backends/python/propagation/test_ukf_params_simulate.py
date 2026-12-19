"""simulate() must run the UKF kernels with the estimator's alpha/beta/kappa.

The expected estimates are direct kernel steps with the configured
parameters, fed the readings and magnetic field that the run logged. A
magnetometer makes the update nonlinear, so the parameters change the result.
Row 0 checks each propagator's initial update and row 1 its in-loop update.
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
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    attitude_batched_ukf,
    attitude_sequential_srukf,
    attitude_sequential_ukf,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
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
ALPHA, BETA, KAPPA = 1e-3, 1.5, 0.5
DT = 0.25

FILTERS = {
    "ukf": (AttitudeSequentialUKF, attitude_sequential_ukf.step),
    "srukf": (AttitudeSequentialSRUKF, attitude_sequential_srukf.step),
    "batched_ukf": (AttitudeBatchedUKF, attitude_batched_ukf.step),
}


def _coupled_rk4() -> CoupledSolver:
    return CoupledSolver(CoupledRK4Propagator(dt=DT), tf=2 * DT)


def _coupled_dop853() -> CoupledSolver:
    return CoupledSolver(CoupledDOP853Propagator(DT), tf=2 * DT)


def _split() -> Solver:
    return Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
        attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
        tf=2 * DT,
    )


SOLVERS: dict[str, Callable[[], Any]] = {
    "coupled_rk4": _coupled_rk4,
    "coupled_dop853": _coupled_dop853,
    "split": _split,
}


@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("filter_name", FILTERS)
def test_simulate_uses_estimator_ukf_parameters(filter_name: str, solver_name: str) -> None:
    estimator_cls, kernel_step = FILTERS[filter_name]
    sensors: list[Sensor] = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-4, np.zeros(3)),
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-12, np.zeros(3)),
    ]
    q0 = rotation_vector_to_quaternion(np.array([0.6, -0.5, 0.4]))
    w0 = np.array([0.01, -0.02, 0.015])
    p0 = np.diag([0.5, 0.5, 0.5, 1e-2, 1e-2, 1e-2])
    # The reference below is the constant-rate kernel step, so the run uses
    # that process model too; the dynamics model has its own tests.
    estimator = estimator_cls(
        q0, w0, p0, 1e-8, alpha=ALPHA, beta=BETA, kappa=KAPPA,
        propagation="constant_rate",
    )
    environment = Environment(
        planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()
    )
    satellite = Satellite(
        SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05]), []),
        ADCSSubsystem(sensors=sensors, estimator=estimator),
    )
    state = State(
        AttitudeState(IDENTITY, np.array([0.01, -0.015, 0.02])),
        OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
        ),
    )
    fmt = ResultsFormat(
        estimated_attitude=True,
        estimated_rate=True,
        estimated_covariance=True,
        gyroscope_reading=True,
        magnetometer_reading=True,
        magnetic_field=True,
    )
    dynamics = DynamicsConfig(forces=[], torques=[])
    result = simulate(
        satellite, environment, dynamics, state, SOLVERS[solver_name](),
        backend="Python", resultsformat=fmt, seed=7,
        onboard_inputs=OnboardInputs(orbit="ideal"),
    )
    fields = result.satellites["sat_000"].fields

    config = prepare_sensors(sensors, environment)
    q, w, p, psd = estimator.prepare()
    for row, dt in enumerate((0.0, DT)):
        readings = np.concatenate(
            (fields["gyroscope_reading"][row], fields["magnetometer_reading"][row])
        )
        references = np.vstack(
            (fields["magnetic_field"][row], np.zeros(3), np.zeros(3))
        )
        expected = kernel_step(
            q, w, p, psd, dt, readings, config, references=references,
            alpha=ALPHA, beta=BETA, kappa=KAPPA,
        )
        if row == 0:
            # The parameters must matter here, or this test proves nothing.
            default = kernel_step(
                q, w, p, psd, dt, readings, config, references=references
            )
            assert np.abs(expected[0] - default[0]).max() > 1e-2
            assert np.abs(expected[2] - default[2]).max() > 1e-2
        np.testing.assert_allclose(
            fields["estimated_attitude"][row], expected[0], rtol=0.0, atol=1e-10
        )
        np.testing.assert_allclose(
            fields["estimated_rate"][row], expected[1], rtol=0.0, atol=1e-10
        )
        np.testing.assert_allclose(
            fields["estimated_covariance"][row], expected[2].ravel(), rtol=0.0, atol=1e-10
        )
        q, w, p = expected
