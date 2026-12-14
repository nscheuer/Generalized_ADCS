"""Conformance: the dynamics model's magnetorquer and disturbance torques.

The plain filters start at the true state with a negligible covariance and
are left to predict: the sensors either are absent or are so noisy that their
updates move the estimate by less than 1e-12. The reference is the simulated
truth, which integrates the same torques with the simulation's own RK4, not
another backend's estimate. The estimate differs from it only through the
documented approximations of the estimator model: field, position and relative
velocity interpolated linearly over a sensor tick, density, Sun and
illumination held at the tick, and RK4 substeps over the tick.

Measured at a 1 s (magnetorquer) and 2 s (disturbance) tick, on all three
backends: the magnetorquer case stays within 6.4e-5 deg of truth, the
disturbance case within 0.21 deg. The disturbance error is first order in the
step (0.104 deg with the step and tick halved), as a held input gives, while
drag spins the body up to 0.03 rad/s. The tolerances below leave a margin of
about 15 and 2.4. Leaving the torque out of the estimator moves the estimate
by up to 180 deg, which each test also checks.
"""

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    Magnetorquer,
    NRLMSISE00,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, BCross
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer

from ._plain_propagation_scenarios import BACKENDS, IDENTITY, estimator

KINDS = ("AttitudeMEKF", "AttitudeSequentialUKF")
DISTURBANCES = ("gravity_gradient", "residual_dipole", "drag", "srp")
MTQ_TOLERANCE_DEG = 1e-3
DISTURBANCE_TOLERANCE_DEG = 0.5


def _attitude_error_deg(run) -> np.ndarray:
    truth = np.asarray(run.satellite_attitude)
    estimate = np.asarray(run.estimated_attitude)
    rows = min(len(truth), len(estimate))
    dot = np.abs(np.sum(truth[:rows] * estimate[:rows], axis=1))
    return np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))


def _magnetorquer_run(backend: str, kind: str, propagation: str) -> np.ndarray:
    """600 s B-cross detumble from 0.11 rad/s; the dipoles saturate at 0.5 A m^2.

    The gyro (0.1 rad/s) and magnetometer (1 uT) noise only drives the
    controller: with a 1e-16 covariance their Kalman gain is below 1e-12.
    """
    rate = np.array([0.08, -0.06, 0.05])
    adcs = ADCSSubsystem(
        magnetorquers=[
            Magnetorquer((0, 0, 0), (1, 0, 0), 0.5),
            Magnetorquer((0, 0, 0), (0, 1, 0), 0.5),
            Magnetorquer((0, 0, 0), (0, 0, 1), 0.5),
        ],
        sensors=[
            Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-12 * np.eye(3), np.zeros(3)),
            Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-2 * np.eye(3), np.zeros(3)),
        ],
        estimator=estimator(kind, IDENTITY, rate, 1e-16, 1e-24, propagation=propagation),
        N=4,
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[ADCSMode("detumble", goal=NoGoal(), controller=BCross(gain=0.05))],
        ),
    )
    result = simulate(
        Satellite(SatelliteGeometry(12.0, np.diag((0.15, 0.12, 0.08)), []), adcs),
        Environment(planetary_body=Earth(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        State(
            AttitudeState(IDENTITY, rate),
            OrbitalState.from_cartesian((6_878_137.0, 0.0, 0.0), (0.0, 5_382.9, 5_382.9), 2_461_000.5),
        ),
        CoupledSolver(CoupledRK4Propagator(dt=0.25), tf=600.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=4, estimated_attitude=True, estimated_rate=True),
        seed=3,
    )
    return _attitude_error_deg(next(iter(result.satellites.values())))


# 3U-like box with one offset solar panel, so drag and SRP have a lever arm.
PANELS = [
    SatellitePanel((0.05, 0, 0), (0, np.pi / 2, 0), (0.1, 0.3)),
    SatellitePanel((-0.05, 0, 0), (0, -np.pi / 2, 0), (0.1, 0.3)),
    SatellitePanel((0, 0.05, 0), (-np.pi / 2, 0, 0), (0.3, 0.1)),
    SatellitePanel((0, -0.05, 0), (np.pi / 2, 0, 0), (0.3, 0.1)),
    SatellitePanel((0, 0, 0.15), (0, 0, 0), (0.1, 0.1)),
    SatellitePanel((0, 0, -0.15), (np.pi, 0, 0), (0.1, 0.1)),
    SatellitePanel((0.2, 0.1, 0.0), (0, np.pi / 2, 0), (0.3, 0.6)),
]


def _disturbance_run(backend: str, kind: str, modelled: tuple[str, ...]) -> np.ndarray:
    """1200 s at 300 km, slow tumble, truth with all four disturbance torques."""
    geometry = SatelliteGeometry(4.0, np.diag((8.3e-3, 6.3e-3, 3.3e-3)), PANELS)
    rate = np.array([0.002, -0.001, 0.003])
    result = simulate(
        Satellite(
            geometry,
            ADCSSubsystem(
                sensors=[],
                estimator=estimator(kind, IDENTITY, rate, 1e-16, 1e-24, disturbance_torques=modelled),
                N=4,
            ),
        ),
        Environment(
            planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14(), atmosphere=NRLMSISE00()
        ),
        DynamicsConfig(
            forces=[],
            torques=[
                StaticGravityGradientModel(geometry),
                StaticResidualDipoleModel(np.array([0.05, -0.03, 0.02])),
                ProjectedAreaDragTorqueModel(geometry),
                ProjectedAreaSRPTorqueModel(geometry),
            ],
        ),
        State(
            AttitudeState(IDENTITY, rate),
            OrbitalState.from_cartesian((6_678_137.0, 0.0, 0.0), (0.0, 7_726.0, 0.0), 2_461_000.5),
        ),
        CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=1200.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=4, estimated_attitude=True, estimated_rate=True),
        seed=2,
    )
    return _attitude_error_deg(next(iter(result.satellites.values())))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_magnetorquer_torque_prediction_follows_truth(backend: str, kind: str) -> None:
    error = _magnetorquer_run(backend, kind, "dynamics")
    assert error.max() < MTQ_TOLERANCE_DEG, error.max()
    assert _magnetorquer_run(backend, kind, "constant_rate").max() > 10.0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_disturbance_torque_prediction_follows_truth(backend: str, kind: str) -> None:
    error = _disturbance_run(backend, kind, DISTURBANCES)
    assert error.max() < DISTURBANCE_TOLERANCE_DEG, error.max()
    assert _disturbance_run(backend, kind, ()).max() > 10.0
