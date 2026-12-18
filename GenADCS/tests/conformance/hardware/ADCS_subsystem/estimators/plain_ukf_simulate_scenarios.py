"""Scenarios for the plain UKF-family filters through ``simulate()``.

Shared by the conformance test (closed form and known truth) and the
differential test (cross-backend agreement). Runs are cached per process, so
the two files and their parametrized cases do not repeat a simulation.
"""

from functools import lru_cache
from typing import Any

import numpy as np

from GenADCS import (
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    KeplerianOrbitalPropagator,
    OnboardInputs,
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
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeBatchedUKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
)

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "dop853", "split")
FILTERS: dict[str, Any] = {
    "sequential_ukf": AttitudeSequentialUKF,
    "sequential_srukf": AttitudeSequentialSRUKF,
    "batched_ukf": AttitudeBatchedUKF,
}
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
POSITION_M = (6_878_137.0, 0.0, 0.0)
VELOCITY_M_S = (0.0, 7_612.6, 0.0)
EPOCH_UTC_JD = 2_461_000.5

# Gyro-only scenario (closed form).
GYRO_DT = 0.5
GYRO_EVERY = 2  # sensor and filter period in solver steps
GYRO_TF = 20.0
GYRO_COVARIANCE = np.diag([1e-6, 4e-6, 9e-6])  # (rad/s)^2
ACCELERATION_PSD = np.diag([1e-7, 2e-7, 3e-7])  # rad^2/s^3
PRIOR_RATE = np.array([0.05, -0.02, 0.03])  # rad/s, away from the true rate
PRIOR_RATE_COVARIANCE = np.diag([1e-3, 2e-3, 3e-3])

# Tracking scenario (known truth).
TRACK_DT = 0.25
TRACK_EVERY = 4
TRACK_TF = 120.0
TRUE_RATE = np.array([0.001, -0.0015, 0.002])  # rad/s, constant (spherical inertia)
# Over the north pole on a polar orbit: the star tracker boresight (body +z)
# starts at the zenith, 110 deg from the Sun, and turns less than 20 deg in the
# run, so the tracker reads on every tick.
TRACK_POSITION_M = (0.0, 0.0, 6_878_137.0)
TRACK_VELOCITY_M_S = (7_612.6, 0.0, 0.0)
STAR_TRACKER_FOV_HALF_ANGLE = 0.3  # rad
TRACK_PRIOR_ROTATION = np.array([0.3, -0.25, 0.2])  # rad, error of the first guess
TRACK_PRIOR_RATE = np.array([0.0, 0.0, 0.0])
STAR_TRACKER_SIGMA = 1e-4  # rad per axis
TRACK_GYRO_SIGMA = 1e-4  # rad/s per axis
MAGNETOMETER_SIGMA = 1e-7  # T per axis
TRACK_ACCELERATION_PSD = 1e-10


def _solver(name: str, dt: float, tf: float) -> CoupledSolver | Solver:
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
            tf=tf,
        )
    propagator = CoupledRK4Propagator if name == "rk4" else CoupledDOP853Propagator
    return CoupledSolver(propagator(dt), tf=tf, progress=False)


def _state(
    rate: np.ndarray,
    position: tuple[float, float, float] = POSITION_M,
    velocity: tuple[float, float, float] = VELOCITY_M_S,
) -> State:
    return State(
        AttitudeState(IDENTITY, rate),
        OrbitalState.from_cartesian(position, velocity, EPOCH_UTC_JD),
    )


def rotation_vector_quaternion(vector: np.ndarray) -> np.ndarray:
    """Scalar-first unit quaternion of a rotation vector [rad]."""
    angle = float(np.linalg.norm(vector))
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * vector / angle))


@lru_cache(maxsize=None)
def run_gyro_only(filter_name: str, solver_name: str, backend: str) -> dict[str, np.ndarray]:
    """One body-aligned gyroscope: every update is linear in the rate."""
    prior = np.zeros((6, 6))
    prior[:3, :3] = 1e-2 * np.eye(3)
    prior[3:, 3:] = PRIOR_RATE_COVARIANCE
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, GYRO_COVARIANCE, np.zeros(3))
    # The constant-rate model is what makes every update linear in the rate.
    estimator = FILTERS[filter_name](
        IDENTITY, PRIOR_RATE, prior, ACCELERATION_PSD, propagation="constant_rate"
    )
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag([0.03, 0.04, 0.05]), []),
        ADCSSubsystem(sensors=[gyro], estimator=estimator, N=GYRO_EVERY),
    )
    return simulate(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        _state(np.array([0.01, -0.015, 0.02])),
        _solver(solver_name, GYRO_DT, GYRO_TF),
        backend=backend,
        seed=5,
        resultsformat=ResultsFormat(
            N=GYRO_EVERY,
            gyroscope_reading=True,
            estimated_attitude=True,
            estimated_rate=True,
            estimated_attitude_covariance=True,
            estimated_rate_covariance=True,
        ),
    ).satellites["sat_000"].fields


@lru_cache(maxsize=None)
def run_tracking(filter_name: str, solver_name: str, backend: str) -> dict[str, np.ndarray]:
    """Gyroscope, magnetometer and star tracker with noise, from a wrong first guess.

    The inertia is spherical and there is no torque, so the true rate is
    constant, which is the filters' own process model.
    """
    sensors = [
        Gyroscope(
            np.zeros(3), IDENTITY, IDENTITY, 10.0,
            np.eye(3) * TRACK_GYRO_SIGMA**2, np.zeros(3),
        ),
        Magnetometer(
            np.zeros(3), IDENTITY, IDENTITY, 1e-3,
            np.eye(3) * MAGNETOMETER_SIGMA**2, np.zeros(3),
        ),
        AutonomousStarTracker(
            np.zeros(3), IDENTITY, IDENTITY, 1.0,
            np.eye(3) * STAR_TRACKER_SIGMA**2, np.zeros(3),
            fov_half_angle=STAR_TRACKER_FOV_HALF_ANGLE,
        ),
    ]
    estimator = FILTERS[filter_name](
        rotation_vector_quaternion(TRACK_PRIOR_ROTATION),
        TRACK_PRIOR_RATE,
        np.diag([0.25] * 3 + [1e-3] * 3),
        TRACK_ACCELERATION_PSD,
    )
    satellite = Satellite(
        SatelliteGeometry(10.0, np.diag([0.1, 0.1, 0.1]), []),
        ADCSSubsystem(sensors=sensors, estimator=estimator, N=TRACK_EVERY),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        _state(TRUE_RATE, TRACK_POSITION_M, TRACK_VELOCITY_M_S),
        _solver(solver_name, TRACK_DT, TRACK_TF),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        seed=11,
        resultsformat=ResultsFormat(
            N=TRACK_EVERY,
            satellite_attitude=True,
            satellite_rate=True,
            gyroscope_reading=True,
            magnetometer_reading=True,
            autonomous_star_tracker_reading=True,
            estimated_attitude=True,
            estimated_rate=True,
            estimated_attitude_covariance=True,
            estimated_rate_covariance=True,
        ),
    )
    return result.satellites["sat_000"].fields
