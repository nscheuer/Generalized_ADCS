"""Augmented estimators keep their state across Python progress chunks.

With ``progress=True`` the Python DOP853 and split solvers re-enter their
compiled loop once per chunk, so the filter state must carry from one chunk to
the next. The C++ and Rust backends run a single loop and have no such path.

The scenario is a torque-free spin about a principal axis, so the true rate is
constant and the true attitude has a closed form. Expected values come from
that closed form and from the configured gyro bias.
``conformance/solver/test_augmented_estimator_conformance.py`` runs the same
scenario without chunks on every backend.
"""

import numpy as np
import pytest

from GenADCS.backends.python import simulate
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import DE421, Earth, Environment
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
)
from GenADCS.backends.python.helpers.input_output.resultsformat import ResultsFormat
from GenADCS.backends.python.propagation import (
    CoupledDOP853Propagator,
    KeplerianOrbitalPropagator,
    RK4AttitudePropagator,
)
from GenADCS.backends.python.solver import (
    AttitudeSolver,
    CoupledSolver,
    OrbitalSolver,
    Solver,
)
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
SPIN_RATE = 0.01  # rad/s about the body z principal axis
GYRO_BIAS = np.array([1e-3, -5e-4, 2e-4])  # rad/s, true constant bias
SENSOR_SIGMA = 1e-4  # gyro [rad/s] and star tracker [rad] noise standard deviation
DT = 0.5
TF = 30.0
SENSOR_EVERY = 2  # sensor and filter period in solver steps
CHUNK_STEPS = 7  # odd, so chunk boundaries fall between filter updates
P0 = np.diag([1e-2] * 3 + [1e-4] * 3 + [1e-5] * 3 + [1e-8] * 3)
ESTIMATORS = (AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF)


def _true_attitude(t: np.ndarray) -> np.ndarray:
    # Body-from-GCRF quaternion of a constant spin w about body z from identity.
    half = 0.5 * SPIN_RATE * t
    return np.stack([np.cos(half), 0.0 * t, 0.0 * t, -np.sin(half)], axis=-1)


def _angle(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    dot = np.clip(np.abs(np.sum(qa * qb, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def _solver(name: str) -> CoupledSolver | Solver:
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=TF,
            progress=True,
            progress_chunk_steps=CHUNK_STEPS,
        )
    return CoupledSolver(
        CoupledDOP853Propagator(DT),
        tf=TF,
        progress=True,
        progress_chunk_steps=CHUNK_STEPS,
    )


@pytest.mark.parametrize("solver_name", ["dop853", "split"])
@pytest.mark.parametrize("estimator_type", ESTIMATORS, ids=lambda cls: cls.__name__)
def test_augmented_estimator_converges_across_progress_chunks(
    estimator_type: type, solver_name: str
) -> None:
    environment = Environment(planetary_body=Earth(), ephemeris=DE421())
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = State(
        AttitudeState(IDENTITY, np.array([0.0, 0.0, SPIN_RATE])),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, np.sqrt(mu / radius), 0.0], 2461000.5
        ),
    )
    noise = np.eye(3) * SENSOR_SIGMA**2
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, noise, GYRO_BIAS, estimate_bias=True
    )
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, noise, np.zeros(3)
    )
    estimator = estimator_type(
        np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0]),
        np.zeros(3),
        P0,
        1e-10,
        sensor_bias_psd=1e-14,
        estimate_external_torque=True,
        external_torque_psd=1e-16,
    )
    satellite = Satellite(
        SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05])),
        ADCSSubsystem(sensors=[gyro, tracker], estimator=estimator, N=SENSOR_EVERY),
    )
    fmt = ResultsFormat(
        N=SENSOR_EVERY,
        satellite_attitude=True,
        satellite_rate=True,
        estimated_attitude=True,
        estimated_rate=True,
        estimated_covariance=True,
        estimated_attitude_covariance=True,
        estimated_rate_covariance=True,
        estimated_sensor_biases=True,
        estimated_external_torque=True,
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver_name),
        resultsformat=fmt,
        seed=7,
    )
    samples = result.satellites["sat_000"]
    fields = samples.fields
    t = samples.times_s
    np.testing.assert_allclose(t, np.arange(0.0, TF + 0.5 * DT, SENSOR_EVERY * DT))

    # The simulated truth is the closed-form spin, so it is a valid reference.
    np.testing.assert_allclose(
        fields["satellite_rate"],
        np.tile([0.0, 0.0, SPIN_RATE], (t.size, 1)),
        atol=1e-12,
    )
    assert np.max(_angle(fields["satellite_attitude"], _true_attitude(t))) < 1e-6

    # Converged against the closed-form truth: attitude within 5 tracker sigma,
    # rate and gyro bias within one gyro sigma (initial errors: 0.1 rad,
    # 0.01 rad/s and 1.1e-3 rad/s). The true external torque is zero; the
    # estimate must stay well inside its 1e-4 N m prior sigma.
    attitude_error = _angle(fields["estimated_attitude"][-1], _true_attitude(t[-1]))
    rate_error = np.linalg.norm(fields["estimated_rate"][-1] - [0.0, 0.0, SPIN_RATE])
    bias_error = np.linalg.norm(fields["estimated_sensor_biases"][-1] - GYRO_BIAS)
    assert attitude_error < 5.0 * SENSOR_SIGMA
    assert rate_error < SENSOR_SIGMA
    assert bias_error < SENSOR_SIGMA
    assert np.linalg.norm(fields["estimated_external_torque"][-1]) < 1e-5

    # estimated_covariance is the full 12x12 matrix; the attitude and rate
    # covariance fields are its leading 3x3 blocks, and both have shrunk.
    covariance = fields["estimated_covariance"].reshape(t.size, 12, 12)
    np.testing.assert_array_equal(
        covariance[:, :3, :3].reshape(t.size, 9),
        fields["estimated_attitude_covariance"],
    )
    np.testing.assert_array_equal(
        covariance[:, 3:6, 3:6].reshape(t.size, 9), fields["estimated_rate_covariance"]
    )
    assert np.trace(covariance[-1, :3, :3]) < 1e-3 * np.trace(P0[:3, :3])
    assert np.trace(covariance[-1, 3:6, 3:6]) < 1e-3 * np.trace(P0[3:6, 3:6])
