"""Augmented estimators update and converge under every solver on every backend.

Torque-free spin about a principal axis: the true rate is constant and the true
attitude has a closed form. Every backend and solver is checked against that
closed form and the configured gyro bias, with the same tolerances. With
``sensor_every=2`` the filter updates every second step, so each prediction
must span ``2 * DT``; a prediction over ``DT`` would turn only half of the true
rotation between tracker readings.
"""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
SPIN_RATE = 0.01  # rad/s about the body z principal axis
GYRO_BIAS = np.array([1e-3, -5e-4, 2e-4])  # rad/s, true constant bias
SENSOR_SIGMA = 1e-4  # gyro [rad/s] and star tracker [rad] noise standard deviation
DT = 0.5
TF = 30.0
P0 = np.diag([1e-2] * 3 + [1e-4] * 3 + [1e-5] * 3 + [1e-8] * 3)
ESTIMATORS = ("AugmentedAttitudeMEKF", "AugmentedAttitudeUKF", "AugmentedAttitudeSRUKF")


def _true_attitude(t: np.ndarray) -> np.ndarray:
    half = 0.5 * SPIN_RATE * t
    return np.stack([np.cos(half), 0.0 * t, 0.0 * t, -np.sin(half)], axis=-1)


def _angle(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    dot = np.clip(np.abs(np.sum(qa * qb, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def _solver(backend: SimpleNamespace, name: str):
    solver = backend.solver
    propagation = backend.propagation
    if name == "split":
        return solver.Solver(
            orbital=solver.OrbitalSolver(propagation.KeplerianOrbitalPropagator(DT)),
            attitude=solver.AttitudeSolver(propagation.RK4AttitudePropagator(DT)),
            tf=TF,
            progress=False,
        )
    propagator = (
        propagation.CoupledDOP853Propagator(DT)
        if name == "dop853"
        else propagation.CoupledRK4Propagator(DT)
    )
    return solver.CoupledSolver(propagator, tf=TF, progress=False)


@pytest.mark.parametrize("sensor_every", [1, 2])
@pytest.mark.parametrize("solver_name", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("estimator_name", ESTIMATORS)
def test_augmented_estimator_converges_under_every_solver(
    solver_backend: SimpleNamespace,
    estimator_name: str,
    solver_name: str,
    sensor_every: int,
) -> None:
    adcs_path = f"GenADCS.backends.{solver_backend.name}.hardware.ADCS_subsystem"
    estimators = import_module(f"{adcs_path}.estimator")
    sensors = import_module(f"{adcs_path}.sensors")
    environment_mod = solver_backend.environment
    env = environment_mod.Environment(
        planetary_body=environment_mod.Earth(), ephemeris=environment_mod.DE421()
    )
    mu = env.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = solver_backend.state.State(
        solver_backend.state.AttitudeState(IDENTITY, [0.0, 0.0, SPIN_RATE]),
        solver_backend.state.OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, float(np.sqrt(mu / radius)), 0.0], 2461000.5
        ),
    )
    noise = np.eye(3) * SENSOR_SIGMA**2
    gyro = sensors.Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, noise, GYRO_BIAS, estimate_bias=True
    )
    tracker = sensors.AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, noise, np.zeros(3)
    )
    estimator = getattr(estimators, estimator_name)(
        np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0]),
        np.zeros(3),
        P0,
        1e-10,
        sensor_bias_psd=1e-14,
        estimate_external_torque=True,
        external_torque_psd=1e-16,
    )
    satellite = solver_backend.hardware.Satellite(
        solver_backend.hardware.SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05])),
        import_module(adcs_path).ADCSSubsystem(
            sensors=[gyro, tracker], estimator=estimator, N=sensor_every
        ),
    )
    fmt = solver_backend.ResultsFormat(
        N=sensor_every,
        satellite_attitude=True,
        satellite_rate=True,
        estimated_attitude=True,
        estimated_rate=True,
        estimated_covariance=True,
        estimated_sensor_biases=True,
        estimated_external_torque=True,
    )
    result = solver_backend.simulate(
        satellite,
        env,
        solver_backend.config.DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver_backend, solver_name),
        resultsformat=fmt,
        seed=7,
    )
    samples = result.satellites["sat_000"]
    fields = samples.fields
    t = np.asarray(samples.times_s)
    np.testing.assert_allclose(t, np.arange(0.0, TF + 0.5 * DT, sensor_every * DT))

    # The simulated truth is the closed-form spin.
    assert np.max(np.abs(fields["satellite_rate"] - [0.0, 0.0, SPIN_RATE])) < 1e-12
    assert np.max(_angle(fields["satellite_attitude"], _true_attitude(t))) < 1e-6

    # The filter moved off its prior: the attitude and rate blocks of the full
    # 12x12 covariance shrink by more than 1e3.
    covariance = fields["estimated_covariance"][-1].reshape(12, 12)
    assert np.trace(covariance[:3, :3]) < 1e-3 * np.trace(P0[:3, :3])
    assert np.trace(covariance[3:6, 3:6]) < 1e-3 * np.trace(P0[3:6, 3:6])

    # Converged to the closed-form truth (initial errors: 0.1 rad, 0.01 rad/s,
    # 1.1e-3 rad/s bias; true external torque is zero, prior sigma 1e-4 N m).
    attitude_error = _angle(fields["estimated_attitude"][-1], _true_attitude(t[-1]))
    rate_error = np.linalg.norm(fields["estimated_rate"][-1] - [0.0, 0.0, SPIN_RATE])
    bias_error = np.linalg.norm(fields["estimated_sensor_biases"][-1] - GYRO_BIAS)
    assert attitude_error < 5.0 * SENSOR_SIGMA
    assert rate_error < SENSOR_SIGMA
    assert bias_error < SENSOR_SIGMA
    assert np.linalg.norm(fields["estimated_external_torque"][-1]) < 1e-5
