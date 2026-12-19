"""A mode reset must not reuse the previous square-root filter's posterior."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware import OBC_subsystem as obc
from GenADCS.backends.python.hardware.ADCS_subsystem import AugmentedAttitudeSRUKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_reset_restarts_rate_bias_information(backend: str) -> None:
    # The gyro observes w + b. With no process noise and constant angular
    # rate the two scalar parameters are constant. Each observation adds
    # [1, 1]^T [1, 1] / R to their joint information matrix.
    q = np.array([1.0, 0.0, 0.0, 0.0])
    zero = np.zeros(3)
    noise = 5e-6
    gyro = Gyroscope(zero, q, q, 10.0, noise * np.eye(3), zero, estimate_bias=True)
    pw, pb = 2e-6, 1e-6
    filter_ = AugmentedAttitudeSRUKF(
        q,
        zero,
        np.diag([1e-5] * 3 + [pw] * 3 + [pb] * 3),
        0.0,
        propagation="constant_rate",
        initial_sensor_bias=zero,
    )
    machine = ADCSStateMachine(
        initial="run",
        modes=[
            ADCSMode(name="run", estimator=filter_),
            ADCSMode(name="restart", estimator=filter_, reset_estimator=True),
        ],
    )
    cpu = obc.OBCSubsystem(
        N=1,
        state_machine=obc.StateMachine(
            initial="first",
            modes=[
                obc.Mode("first", bindings={"adcs": "run"}),
                obc.Mode("second", bindings={"adcs": "restart"}),
            ],
            transitions=[obc.Transition("first", "second", obc.After(0.3))],
        ),
    )
    satellite = g.Satellite(
        g.SatelliteGeometry(10.0, np.eye(3), []),
        g.ADCSSubsystem(N=1, state_machine=machine, sensors=[gyro]),
        obc=cpu,
    )
    state = g.State(
        g.AttitudeState(q, zero),
        g.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461000.5),
    )
    result = g.simulate(
        satellite,
        g.Environment(planetary_body=g.Earth()),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(dt=0.1), tf=0.5, progress=False),
        backend=backend,
        seed=73,
        resultsformat=g.ResultsFormat(N=1, estimated_covariance=True),
    )
    recorded = result.satellites["sat_000"].fields["estimated_covariance"].reshape(6, 9, 9)
    for row, observations in enumerate((1, 2, 3, 1, 2, 3)):
        expected = np.linalg.inv(
            np.diag([1.0 / pw, 1.0 / pb]) + np.ones((2, 2)) * observations / noise
        )
        for axis in range(3):
            indices = [3 + axis, 6 + axis]
            np.testing.assert_allclose(
                recorded[row][np.ix_(indices, indices)], expected, atol=1e-16, rtol=1e-9
            )
