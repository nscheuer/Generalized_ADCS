"""A gyro update drives the wheel commands and the next gyro sample."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    DynamicsConfig,
    Environment,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    Passthrough,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.plain_ukf_simulate_scenarios import (
    BACKENDS,
    FILTERS,
    IDENTITY,
    _solver,
    _state,
)


@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
@pytest.mark.parametrize("solver_name", ("split", "dop853"))
@pytest.mark.parametrize("filter_name", ("batched_ukf", "sequential_srukf"))
def test_gyro_posterior_drives_the_wheels(
    filter_name: str, solver_name: str, backend: str
) -> None:
    dt = 0.25
    inertia, rotor = 0.1, 0.0005
    kp, kd = 0.01, 0.04
    prior = np.array([0.04, -0.01, 0.0])
    variance = 1e-6
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, variance * np.eye(3), np.zeros(3)
    )
    estimator = FILTERS[filter_name](IDENTITY, prior, variance * np.eye(6), 1e-8)
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), tuple(axis), rotor, 0.01, 0.1)
        for axis in np.eye(3)
    ]
    controller = AttitudeController(
        feedback=QuaternionPD(kp=kp, kd=kd),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        sensors=[gyro],
        estimator=estimator,
        reaction_wheels=wheels,
        N=1,
        state_machine=ADCSStateMachine(
            initial="point",
            modes=[
                ADCSMode(
                    "point", goal=QuaternionGoal(tuple(IDENTITY)), controller=controller
                )
            ],
        ),
    )
    state = _state(np.zeros(3))
    state.internal = WheelMomentumState(wheel_momentum=np.zeros(3))
    run = simulate(
        Satellite(SatelliteGeometry(4.0, inertia * np.eye(3), []), adcs),
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver_name, dt, 2 * dt),
        backend=backend,
        seed=5,
        resultsformat=ResultsFormat(
            gyroscope_clean=True,
            gyroscope_reading=True,
            estimated_rate=True,
            estimated_attitude=True,
            estimated_rate_covariance=True,
            reference_torque=True,
            commanded_wheel_torque=True,
        ),
    ).satellites["sat_000"]

    # With equal prior and gyro variances the first gain is I/2. Neither
    # the true rate (zero) nor the prior alone gives the right command.
    rate = (prior + run.gyroscope_reading[0]) / 2
    covariance = run.estimated_rate_covariance.reshape(3, 3, 3)
    np.testing.assert_allclose(run.estimated_rate[0], rate, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        covariance[0], variance * np.eye(3) / 2, rtol=0, atol=1e-15
    )
    assert np.min(np.linalg.eigvalsh(covariance)) > 0.0
    assert np.trace(covariance[1]) < np.trace(covariance[0])

    # At t=0 the attitude error vanishes and the inertia is spherical.
    # With three body-aligned wheels the motor commands equal the PD torque.
    first = -kd * rate
    np.testing.assert_allclose(run.reference_torque[0], first, rtol=0, atol=1e-12)
    np.testing.assert_allclose(run.commanded_wheel_torque[0], first, rtol=0, atol=1e-12)

    # Total angular momentum stays zero. The wheels carry -J*w relative to
    # the bus, and its acceleration is torque / (J - rotor) on each axis.
    true_rate = dt * first / (inertia - rotor)
    np.testing.assert_allclose(run.gyroscope_clean[1], true_rate, rtol=0, atol=1e-12)
    q, w = run.estimated_attitude[1], run.estimated_rate[1]
    # For the identity target, use the short rotation to the estimated
    # attitude. Only the wheel momentum contributes to the cross product.
    vector = q[1:] if q[0] >= 0.0 else -q[1:]
    second = kp * vector - kd * w + np.cross(w, -inertia * true_rate)
    assert np.linalg.norm(second - first) > 1e-5
    np.testing.assert_allclose(
        run.commanded_wheel_torque[1], second, rtol=0, atol=1e-12
    )
    true_rate += dt * second / (inertia - rotor)
    np.testing.assert_allclose(run.satellite_rate[2], true_rate, rtol=0, atol=1e-12)
