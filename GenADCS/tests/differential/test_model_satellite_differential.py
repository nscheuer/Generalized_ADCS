"""Python, C++ and Rust agree when the flight software assumes a wrong satellite.

The model satellite has 10 % more inertia, a wheel axis tilted by 2 degrees,
a magnetometer believed misaligned by 1 degree and a magnetometer noise model
ten times the true one. A MEKF feeds a feedback-linearised controller for
200 s. The sensor noise is tiny (about 1e-7 in each reading), so the
backends' different noise streams move the runs by a few 1e-7 rad at most;
the model's own effect on the attitude is above 1e-3.
"""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
)

INERTIA = np.array([[0.030, 0.001, -0.002], [0.001, 0.040, 0.0015], [-0.002, 0.0015, 0.050]])
Q0 = np.array([0.96, 0.1, -0.2, 0.15]) / np.linalg.norm([0.96, 0.1, -0.2, 0.15])


def _satellite(inertia: np.ndarray, tilt_deg: float, mag_mis_deg: float, mag_std: float) -> Satellite:
    zero, unit = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
    half = np.radians(mag_mis_deg) / 2.0
    mag_mis = np.array([np.cos(half), np.sin(half), 0.0, 0.0])
    axes = np.eye(3)
    tilt = np.radians(tilt_deg)
    axes[0] = (np.cos(tilt), np.sin(tilt), 0.0)
    adcs = ADCSSubsystem(
        reaction_wheels=[ReactionWheel(zero, tuple(a), 1e-5, 5e-3, 5e-2) for a in axes],
        sensors=[
            Gyroscope(zero, unit, unit, 10.0, np.eye(3) * 1e-14, zero),
            Magnetometer(zero, unit, mag_mis, 1e-3, np.eye(3) * mag_std**2, zero),
            AutonomousStarTracker(
                zero, unit, unit, 10.0, np.eye(3) * 1e-14, zero, fov_half_angle=0.1
            ),
        ],
        estimator=AttitudeMEKF(
            quaternion=Q0,
            rate=np.zeros(3),
            covariance=np.diag([1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4]),
            acceleration_psd=1e-8,
        ),
        N=5,
        state_machine=ADCSStateMachine(
            initial="point",
            modes=[
                ADCSMode(
                    "point",
                    goal=QuaternionGoal((1.0, 0.0, 0.0, 0.0)),
                    controller=AttitudeController(
                        feedback=MRPFeedbackLinearized(kp=0.01, kd=0.14),
                        feedforward=Passthrough(),
                        allocator=L2Allocator(),
                    ),
                )
            ],
        ),
    )
    return Satellite(SatelliteGeometry(4.0, inertia), adcs=adcs)


@pytest.mark.parametrize("propagator", ["rk4", "dop853"])
def test_mismatched_model_closed_loop_matches_across_backends(propagator: str) -> None:
    truth = _satellite(INERTIA, 0.0, 0.0, 1e-9)
    model = _satellite(1.1 * INERTIA, 2.0, 1.0, 1e-8)
    prop = CoupledRK4Propagator(0.1) if propagator == "rk4" else CoupledDOP853Propagator(0.1)
    state = State(
        AttitudeState(list(Q0), [0.01, -0.02, 0.015]),
        OrbitalState.from_cartesian([7_000_000.0, 0.0, 0.0], [0.0, 6_800.0, 3_100.0], 2461000.5),
        WheelMomentumState(wheel_momentum=[0.0, 0.0, 0.0]),
    )
    fmt = ResultsFormat(
        N=10,
        reference_torque=True,
        commanded_wheel_torque=True,
        estimated_attitude=True,
        estimated_rate=True,
    )
    results = {
        backend: simulate(
            truth,
            Environment(ephemeris=DE421(), magnetic_field=IGRF14()),
            DynamicsConfig(forces=[], torques=[]),
            state,
            CoupledSolver(prop, tf=200.0, progress=False),
            backend=backend,
            resultsformat=fmt,
            seed=11,
            model_satellite=model,
            onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
        ).satellites["sat_000"]
        for backend in ("Python", "C", "Rust")
    }
    reference = results["Python"]
    without = simulate(
        truth,
        Environment(ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(prop, tf=200.0, progress=False),
        resultsformat=fmt,
        seed=11,
        onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
    ).satellites["sat_000"]
    # The model changes the run (so the comparison below exercises it).
    assert np.abs(reference.satellite_attitude - without.satellite_attitude).max() > 1e-3
    for backend in ("C", "Rust"):
        run = results[backend]
        np.testing.assert_allclose(run.times_s, reference.times_s, rtol=0.0, atol=1e-12)
        for name in (
            "satellite_attitude",
            "satellite_rate",
            "satellite_wheel_momenta",
            "estimated_attitude",
            "estimated_rate",
        ):
            np.testing.assert_allclose(
                getattr(run, name), getattr(reference, name), rtol=0.0, atol=1e-5,
                err_msg=f"{name} on {backend}",
            )
        for name in ("reference_torque", "commanded_wheel_torque"):
            np.testing.assert_allclose(
                getattr(run, name), getattr(reference, name), rtol=0.0, atol=1e-8,
                err_msg=f"{name} on {backend}",
            )
