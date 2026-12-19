"""Conformance: closed-loop wheel slew, constant-rate against dynamics propagation.

A 3U CubeSat turns 120 deg on four pyramid wheels (the reaction-wheel PD
lesson setup) while the controller flies on the estimate. The only attitude
sensor is a star tracker read every 5 s, so between readings the estimate is
pure prediction. The constant-rate model does not know the commanded wheel
torque, so it needs a large white angular-acceleration PSD to follow the
slew; the dynamics model (the 0.2.2 behaviour) propagates the torque and
needs almost none (0.2.2's default unmodelled-dynamics PSD is 0).

Each model runs at the PSD that suits it (``OWN_PSD``) and both run at the
other model's PSD. The test prints attitude error and mean NEES (6 states)
for all four and asserts only the direction at each model's own PSD: the
dynamics model is more accurate. No threshold is tuned to a value.
"""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeMEKF,
    AttitudeSequentialUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import AutonomousStarTracker

TARGET = np.array([1.0, 0.0, 0.0, 0.0])
START = np.array([np.cos(np.pi / 3), 0.0, np.sin(np.pi / 3), 0.0])
TRACKER_SIGMA = 1e-4  # rad
EVERY, DT, TF = 10, 0.5, 300.0
# Constant rate: the wheels reach about 1e-3 N m / 0.03 kg m^2, i.e.
# 0.03 rad/s^2 held for tens of seconds, so (0.03)^2 * 1 s ~ 1e-3.
# Dynamics: no unmodelled torque in this scenario, near 0.2.2's default of 0.
OWN_PSD = {"constant_rate": 1e-3, "dynamics": 1e-12}


def _run(backend: str, cls, propagation: str, psd: float):
    pyramid = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1]], dtype=float)
    pyramid /= np.linalg.norm(pyramid, axis=1)[:, None]
    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0), orientation=tuple(axis), rotational_inertia=3e-5,
            max_torque=1e-3, max_momentum=0.02,
        )
        for axis in pyramid
    ]
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    tracker = AutonomousStarTracker(
        np.zeros(3), identity, identity, 1.0, np.eye(3) * TRACKER_SIGMA**2, np.zeros(3),
        fov_half_angle=0.05,
    )
    estimator = cls(
        START, np.zeros(3), np.diag([1e-6] * 3 + [1e-8] * 3), psd,
        propagation=propagation,
    )
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.004, kd=0.12),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        sensors=[tracker],
        estimator=estimator,
        reaction_wheels=wheels,
        N=EVERY,
        state_machine=ADCSStateMachine(
            initial="point",
            modes=[ADCSMode("point", goal=QuaternionGoal(tuple(TARGET)), controller=controller)],
        ),
    )
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag((0.0333, 0.0333, 0.00667)), []), adcs
    )
    environment = Environment(planetary_body=Earth(), ephemeris=DE421())
    mu = environment.planetary_body.gravitational_parameter
    state = State(
        attitude=AttitudeState(orientation=START, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(7_000_000.0, 0.0, 0.0),
            velocity=(0.0, np.sqrt(mu / 7_000_000.0), 0.0),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(len(wheels))),
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=DT), tf=TF, progress=False),
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
        backend=backend,
        resultsformat=ResultsFormat(
            N=EVERY,
            estimated_attitude=True,
            normalized_estimation_error_squared=True,
        ),
        seed=5,
    )
    run = next(iter(result.satellites.values()))
    q_true = np.asarray(run.satellite_attitude)
    q_est = np.asarray(run.estimated_attitude)
    rows = min(len(q_true), len(q_est))
    dots = np.clip(np.abs(np.sum(q_true[:rows] * q_est[:rows], axis=1)), 0.0, 1.0)
    error = np.rad2deg(2.0 * np.arccos(dots))
    nees = np.asarray(run.normalized_estimation_error_squared).reshape(-1)
    nees = nees[np.isfinite(nees)]
    return float(np.sqrt(np.mean(error**2))), float(error.max()), float(np.mean(nees))


@pytest.mark.parametrize("cls", (AttitudeMEKF, AttitudeSequentialUKF), ids=("mekf", "ukf"))
@pytest.mark.parametrize("backend", ("Python", "C", "Rust"), ids=("python", "cpp", "rust"))
def test_dynamics_model_tracks_a_wheel_slew_better_than_constant_rate(backend, cls):
    results = {}
    for propagation in ("constant_rate", "dynamics"):
        for psd_owner, psd in OWN_PSD.items():
            results[propagation, psd_owner] = _run(backend, cls, propagation, psd)
    for (propagation, psd_owner), (rms, peak, nees) in results.items():
        print(
            f"\n{backend} {cls.__name__} {propagation} at the {psd_owner} PSD "
            f"{OWN_PSD[psd_owner]:g}: attitude error RMS {rms:.4f} deg, "
            f"max {peak:.4f} deg, mean NEES {nees:.3g}"
        )
    own_constant = results["constant_rate", "constant_rate"]
    own_dynamics = results["dynamics", "dynamics"]
    assert own_dynamics[0] < own_constant[0]
