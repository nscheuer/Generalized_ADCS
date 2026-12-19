"""The controller acts on the estimate, never on the true state, on every backend."""

from types import SimpleNamespace

import numpy as np

from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Environment,
    OnboardInputs,
    OrbitalState,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
# 30 deg about body +y.
Q0 = np.array([np.cos(np.radians(15.0)), 0.0, np.sin(np.radians(15.0)), 0.0])


def _run(backend: SimpleNamespace, estimator):
    axes = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1]], dtype=float)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=tuple(axis),
            rotational_inertia=5e-6,
            max_torque=1e-3,
            max_momentum=0.02,
        )
        for axis in axes
    ]
    sensors = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, np.zeros(3)),
        AutonomousStarTracker(
            np.zeros(3),
            IDENTITY,
            IDENTITY,
            1.0,
            np.eye(3) * 1e-6,
            np.zeros(3),
            fov_half_angle=np.radians(5.0),
        ),
    ]
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.004, kd=0.12),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    machine = ADCSStateMachine(
        initial="point",
        modes=[
            ADCSMode(
                "point", goal=QuaternionGoal(tuple(IDENTITY)), controller=controller
            )
        ],
    )
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        sensors=sensors,
        estimator=estimator,
        N=1,
        state_machine=machine,
    )
    sat = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.diag([0.035, 0.034, 0.007])),
        adcs=adcs,
    )
    env = Environment(ephemeris=DE421())
    mu = env.planetary_body.gravitational_parameter
    radius = 7.0e6
    state = State(
        attitude=AttitudeState(orientation=tuple(Q0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(radius, 0.0, 0.0),
            velocity=(0.0, float(np.sqrt(mu / radius)), 0.0),
            julian_date=2_451_545.0,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(4)),
    )
    has_est = estimator is not None
    fmt = backend.ResultsFormat(
        estimated_attitude=has_est, estimated_rate=has_est, reference_torque=True
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=10.0, progress=False)
    result = backend.simulate(
        sat,
        env,
        DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        resultsformat=fmt,
        onboard_inputs=(
            OnboardInputs(wheel_momentum="ideal")
            if has_est
            else OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")
        ),
        seed=1,
    )
    return result.satellites["sat_000"]


def test_failing_estimator_does_not_reproduce_truth_feedback(
    solver_backend: SimpleNamespace,
) -> None:
    """A filter started from an unusable prior (P0 = 1e300 rad^2) must not
    yield the trajectory of a controller fed the true state.

    Expected from first principles, not from another backend: the controller
    sees only the estimate, so either the estimate differs from the truth and
    so does the trajectory, or the estimate is non-finite and so is every
    torque computed from it (or the run stops with an error).
    """
    truth_feedback = _run(solver_backend, None)
    p0 = np.diag([1e300] * 3 + [1e-6] * 3)
    try:
        run = _run(solver_backend, AttitudeMEKF(Q0, np.zeros(3), p0, 1e-8))
    except ValueError as exc:
        # A missing telemetry selection must not count as an estimator fault.
        assert "estimator failure" in str(exc).lower()
        return

    attitude = np.asarray(run.satellite_attitude)
    assert not np.array_equal(
        attitude, np.asarray(truth_feedback.satellite_attitude)
    ), "closed loop with an estimator reproduced the truth-feedback trajectory"

    estimate = np.asarray(run.estimated_attitude)
    torque = np.asarray(run.reference_torque)
    bad = ~np.all(np.isfinite(estimate), axis=1)
    assert np.all(
        ~np.all(np.isfinite(torque[bad]), axis=1)
    ), f"{int(bad.sum())} rows with a non-finite estimate produced a finite torque"
