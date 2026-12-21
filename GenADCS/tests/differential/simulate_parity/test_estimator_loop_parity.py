"""Estimator, controller and goal together through simulate(), with realistic noise.

The sensors carry the noise of a small spacecraft (gyro 1e-4 rad/s, magnetometer
5e-8 T, star tracker 5e-5 rad, coarse Sun sensor) and are seeded, so every
backend sees the same readings (see ``test_sensor_noise_parity.py``). The
controller acts on the estimate and the goal on the estimated orbit's
reference, so any estimator difference feeds the truth through the wheel
torque. Three kinds of check:

* the truth states and commands against Python;
* the estimates against Python;
* the two compiled backends against each other, which share their filters and
  so must agree to rounding whatever Python does.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    Magnetorquer,
    OnboardInputs,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware import (
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    NoDesaturation,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AttitudeEKF,
    AttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    NadirGoal,
    QuaternionGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
)

from ._harness import (
    IDENTITY,
    NATIVE,
    STATE_TOL,
    Case,
    assert_fields_match,
    environment,
    fmt,
    initial_state,
    make_solver,
    no_disturbances,
    run_case,
)

DT = 0.5
TF = 30.0
INERTIA = np.diag((0.08, 0.06, 0.03))
GOAL_Q = np.array([math.cos(0.15), 0.0, math.sin(0.15), 0.0])
FIELDS = (
    "satellite_attitude", "satellite_rate", "satellite_wheel_momenta",
    "estimated_attitude", "estimated_rate", "estimated_covariance",
    "commanded_wheel_torque", "reference_torque", "goal_attitude",
    "gyroscope_reading", "magnetometer_reading", "autonomous_star_tracker_reading",
)
ESTIMATORS = {
    "mekf": lambda: AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-3, 1e-9),
    "ekf": lambda: AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7) * 1e-3, 1e-9),
}
# The tracker looks along body -Z: NadirGoal points +Z at the Earth, and a
# tracker facing the Earth's disc gives no reading.
TRACKER_MOUNT = np.array([0.0, 1.0, 0.0, 0.0])
GOALS = {"quaternion": lambda: QuaternionGoal(tuple(GOAL_Q)), "nadir": NadirGoal}


def _case(estimator: str, goal: str, solver: str) -> Case:
    zeros = np.zeros(3)
    sensors = [
        Gyroscope(zeros, IDENTITY, IDENTITY, 10.0, (1e-4) ** 2 * np.eye(3), zeros),
        Magnetometer(zeros, IDENTITY, IDENTITY, 1e-3, (5e-8) ** 2 * np.eye(3), zeros),
        AutonomousStarTracker(zeros, TRACKER_MOUNT, IDENTITY, 10.0, (5e-5) ** 2 * np.eye(3), zeros),
        CoarseSunSensor(zeros, IDENTITY, IDENTITY, np.array([1.0, 0.0, 0.0]), 1.0, 10.0, 1e-6, 0.0, np.pi / 2),
    ]
    wheels = [ReactionWheel(zeros, tuple(a), 1e-4, 0.05, 0.5) for a in np.eye(3)]
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=np.diag((0.05, 0.06, 0.07)), kd=np.diag((0.3, 0.3, 0.3))),
        feedforward=Passthrough(), allocator=L2Allocator(), desaturation=NoDesaturation(),
    )
    # Goal and controller reach the ADCS through a state machine so the goal is explicit.
    from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine

    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        magnetorquers=[Magnetorquer(zeros, tuple(a), 0.3) for a in np.eye(3)],
        sensors=sensors,
        estimator=ESTIMATORS[estimator](),
        N=2,
        state_machine=ADCSStateMachine(
            initial="point", modes=[ADCSMode("point", goal=GOALS[goal](), controller=controller)]
        ),
    )
    return Case(
        Satellite(SatelliteGeometry(6.0, INERTIA, []), adcs=adcs),
        environment(ephemeris=True),
        no_disturbances(),
        initial_state(rates=(0.02, -0.01, 0.015), wheel_count=3),
        make_solver(solver, DT, TF),
        fmt(N=2, **{name: True for name in FIELDS}),
        seed=5,
        onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
    )


PARAMS = [(e, g, s) for e in ESTIMATORS for g in GOALS for s in ("rk4", "split")]
IDS = ["-".join(p) for p in PARAMS]


def _run(params: tuple[str, str, str], backend: str) -> dict[str, np.ndarray]:
    return run_case("est-" + "-".join(params), lambda: _case(*params), backend)


@pytest.mark.parametrize("backend", NATIVE)
@pytest.mark.parametrize("params", PARAMS, ids=IDS)
def test_truth_and_commands_match_python(params: tuple[str, str, str], backend: str) -> None:
    ref, act = _run(params, "Python"), _run(params, backend)
    rtol, atol = STATE_TOL[params[2]]
    # Measured worst differences over these cases: 9e-11 (truth states and the
    # readings taken from them), 9e-13 N m (commands). Rounding grows in the
    # loop (a 1e-16 difference becomes 1e-11 in 30 s), so the readings follow the
    # truth tolerance here; the open-loop readings are compared tighter in
    # test_sensor_noise_parity.py.
    spec = {n: (rtol, atol) for n in ("gyroscope_reading", "magnetometer_reading", "autonomous_star_tracker_reading",
                                      "satellite_attitude", "satellite_rate", "satellite_wheel_momenta", "goal_attitude")}
    spec.update({n: (0.0, 1e-10) for n in ("commanded_wheel_torque", "reference_torque")})
    assert_fields_match(ref, act, spec, label=f"{backend} {'-'.join(params)}")


@pytest.mark.parametrize("backend", NATIVE)
@pytest.mark.parametrize("params", PARAMS, ids=IDS)
def test_estimates_match_python(params: tuple[str, str, str], backend: str) -> None:
    ref, act = _run(params, "Python"), _run(params, backend)
    # Measured worst differences: 7e-11 (attitude), 3e-11 (rate), 1e-16 (covariance).
    spec = {"estimated_attitude": (0.0, 1e-9), "estimated_rate": (0.0, 1e-9), "estimated_covariance": (1e-8, 1e-14)}
    assert_fields_match(ref, act, spec, label=f"{backend} {'-'.join(params)}")


@pytest.mark.parametrize("params", PARAMS, ids=IDS)
def test_compiled_backends_agree_with_each_other(params: tuple[str, str, str]) -> None:
    cpp, rust = _run(params, "C"), _run(params, "Rust")
    spec = {n: (1e-9, 1e-10) for n in ("satellite_attitude", "satellite_rate", "estimated_attitude",
                                       "estimated_rate", "satellite_wheel_momenta")}
    spec["estimated_covariance"] = (1e-8, 1e-14)
    spec["commanded_wheel_torque"] = (0.0, 1e-10)
    assert_fields_match(cpp, rust, spec, label="C vs Rust " + "-".join(params))


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("params", PARAMS[:2], ids=IDS[:2])
def test_estimate_tracks_truth(params: tuple[str, str, str], backend: str) -> None:
    """With the filter and controller in the loop the estimate follows the truth (any backend)."""
    run = _run(params, backend)
    q, qe = run["satellite_attitude"], run["estimated_attitude"]
    err = 2.0 * np.arccos(np.clip(np.abs(np.sum(q * qe, axis=1)), 0.0, 1.0))
    assert np.all(np.isfinite(err))
    assert err[-1] < math.radians(2.0)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("params", PARAMS, ids=IDS)
def test_star_tracker_reports_throughout(params: tuple[str, str, str], backend: str) -> None:
    """The tracker faces away from the Earth and the Sun, so it feeds the filter in every row."""
    reading = np.asarray(_run(params, backend)["autonomous_star_tracker_reading"], dtype=float)
    assert np.all(np.isfinite(reading))
