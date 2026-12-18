"""Setup warning for constant-rate MEKFs whose updates can make rad-scale corrections.

The scenario is the wheel spin-up of the OBC rate-error test: a 0.1 kg m^2
sphere, one wheel limited to 0.02 N m and a gyro-only MEKF. The wheel can
accelerate the body by alpha = 0.02 / 0.1 = 0.2 rad/s^2, so one gyro update
after an estimator step h can move the attitude estimate by up to about
alpha h^2: 20 rad at h = 10 s, 5 rad at 5 s, 0.8 rad at 2 s and 0.05 rad at
0.5 s. The warning threshold is 1 rad.
"""

import math
import warnings
from collections.abc import Iterable
from dataclasses import replace
from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate_constellation,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import ReactionWheel
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
    AttitudeController,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeMEKF,
    AugmentedAttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Sensor,
)
from GenADCS.backends.shared.validation import warn_if_mekf_step_unreliable

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("Python", "C", "Rust")
RADIUS = 7_000_000.0
MU = float(Earth().gravitational_parameter)
ALPHA = 0.02 / 0.1  # wheel torque limit over the smallest principal inertia
MATCH = "first-order covariance reset"


def _satellite(estimator: AttitudeMEKF | AugmentedAttitudeMEKF, n: int = 1) -> Satellite:
    wheel = ReactionWheel(
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 1.0),
        rotational_inertia=1e-3,
        max_torque=2e-2,
        max_momentum=1.0,
    )
    adcs = ADCSSubsystem(
        state_machine=ADCSStateMachine(
            initial="spin_up",
            modes=[
                ADCSMode(
                    "spin_up",
                    goal=QuaternionGoal(IDENTITY, rate=(0.0, 0.0, 0.5)),
                    controller=AttitudeController(
                        feedback=QuaternionPD(kp=1e-3 * np.eye(3), kd=1e-2 * np.eye(3))
                    ),
                )
            ],
        ),
        sensors=[
            cast(
                Sensor,
                Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)),
            )
        ],
        estimator=estimator,
        reaction_wheels=[wheel],
        N=n,
    )
    return Satellite(
        geometry=SatelliteGeometry(mass=10.0, inertia=0.1 * np.eye(3), panels=[]),
        adcs=adcs,
    )


def _mekf(**kwargs: Any) -> AttitudeMEKF:
    return AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-6, 1e-12, **kwargs)


def _state() -> State:
    speed = math.sqrt(MU / RADIUS)
    return State(
        attitude=AttitudeState(orientation=IDENTITY, rates=np.zeros(3)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, speed, 0.0),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=[0.0]),
    )


def _run(
    estimator: AttitudeMEKF | AugmentedAttitudeMEKF,
    dt: float,
    backend: str,
    duration: float = 240.0,
) -> None:
    import_module("GenADCS").simulate(
        _satellite(estimator),
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        _state(),
        CoupledSolver(CoupledRK4Propagator(dt=dt), tf=duration, progress=False),
        backend=backend,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
        resultsformat=ResultsFormat(N=1),
    )


def _step_warnings(record: Iterable[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in record if MATCH in str(w.message)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_constant_rate_mekf_warns_at_10_s_spin_up(backend: str) -> None:
    with pytest.warns(UserWarning, match=MATCH) as record:
        _run(_mekf(propagation="constant_rate"), 10.0, backend)
    messages = _step_warnings(record)
    assert len(messages) == 1, "the check runs once, at setup"
    bound = ALPHA * 10.0**2
    assert f"about {bound:.3g} rad" in messages[0]
    assert messages[0].startswith("AttitudeMEKF predicts the body rate as constant")


@pytest.mark.parametrize("backend", BACKENDS)
def test_constant_rate_mekf_is_quiet_at_half_second(backend: str) -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _run(_mekf(propagation="constant_rate"), 0.5, backend, duration=10.0)
    assert not _step_warnings(record)


@pytest.mark.parametrize("backend", BACKENDS)
def test_dynamics_mekf_is_quiet_at_10_s(backend: str) -> None:
    # The default propagation predicts the commanded wheel torque.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _run(_mekf(), 10.0, backend)
    assert not _step_warnings(record)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("propagation", [None, "dynamics", "constant_rate"])
def test_augmented_mekf_warning_follows_prediction(backend: str, propagation: str | None) -> None:
    # Same six states, sensor and actuator authority in all three cases.
    params = (IDENTITY, np.zeros(3), np.eye(6) * 1e-6, 1e-12)
    estimator = (
        AugmentedAttitudeMEKF(*params)
        if propagation is None
        else AugmentedAttitudeMEKF(*params, propagation=propagation)
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _run(estimator, 10.0, backend, duration=20.0)
    messages = _step_warnings(record)
    if propagation == "constant_rate":
        assert len(messages) == 1
        assert messages[0].startswith("AugmentedAttitudeMEKF predicts")
    else:
        assert not messages


@pytest.mark.parametrize(
    ("dt", "n", "warns"),
    [
        (10.0, 1, True),  # alpha h^2 = 20 rad
        (5.0, 1, True),  # 5 rad
        (2.0, 1, False),  # 0.8 rad
        (0.5, 1, False),  # 0.05 rad
        (1.0, 3, True),  # estimator every 3 steps: h = 3 s, 1.8 rad
    ],
)
def test_criterion_is_alpha_h_squared_above_one_radian(dt: float, n: int, warns: bool) -> None:
    satellite = _satellite(_mekf(propagation="constant_rate"), n=n)
    solver = CoupledSolver(CoupledRK4Propagator(dt=dt), tf=dt, progress=False)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        warn_if_mekf_step_unreliable(satellite, solver)
    messages = _step_warnings(record)
    assert bool(messages) is warns
    if warns:
        assert f"about {ALPHA * (n * dt) ** 2:.3g} rad" in messages[0]


def test_satellite_with_star_tracker_is_quiet() -> None:
    # Each reading measures all three attitude axes, so the growth does not accumulate.
    satellite = _satellite(_mekf(propagation="constant_rate"))
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3)
    )
    satellite.adcs = replace(satellite.adcs, sensors=[*satellite.adcs.sensors, tracker])
    solver = CoupledSolver(CoupledRK4Propagator(dt=10.0), tf=10.0, progress=False)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        warn_if_mekf_step_unreliable(satellite, solver)
    assert not _step_warnings(record)


def test_estimator_with_dynamics_block_is_quiet() -> None:
    estimator = AugmentedAttitudeMEKF(
        IDENTITY,
        np.zeros(3),
        np.eye(9) * 1e-6,
        1e-12,
        estimate_external_torque=True,
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=10.0), tf=10.0, progress=False)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        warn_if_mekf_step_unreliable(_satellite(estimator), solver)
    assert not _step_warnings(record)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("adaptive", [False, True])
def test_constellation_warns_once_for_the_affected_satellite(backend: str, adaptive: bool) -> None:
    # Python delegates DOP853 to simulate(), while RK4 shares one fleet loop.
    propagator = CoupledDOP853Propagator(10.0) if adaptive else CoupledRK4Propagator(10.0)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        simulate_constellation(
            [_satellite(_mekf(propagation="constant_rate")), _satellite(_mekf())],
            Environment(planetary_body=Earth()),
            DynamicsConfig(forces=[], torques=[]),
            [_state(), _state()],
            CoupledSolver(propagator, tf=10.0, progress=False),
            backend=backend,
            onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
            resultsformat=ResultsFormat(N=1),
        )
    assert len(_step_warnings(record)) == 1
