"""Actuator, sensor, state and FDIR inputs get the same checks on every backend (issue #1055)."""

import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    Magnetorquer,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    Allocator,
    AttitudeController,
    HoganSchaubManagement,
    L2Allocator,
    LPAllocator,
    QPAllocator,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer

from .conftest import IDENTITY, ZERO

BACKENDS = ("Python", "C", "Rust")
ORIGIN = (0.0, 0.0, 0.0)
MAX_MOMENTUM = 0.05


def _run(
    backend: str,
    controller: AttitudeController | None,
    *,
    magnetometer: bool,
    magnetorquers: bool = True,
    momentum: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Any:
    sensors: list[Gyroscope | Magnetometer] = [
        Gyroscope(ZERO, IDENTITY, IDENTITY, 10.0, 1e-30 * np.eye(3), ZERO)
    ]
    if magnetometer:
        sensors.append(Magnetometer(ZERO, IDENTITY, IDENTITY, 1.0, 1e-30 * np.eye(3), ZERO))
    adcs = ADCSSubsystem(
        reaction_wheels=[
            ReactionWheel(ORIGIN, tuple(a), 1e-4, 1e-3, MAX_MOMENTUM) for a in np.eye(3)
        ],
        magnetorquers=[Magnetorquer(ORIGIN, tuple(a), 0.2) for a in np.eye(3)]
        if magnetorquers
        else [],
        sensors=sensors,
        N=1,
        controller=controller,
    )
    state = State(
        AttitudeState(IDENTITY, np.array([0.0, 0.001, 0.0])),
        OrbitalState.from_cartesian(
            (6_900_000.0, 0.0, 0.0), (0.0, 5100.0, 5600.0), julian_date=2_461_000.5
        ),
        WheelMomentumState(wheel_momentum=np.asarray(momentum, dtype=np.float64)),
    )
    return simulate(
        Satellite(SatelliteGeometry(4.0, np.diag([0.1, 0.09, 0.12])), adcs),
        Environment(magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(0.1), tf=0.1, progress=False),
        backend=backend,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )


def _controller(
    allocator: type[Allocator] = L2Allocator, mtq_gain: float = 0.0
) -> AttitudeController:
    return AttitudeController(
        feedback=QuaternionPD(kp=0.01, kd=0.05),
        allocator=allocator(),
        desaturation=HoganSchaubManagement(gain=1e-3, mtq_gain=mtq_gain),
    )


MTQ_USERS = {
    "lp": _controller(LPAllocator),
    "qp": _controller(QPAllocator),
    "dump": _controller(L2Allocator, mtq_gain=0.5),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", tuple(MTQ_USERS))
def test_magnetorquer_use_requires_a_magnetometer(backend: str, case: str) -> None:
    with pytest.raises(ValueError, match="requires a Magnetometer"):
        _run(backend, MTQ_USERS[case], magnetometer=False)
    _run(backend, MTQ_USERS[case], magnetometer=True)


@pytest.mark.parametrize("backend", BACKENDS)
def test_controllers_that_leave_the_magnetorquers_alone_need_no_magnetometer(backend: str) -> None:
    _run(backend, _controller(L2Allocator, mtq_gain=0.0), magnetometer=False)
    _run(backend, _controller(LPAllocator), magnetometer=False, magnetorquers=False)


@pytest.mark.parametrize("backend", BACKENDS)
def test_initial_wheel_momentum_above_its_limit_warns(backend: str) -> None:
    with pytest.warns(UserWarning, match=r"ReactionWheel\[1\] initial momentum .* max_momentum"):
        _run(backend, None, magnetometer=True, momentum=(0.0, -1.5 * MAX_MOMENTUM, 0.0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(backend, None, magnetometer=True, momentum=(MAX_MOMENTUM, 0.0, -MAX_MOMENTUM))
    assert not [w for w in caught if "max_momentum" in str(w.message)]


@pytest.mark.parametrize("bad", [np.zeros(4), np.array([np.nan, 0.0, 0.0, 1.0])])
def test_attitude_state_rejects_invalid_orientation(api: SimpleNamespace, bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="orientation"):
        api.state.AttitudeState(bad, ZERO)
    state = api.state.AttitudeState(IDENTITY, ZERO)
    with pytest.raises(ValueError, match="orientation"):
        state.orientation = bad
    np.testing.assert_array_equal(np.asarray(state.orientation), IDENTITY)


def test_attitude_state_rejects_invalid_rates_on_assignment(api: SimpleNamespace) -> None:
    state = api.state.AttitudeState(IDENTITY, ZERO)
    with pytest.raises(ValueError, match="rates"):
        state.rates = np.array([0.0, np.inf, 0.0])
    with pytest.raises(ValueError, match="rates"):
        state.rates = np.zeros(2)
    np.testing.assert_array_equal(np.asarray(state.rates), ZERO)


def _sensor(api: SimpleNamespace, kind: str, noise: np.ndarray) -> Any:
    s = api.sensors
    if kind == "GNSS":
        return s.GNSS(noise, np.zeros(6))
    if kind in ("FineSunSensor", "FineEarthSensor"):
        return getattr(s, kind)(ZERO, IDENTITY, IDENTITY, noise, np.zeros(2), np.full(2, 0.5))
    return getattr(s, kind)(ZERO, IDENTITY, IDENTITY, 1.0, noise, ZERO)


SIZES = {
    "Gyroscope": 3,
    "Magnetometer": 3,
    "Accelerometer": 3,
    "AutonomousStarTracker": 3,
    "FineSunSensor": 2,
    "FineEarthSensor": 2,
    "GNSS": 6,
}


@pytest.mark.parametrize("kind", tuple(SIZES))
def test_sensor_noise_must_be_a_symmetric_positive_definite_covariance(
    api: SimpleNamespace, kind: str
) -> None:
    n = SIZES[kind]
    good = 1e-8 * np.eye(n)
    _sensor(api, kind, good)
    # The lower triangle alone is a valid covariance, so a Cholesky factor would accept it.
    lopsided = good.copy()
    lopsided[0, 1] = 5e-9
    with pytest.raises(ValueError, match="noise covariance must be symmetric"):
        _sensor(api, kind, lopsided)
    indefinite = good.copy()
    indefinite[0, 0] = -1e-8
    with pytest.raises(ValueError, match="noise covariance must be positive definite"):
        _sensor(api, kind, indefinite)
    missing = good.copy()
    missing[1, 1] = np.nan
    with pytest.raises(ValueError, match="noise covariance"):
        _sensor(api, kind, missing)
    # A non-finite entry fails on the diagonal and in the upper triangle,
    # which the Cholesky factor does not read.
    for row, col, value in ((0, 0, np.inf), (0, n - 1, np.nan)):
        bad = np.eye(n)
        bad[row, col] = value
        with pytest.raises(ValueError, match="noise covariance must be finite"):
            _sensor(api, kind, bad)
    # An asymmetry within roundoff of the largest entry is accepted everywhere.
    scaled = np.eye(n)
    scaled[0, 0] = 1e6
    scaled[0, 1] = 1e-9
    _sensor(api, kind, scaled)


def test_fdir_rejects_monitors_that_are_not_built_in(api: SimpleNamespace) -> None:
    hw = api.hardware

    with pytest.raises(TypeError):

        class Custom(hw.FDIRMonitor):
            name = "custom"

        hw.FDIR([Custom()])
    with pytest.raises(TypeError):
        hw.FDIR([object()])
    fdir = hw.FDIR([hw.AngularRateMonitor(0.5), hw.CovarianceMonitor(1.0)])
    assert [type(m).__name__ for m in fdir.monitors] == ["AngularRateMonitor", "CovarianceMonitor"]
