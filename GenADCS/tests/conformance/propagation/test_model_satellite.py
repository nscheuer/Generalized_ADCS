"""The controller and estimator use the model satellite; the plant uses the truth.

``simulate(..., model_satellite=...)`` gives the flight software its own view
of the hardware (0.2.2's estimated satellite). Expected values are hand
formulas, never another backend's output:

* no model, and a model equal to the truth, give bit-identical runs;
* the feedback-linearised reference torque at the first control tick is
  ``tau = w x (J_m w + A h) + J_bus,m nu``, with ``J_m`` the model inertia
  and ``nu`` the MRP law of Schaub and Junkins (coded below in numpy);
* an attitude estimator that believes a star tracker is misaligned by ``M``
  reports ``C(q_est) = C(M)^T C(q_true)`` after one confident update.

Conventions: scalar-first body-from-inertial quaternions; ``C(q)`` is the
inertial-to-body DCM, ``C(q) = (w^2 - v.v) I + 2 v v^T + 2 w [v x]``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    DE421,
    IGRF14,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    AttitudeSolver,
    State,
    WheelMomentumState,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.hardware import BDot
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
    AugmentedAttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    FineEarthSensor,
    Gyroscope,
    Magnetometer,
)

BACKENDS = ("Python", "C", "Rust")
EPOCH_JD = 2461000.5
INERTIA = np.array([[0.030, 0.001, -0.002], [0.001, 0.040, 0.0015], [-0.002, 0.0015, 0.050]])
ROTOR = 1e-5
KP, KD = 0.01, 0.14
AXIS = np.array([1.0, 2.0, 2.0]) / 3.0


def _dcm(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float) / np.linalg.norm(q)
    w, v = q[0], q[1:]
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (w * w - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * w * skew


def _rotation_angle(c: np.ndarray) -> float:
    return float(np.arccos(np.clip(0.5 * (np.trace(c) - 1.0), -1.0, 1.0)))


def _wheel_axes(tilt_deg: float = 0.0) -> np.ndarray:
    """Three wheels on the body axes; the x wheel tilted towards y by ``tilt_deg``."""
    axes = np.eye(3)
    tilt = np.radians(tilt_deg)
    axes[0] = (np.cos(tilt), np.sin(tilt), 0.0)
    return axes


def _sensors(
    misalignment: np.ndarray | None = None, magnetometer: bool = True
) -> list[object]:
    zero, unit = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
    tracker_mis = unit if misalignment is None else misalignment
    sensors = [
        Gyroscope(zero, unit, unit, 10.0, np.eye(3) * 1e-14, zero),
        Magnetometer(zero, unit, unit, 1e-3, np.eye(3) * 1e-16, zero),
        # A narrow Sun exclusion keeps the tracker available for this update.
        AutonomousStarTracker(
            zero, unit, tracker_mis, 10.0, np.eye(3) * 1e-14, zero, fov_half_angle=0.1
        ),
    ]
    return sensors if magnetometer else [sensors[0], sensors[2]]


def _satellite(
    inertia: np.ndarray = INERTIA,
    *,
    tilt_deg: float = 0.0,
    estimator: object | None = None,
    sensors: list[object] | None = None,
    wheel_names: tuple[str | None, ...] = (None, None, None),
    control: bool = True,
) -> Satellite:
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), tuple(axis), ROTOR, 5e-3, 5e-2, name=name)
        for axis, name in zip(_wheel_axes(tilt_deg), wheel_names)
    ]
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=KP, kd=KD),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        sensors=_sensors() if sensors is None else sensors,
        estimator=estimator,
        N=1,
        state_machine=ADCSStateMachine(
            initial="point",
            modes=[
                ADCSMode(
                    "point",
                    goal=QuaternionGoal((1.0, 0.0, 0.0, 0.0)),
                    controller=controller,
                )
            ],
        )
        if control
        else None,
    )
    return Satellite(SatelliteGeometry(4.0, np.asarray(inertia, dtype=float)), adcs=adcs)


def _state(angle: float = 0.2, rate: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> State:
    q0 = np.concatenate(([np.cos(angle / 2.0)], np.sin(angle / 2.0) * AXIS))
    return State(
        AttitudeState(list(q0), list(rate)),
        OrbitalState.from_cartesian(
            [7_000_000.0, 0.0, 0.0], [0.0, 6_800.0, 3_100.0], EPOCH_JD
        ),
        WheelMomentumState(wheel_momentum=[0.0, 0.0, 0.0]),
    )


def _environment() -> Environment:
    return Environment(ephemeris=DE421(), magnetic_field=IGRF14())


def _solver(kind: str, tf: float, dt: float = 0.1) -> CoupledSolver | Solver:
    if kind == "coupled_rk4":
        return CoupledSolver(CoupledRK4Propagator(dt), tf=tf, progress=False)
    if kind == "coupled_dop853":
        return CoupledSolver(CoupledDOP853Propagator(dt), tf=tf, progress=False)
    return Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
        tf=tf,
        progress=False,
    )


LOGS = ResultsFormat(
    reference_torque=True,
    commanded_wheel_torque=True,
    estimated_attitude=True,
    estimated_rate=True,
    estimated_covariance=True,
)
LOGGED = (
    "satellite_attitude",
    "satellite_rate",
    "satellite_wheel_momenta",
    "reference_torque",
    "commanded_wheel_torque",
    "estimated_attitude",
    "estimated_rate",
    "estimated_covariance",
)


def _mekf(q0: np.ndarray | None = None) -> AttitudeMEKF:
    q = _state().attitude.quaternion_array if q0 is None else q0
    return AttitudeMEKF(
        quaternion=np.asarray(q, dtype=float),
        rate=np.zeros(3),
        covariance=np.diag([1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4]),
        acceleration_psd=1e-8,
    )


def _run(
    satellite: Satellite,
    model: Satellite | None = None,
    backend: str = "Python",
    solver: str = "coupled_rk4",
    tf: float = 2.0,
    state: State | None = None,
    fmt: ResultsFormat = LOGS,
):
    result = simulate(
        satellite,
        _environment(),
        DynamicsConfig(forces=[], torques=[]),
        _state() if state is None else state,
        _solver(solver, tf),
        backend=backend,
        resultsformat=fmt,
        seed=7,
        model_satellite=model,
        onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")
        if satellite.adcs.estimator is None
        else OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
    )
    return result.satellites["sat_000"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", ["coupled_rk4", "coupled_dop853", "split_rk4"])
def test_no_model_and_equal_model_are_bit_identical(backend: str, solver: str) -> None:
    satellite = _satellite(estimator=_mekf())
    without = _run(satellite, None, backend, solver)
    for model in (satellite, copy.deepcopy(satellite)):
        with_model = _run(satellite, model, backend, solver)
        for name in LOGGED:
            assert np.array_equal(
                np.asarray(getattr(with_model, name)),
                np.asarray(getattr(without, name)),
                equal_nan=True,
            ), name


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "source", ["plant", "controller", "estimator", "constellation", "broadcast"]
)
def test_saved_run_never_silently_substitutes_plant_for_model(
    backend: str, source: str, tmp_path: Path
) -> None:
    from GenADCS.backends.shared.simulationresult import SimulationResult
    from GenADCS.backends.shared.simulationresult.configuration import NotStoredError

    estimator = _mekf()
    truth = _satellite(estimator=estimator)
    model = _satellite(1.1 * INERTIA)
    common: dict[str, Any] = {
        "onboard_inputs": OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
        "environment": _environment(),
        "dynamics": DynamicsConfig(forces=[], torques=[]),
        "solver": _solver("coupled_rk4", 0.2),
        "backend": backend,
        "resultsformat": LOGS,
        "seed": 7,
    }
    if source in ("constellation", "broadcast"):
        result = simulate_constellation(
            truth,
            states=[_state(), _state(0.3)],
            model_satellites=[None, model] if source == "constellation" else model,
            **common,
        )
    elif source == "estimator":
        pairs = iter([(estimator, model)])
        result = simulate(
            truth,
            state=_state(),
            estimator_models=pairs,
            **common,
        )
    else:
        assumed = truth if source == "plant" else model
        result = simulate(
            truth,
            state=_state(),
            model_satellite=assumed,
            **common,
        )

    loaded = SimulationResult.load(result.save(tmp_path / "model.h5"))
    if source != "estimator":
        for recorded in (result, loaded):
            assert recorded.rerunnable
            repeated = recorded.rerun()
            for key, original in result.satellites.items():
                for name in ("estimated_rate", "commanded_wheel_torque", "satellite_rate"):
                    np.testing.assert_array_equal(
                        repeated.satellites[key].fields[name], original.fields[name]
                    )
        return
    for recorded in (result, loaded):
        assert recorded.configuration["rerunnable"] is False
        with pytest.raises(NotStoredError, match="model satellite"):
            recorded.rerun()
        with pytest.raises(NotStoredError, match="model satellite"):
            recorded.to_inputs()


@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_model_applies_per_satellite(backend: str) -> None:
    truth = _satellite()
    states = [_state(0.2), _state(0.3)]
    kwargs: dict[str, Any] = {
        "onboard_inputs": OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
        "environment": _environment(),
        "dynamics": DynamicsConfig(forces=[], torques=[]),
        "states": states,
        "solver": _solver("coupled_rk4", 1.0),
        "backend": backend,
        "resultsformat": ResultsFormat(),
        "seed": 3,
    }
    plain = simulate_constellation(truth, **kwargs)
    equal = simulate_constellation(truth, model_satellites=copy.deepcopy(truth), **kwargs)
    mixed = simulate_constellation(
        truth, model_satellites=[None, _satellite(1.1 * INERTIA)], **kwargs
    )
    for key in ("sat_000", "sat_001"):
        assert np.array_equal(
            equal.satellites[key].satellite_rate, plain.satellites[key].satellite_rate
        )
    assert np.array_equal(
        mixed.satellites["sat_000"].satellite_rate,
        plain.satellites["sat_000"].satellite_rate,
    )
    assert not np.allclose(
        mixed.satellites["sat_001"].satellite_rate[-1],
        plain.satellites["sat_001"].satellite_rate[-1],
        rtol=1e-6,
        atol=0.0,
    )


def _mrp_b(sigma: np.ndarray) -> np.ndarray:
    """B(sigma) = (1 - s.s) I + 2 [s x] + 2 s s^T (Schaub and Junkins)."""
    skew = np.array(
        [[0.0, -sigma[2], sigma[1]], [sigma[2], 0.0, -sigma[0]], [-sigma[1], sigma[0], 0.0]]
    )
    return (1.0 - sigma @ sigma) * np.eye(3) + 2.0 * skew + 2.0 * np.outer(sigma, sigma)


def _expected_torque(model_inertia: np.ndarray, angle: float, rate: np.ndarray) -> np.ndarray:
    """First-tick feedback-linearised torque for a rest-to-identity slew.

    The body-from-inertial attitude is a rotation ``angle`` about ``AXIS``, so
    its MRP is ``sigma = -tan(angle / 4) AXIS``; the goal is ``sigma_d = 0``,
    wheels are at rest, ``nu = 4 B^-1 (-B_dot w / 4 - K_D sigma_dot - K_P sigma)``.
    """
    sigma = -np.tan(angle / 4.0) * AXIS
    b = _mrp_b(sigma)
    sigma_dot = 0.25 * b @ rate
    skew_dot = np.array(
        [
            [0.0, -sigma_dot[2], sigma_dot[1]],
            [sigma_dot[2], 0.0, -sigma_dot[0]],
            [-sigma_dot[1], sigma_dot[0], 0.0],
        ]
    )
    b_dot = (
        -2.0 * (sigma @ sigma_dot) * np.eye(3)
        + 2.0 * skew_dot
        + 2.0 * (np.outer(sigma_dot, sigma) + np.outer(sigma, sigma_dot))
    )
    nu = 4.0 * np.linalg.solve(b, -0.25 * b_dot @ rate - KD * sigma_dot - KP * sigma)
    bus = model_inertia - ROTOR * np.eye(3)
    return np.cross(rate, model_inertia @ rate) + bus @ nu


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "angle, rate",
    [(0.2, (0.0, 0.0, 0.0)), (0.0, (0.02, -0.03, 0.01))],
    ids=["offset", "spin"],
)
def test_inertia_mismatch_changes_first_torque_by_hand_formula(
    backend: str, angle: float, rate: tuple[float, float, float]
) -> None:
    state = _state(angle, rate)
    fmt = ResultsFormat(reference_torque=True, commanded_wheel_torque=True)
    truth = _satellite()
    model = _satellite(1.1 * INERTIA)
    own = _run(truth, None, backend, state=state, fmt=fmt)
    mismatched = _run(truth, model, backend, state=state, fmt=fmt)
    w = np.asarray(rate)
    expected_truth = _expected_torque(INERTIA, angle, w)
    expected_model = _expected_torque(1.1 * INERTIA, angle, w)
    np.testing.assert_allclose(own.reference_torque[0], expected_truth, rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(
        mismatched.reference_torque[0], expected_model, rtol=1e-10, atol=1e-16
    )
    # The mismatch scales every inertia term by 1.1: the difference is
    # 0.1 (w x J w + J nu).
    np.testing.assert_allclose(
        mismatched.reference_torque[0] - own.reference_torque[0],
        expected_model - expected_truth,
        rtol=1e-9,
        atol=1e-18,
    )
    # A wheel command u is the body torque along its axis (the plant applies
    # A u, h_dot = -u); with orthonormal axes u is tau itself.
    np.testing.assert_allclose(
        mismatched.commanded_wheel_torque[0], expected_model, rtol=1e-10, atol=1e-16
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", ["coupled_rk4", "coupled_dop853", "split_rk4"])
@pytest.mark.parametrize(
    "plant_tighter, disable_y",
    [(True, False), (False, False), (True, True)],
    ids=["plant_limit", "model_limit", "disabled_y"],
)
def test_wheel_plant_limits_after_model_allocation(
    backend: str, solver: str, plant_tighter: bool, disable_y: bool
) -> None:
    """The controller logs its request. The wheel and bus see the real motor limits."""
    angle = -0.2 if disable_y else 0.2
    state = _state(angle)
    truth = _satellite(sensors=[], estimator=_mekf(state.attitude.quaternion_array))
    model = _satellite(sensors=[])
    # Only x and y would saturate. Leave z free to catch whole-vector scaling.
    lower = np.array([10e-6, 12e-6, 80e-6])
    upper = np.full(3, 5e-3)
    actual, assumed = (lower, upper) if plant_tighter else (upper, lower)
    for i in range(3):
        truth.adcs.reaction_wheels[i].max_torque = float(actual[i])
        model.adcs.reaction_wheels[i].max_torque = float(assumed[i])
    truth.adcs.reaction_wheels[1].enabled = not disable_y

    fmt = ResultsFormat(
        commanded_wheel_torque=True,
        satellite_wheel_momenta=True,
        estimated_rate=True,
        reaction_wheel_torque=True,
        AOCS_torque=True,
        total_torque=True,
    )
    run = _run(truth, model, backend, solver, tf=0.2, state=state, fmt=fmt)
    torque = _expected_torque(INERTIA, angle, np.zeros(3))
    assert np.all(np.abs(torque[:2]) > lower[:2]) and abs(torque[2]) < lower[2]
    request = np.clip(torque, -assumed, assumed)
    if disable_y:
        request[1] = 0.0
    np.testing.assert_allclose(run.commanded_wheel_torque[0], request, rtol=1e-10, atol=1e-16)

    # With no external torque and zero initial angular momentum, J w + h = 0
    # throughout. Each wheel satisfies h_dot + I_rotor w_dot = -u_applied.
    applied = np.clip(request, -actual, actual)
    dt = run.times_s[1] - run.times_s[0]
    dh = run.satellite_wheel_momenta[1] - run.satellite_wheel_momenta[0]
    dw = run.satellite_rate[1] - run.satellite_rate[0]
    np.testing.assert_allclose(-(dh + ROTOR * dw) / dt, applied, rtol=1e-10, atol=1e-15)
    bus = INERTIA - ROTOR * np.eye(3)
    np.testing.assert_allclose(bus @ dw / dt, applied, rtol=1e-10, atol=1e-15)
    for field in ("reaction_wheel_torque", "AOCS_torque", "total_torque"):
        np.testing.assert_allclose(run.fields[field][0], applied, rtol=1e-10, atol=1e-15)
    # The sensorless MEKF predicts with the controller's request from the same rest state.
    np.testing.assert_allclose(bus @ run.estimated_rate[1] / dt, request, rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_records_delivered_torque_without_exposing_requests(backend: str) -> None:
    """An identical flight model drives two sets of wheels with different limits."""
    truth = [_satellite(sensors=[]), _satellite(sensors=[])]
    for wheel in truth[1].adcs.reaction_wheels:
        wheel.max_torque = 1e-5
    run = simulate_constellation(
        truth,
        _environment(),
        DynamicsConfig(forces=[], torques=[]),
        [_state(), _state()],
        _solver("coupled_rk4", tf=0.1),
        backend=backend,
        resultsformat=ResultsFormat(total_torque=True),
        model_satellites=_satellite(sensors=[]),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )
    request = _expected_torque(INERTIA, 0.2, np.zeros(3))
    assert np.min(np.abs(request)) > 1e-5
    bus = INERTIA - ROTOR * np.eye(3)
    for name, limit in (("sat_000", 5e-3), ("sat_001", 1e-5)):
        member = run.satellites[name]
        assert "commanded_wheel_torque" not in member.fields
        expected = np.clip(request, -limit, limit)
        np.testing.assert_allclose(member.total_torque[0], expected, rtol=1e-10, atol=1e-15)
        np.testing.assert_allclose(bus @ member.satellite_rate[1] / 0.1, expected, rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize("backend", BACKENDS)
def test_wheel_axis_mismatch_allocates_through_model_axes(backend: str) -> None:
    """With model axes A_m the command is u = pinv(A_m) tau (L2 allocation)."""
    truth = _satellite()
    model = _satellite(tilt_deg=2.0)
    fmt = ResultsFormat(reference_torque=True, commanded_wheel_torque=True)
    run = _run(truth, model, backend, fmt=fmt)
    tau = np.asarray(run.reference_torque[0])
    np.testing.assert_allclose(
        run.commanded_wheel_torque[0],
        np.linalg.pinv(_wheel_axes(2.0).T) @ tau,
        rtol=1e-10,
        atol=1e-16,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_estimator_measures_through_model_sensors(backend: str) -> None:
    """A filter that believes the star tracker is misaligned by M reports C(M)^T C(q).

    Only a gyroscope and the star tracker are fitted, so no other attitude
    sensor pulls the estimate back towards the truth.
    """
    tilt = 1e-3
    misalignment = np.array([np.cos(tilt / 2.0), 0.0, 0.0, np.sin(tilt / 2.0)])
    state = _state()
    truth = _satellite(
        estimator=_mekf(state.attitude.quaternion_array), sensors=_sensors(magnetometer=False)
    )
    model = _satellite(sensors=_sensors(misalignment, magnetometer=False))
    fmt = ResultsFormat(estimated_attitude=True)
    own = _run(truth, None, backend, state=state, fmt=fmt, tf=0.1)
    believed = _run(truth, model, backend, state=state, fmt=fmt, tf=0.1)
    q_true = np.asarray(own.satellite_attitude[0])
    # Without a model the estimate stays on the truth.
    assert _rotation_angle(_dcm(own.estimated_attitude[0]).T @ _dcm(q_true)) < 1e-6
    expected = _dcm(misalignment).T @ _dcm(q_true)
    error = _dcm(believed.estimated_attitude[0]) @ expected.T
    assert _rotation_angle(error) < 1e-6
    assert abs(_rotation_angle(_dcm(believed.estimated_attitude[0]) @ _dcm(q_true).T) - tilt) < 1e-6


@pytest.mark.parametrize("backend", BACKENDS)
def test_augmented_filter_takes_model_inertia_unless_given(backend: str) -> None:
    """The augmented MEKF's nominal inertia is the model's, and ``inertia=`` still wins.

    No controller runs, so the model changes only the filter. Estimating an
    external torque switches the filter to its dynamic process model; the body
    spins, so the gyroscopic prediction depends on the nominal inertia.
    """

    def augmented(inertia: np.ndarray | None) -> AugmentedAttitudeMEKF:
        return AugmentedAttitudeMEKF(
            quaternion=np.asarray(_state().attitude.quaternion_array, dtype=float),
            rate=np.zeros(3),
            covariance=np.diag([1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4, 1e-10, 1e-10, 1e-10]),
            acceleration_psd=1e-8,
            estimate_external_torque=True,
            external_torque_psd=1e-12,
            inertia=inertia,
        )

    fmt = ResultsFormat(estimated_rate=True)
    state = _state(0.2, (0.02, -0.03, 0.01))
    # Only the star tracker: a precise gyroscope would pin the rate estimate.
    sensors = _sensors(magnetometer=False)[1:]

    def run(inertia: np.ndarray | None, model: Satellite | None):
        truth = _satellite(estimator=augmented(inertia), sensors=sensors, control=False)
        return _run(truth, model, backend, state=state, fmt=fmt, tf=1.0).estimated_rate

    # Not a uniform scale: a scaled inertia leaves the torque-free rate law unchanged.
    model_inertia = INERTIA + np.diag([0.01, 0.0, -0.01])
    model = _satellite(model_inertia, sensors=sensors, control=False)
    own = run(None, None)
    # Nominal inertia from the model equals an explicit inertia of the same value.
    from_model = run(None, model)
    np.testing.assert_array_equal(from_model, run(model_inertia, None))
    assert not np.array_equal(from_model, own)
    # Average each mirrored pair within the model, independently of truth.
    rounded = model_inertia.copy()
    rounded[0, 1] += 1e-8
    assumed = _satellite(rounded, sensors=sensors, control=False)
    np.testing.assert_array_equal(run(None, assumed), run((rounded + rounded.T) / 2, None))
    # An explicit inertia is kept even when a model is given.
    np.testing.assert_array_equal(run(INERTIA.copy(), model), run(INERTIA.copy(), None))


def _rate_after_one_tick(
    inertia: np.ndarray, torque: np.ndarray, wheel_momentum: np.ndarray, dt: float
) -> np.ndarray:
    """An internal wheel torque transfers equal and opposite angular impulse."""
    np.testing.assert_allclose(wheel_momentum, -dt * torque, atol=1e-15, rtol=0)
    return np.linalg.solve(inertia, -wheel_momentum)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", ["coupled_rk4", "coupled_dop853", "split_rk4"])
@pytest.mark.parametrize("limited", [False, True], ids=["free", "clipped"])
def test_augmented_filter_maps_wheel_impulse_through_model_axes(
    backend: str, solver: str, limited: bool
) -> None:
    """The augmented MEKF uses the wheel impulse and its assumed axes.

    The plant starts at rest with three aligned wheels. Its motor torques
    determine the relative momentum changes over the first interval. The
    filter projects these through an axis set tilted by two degrees and
    predicts with the full inertia. Large assumed tracker noise keeps the
    first rate update negligible.
    """
    state = _state(0.2)
    q0 = np.asarray(state.attitude.quaternion_array, dtype=float)
    estimator = AugmentedAttitudeMEKF(
        quaternion=q0,
        rate=np.zeros(3),
        covariance=np.diag([1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4, 1e-10, 1e-10, 1e-10]),
        acceleration_psd=1e-8,
        estimate_external_torque=True,
        external_torque_psd=1e-12,
    )
    zero, unit = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])

    def tracker(noise: float) -> AutonomousStarTracker:
        return AutonomousStarTracker(
            zero, unit, unit, 10.0, np.eye(3) * noise, zero, fov_half_angle=0.1
        )

    truth = _satellite(estimator=estimator, sensors=[tracker(1e-14)])
    model = _satellite(tilt_deg=2.0, sensors=[tracker(1e2)])
    limits = np.array([10e-6, 12e-6, 80e-6]) if limited else np.full(3, 5e-3)
    for wheel, limit in zip(truth.adcs.reaction_wheels, limits):
        wheel.max_torque = float(limit)
    fmt = ResultsFormat(
        commanded_wheel_torque=True, estimated_rate=True, satellite_wheel_momenta=True
    )
    run = _run(truth, model, backend, solver, state=state, fmt=fmt, tf=0.2)
    dt = 0.1
    # The feedback law starts at rest. Solve the tilted three-wheel allocation.
    a_model = _wheel_axes(2.0).T
    sigma = -np.tan(0.2 / 4.0) * AXIS
    nu = np.linalg.solve(_mrp_b(sigma), -4.0 * KP * sigma)
    model_bus = INERTIA - ROTOR * (a_model @ a_model.T)
    request = np.linalg.solve(a_model, model_bus @ nu)
    assert np.count_nonzero(np.abs(request) > limits) == (2 if limited else 0)
    np.testing.assert_allclose(run.commanded_wheel_torque[0], request, rtol=1e-8, atol=1e-15)

    # The aligned plant conserves J w + h = 0. The motor torque u gives
    # J_bus dw/dt = u, so the relative wheel impulse is -J dw.
    delivered = np.clip(request, -limits, limits)
    bus = INERTIA - ROTOR * np.eye(3)
    loss_rate = INERTIA @ np.linalg.solve(bus, delivered)
    h1 = -dt * loss_rate
    np.testing.assert_allclose(run.satellite_wheel_momenta[1], h1, rtol=1e-8, atol=1e-15)

    # The predicted total momentum also starts at zero. With only internal
    # torque, J w(t) + A_model h(t) stays zero throughout the wheel ramp.
    expected = _rate_after_one_tick(INERTIA, a_model @ loss_rate, a_model @ h1, dt)
    wrong = _rate_after_one_tick(INERTIA, loss_rate, h1, dt)
    w1 = np.asarray(run.estimated_rate[1])
    scale = np.linalg.norm(expected)
    assert scale > 1e-5
    # The physical axes must give a clearly distinguishable prediction.
    assert np.linalg.norm(wrong - expected) > 5e-3 * scale
    np.testing.assert_allclose(w1, expected, rtol=0.0, atol=1e-8 * scale)


BDOT_GAIN = 3.0e4


def _magnetorquer_satellite(
    axes: np.ndarray, max_dipole: float, mounting: np.ndarray | None = None
) -> Satellite:
    magnetometer = Magnetometer(
        np.zeros(3),
        np.array([1.0, 0.0, 0.0, 0.0]) if mounting is None else mounting,
        np.array([1.0, 0.0, 0.0, 0.0]),
        1.0,
        1e-18 * np.eye(3),
        np.zeros(3),
    )
    # Hardware masks use plant indices. Skipping a sensor in the controller's
    # view must not give the magnetometer its disabled neighbour's mask.
    unit = np.array([1.0, 0.0, 0.0, 0.0])
    earth = FineEarthSensor(np.zeros(3), unit, unit, np.eye(2), np.zeros(2), np.ones(2))
    earth.enabled = False
    adcs = ADCSSubsystem(
        magnetorquers=[Magnetorquer((0.0, 0.0, 0.0), tuple(a), max_dipole) for a in axes],
        sensors=[earth, magnetometer],
        controller=BDot(gain=BDOT_GAIN),
        N=1,
    )
    return Satellite(SatelliteGeometry(6.0, np.diag((0.08, 0.06, 0.03))), adcs=adcs)


def _mtq_axes(tilt_deg: float = 0.0) -> np.ndarray:
    """Three magnetorquers on the body axes; the x one tilted towards z by ``tilt_deg``."""
    axes = np.eye(3)
    tilt = np.radians(tilt_deg)
    axes[0] = (np.cos(tilt), 0.0, np.sin(tilt))
    return axes


def _run_bdot(
    truth: Satellite,
    model: Satellite,
    backend: str,
    solver: str,
    tf: float,
    dt: float,
    *,
    record_torques: bool = False,
):
    state = State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.06, -0.05, 0.04]),
        OrbitalState.from_cartesian(
            [6_900_000.0, 0.0, 0.0], [0.0, 7_600.0 * np.cos(1.0), 7_600.0 * np.sin(1.0)], EPOCH_JD
        ),
    )
    return simulate(
        truth,
        Environment(magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver, tf=tf, dt=dt),
        backend=backend,
        resultsformat=ResultsFormat(
            commanded_magnetic_dipole=True,
            magnetometer_reading=True,
            magnetometer_clean=True,
            magnetorquer_torque=record_torques,
            AOCS_torque=record_torques,
            total_torque=record_torques,
        ),
        seed=7,
        model_satellite=model,
    ).satellites["sat_000"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("model_max_dipole", [0.3, 0.005], ids=["unsaturated", "saturated"])
@pytest.mark.parametrize("solver", ["coupled_rk4", "split_rk4"])
def test_magnetorquer_commands_use_model_axes_and_limits(
    backend: str, model_max_dipole: float, solver: str
) -> None:
    """B-dot asks for ``m_k = -k (B_k - B_(k-1)) / dt`` in the body frame.

    The controller maps it to commands ``clip(pinv(M_model) m_k, +-max_model)``
    with the model's magnetorquer axes ``M_model`` (x tilted by 2 degrees)
    and the model's dipole limit. The model's magnetometer mounting takes
    the plant readings to body coordinates. The truth limit is 0.3 A m^2.
    The 0.005 A m^2 model limit clips the commands.
    """
    truth = _magnetorquer_satellite(_mtq_axes(0.0), 0.3)
    mounting = np.array([np.cos(0.1), 0.0, 0.0, np.sin(0.1)])
    model = _magnetorquer_satellite(_mtq_axes(2.0), model_max_dipole, mounting)
    dt = 0.5
    run = _run_bdot(truth, model, backend, solver, tf=10.0, dt=dt)
    dipole = np.asarray(run.commanded_magnetic_dipole)
    field = np.asarray(run.magnetometer_reading).reshape(len(dipole), -1)[:, :3]
    wanted = -BDOT_GAIN * np.diff(field @ _dcm(mounting), axis=0) / dt
    pinv_model = np.linalg.pinv(_mtq_axes(2.0).T)
    expected = np.clip(wanted @ pinv_model.T, -model_max_dipole, model_max_dipole)
    np.testing.assert_allclose(dipole[1:], expected, rtol=1e-9, atol=1e-12)
    # The truth axes give commands that differ by far more than the tolerance.
    truth_axes = np.clip(wanted @ np.linalg.pinv(_mtq_axes(0.0).T).T, -0.3, 0.3)
    assert np.max(np.abs(truth_axes - expected)) > 1e-4
    if model_max_dipole < 0.3:
        assert np.max(np.abs(wanted @ pinv_model.T)) > 2.0 * model_max_dipole


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", ["coupled_rk4", "coupled_dop853", "split_rk4"])
@pytest.mark.parametrize(
    "plant_tighter, disable_y",
    [(True, False), (False, False), (True, True)],
    ids=["plant_limit", "model_limit", "disabled_y"],
)
def test_magnetorquer_plant_limits_after_model_allocation(
    backend: str, solver: str, plant_tighter: bool, disable_y: bool
) -> None:
    """Check both the requested dipole and the torque inferred from a spherical bus."""
    lower = np.array([0.005, 0.007, 0.1])
    upper = np.full(3, 0.3)
    actual, assumed = (lower, upper) if plant_tighter else (upper, lower)
    inertia = 0.08
    truth = _magnetorquer_satellite(_mtq_axes(), 0.3)
    model = _magnetorquer_satellite(_mtq_axes(), 0.3)
    for satellite, limits in ((truth, actual), (model, assumed)):
        satellite.geometry.inertia = inertia * np.eye(3)
        for device, limit in zip(satellite.adcs.magnetorquers, limits):
            device.max_dipole = float(limit)
    truth.adcs.magnetorquers[1].enabled = not disable_y

    dt = 0.05
    run = _run_bdot(truth, model, backend, solver, tf=2 * dt, dt=dt, record_torques=True)

    # B-dot starts at zero and uses the first two noisy readings for the next interval.
    target = -BDOT_GAIN * (run.magnetometer_reading[1] - run.magnetometer_reading[0]) / dt
    assert np.all(np.abs(target[:2]) > lower[:2]) and abs(target[2]) < lower[2]
    request = np.clip(target, -assumed, assumed)
    if disable_y:
        request[1] = 0.0
    np.testing.assert_allclose(run.commanded_magnetic_dipole[1], request, rtol=1e-9, atol=1e-12)

    # With spherical inertia the mean torque is J delta_w / dt. Integrate
    # m x B by the trapezoid rule using the noiseless body field. The body
    # turns less than 0.005 rad per interval, giving a few ppm of error.
    applied = np.clip(request, -actual, actual)
    # The record is instantaneous at the start of the interval. The rate
    # change below uses the mean torque over the same interval.
    instantaneous = np.cross(applied, run.magnetometer_clean[1])
    for name in ("magnetorquer_torque", "AOCS_torque", "total_torque"):
        np.testing.assert_allclose(run.fields[name][1], instantaneous, rtol=1e-9, atol=1e-17)
    field = 0.5 * (run.magnetometer_clean[1] + run.magnetometer_clean[2])
    expected = np.cross(applied, field)
    measured = inertia * (run.satellite_rate[2] - run.satellite_rate[1]) / dt
    assert np.linalg.norm(expected) > 1e-8
    np.testing.assert_allclose(measured, expected, rtol=0.0, atol=2e-5 * np.linalg.norm(expected))


@pytest.mark.parametrize("backend", BACKENDS)
def test_model_must_list_the_same_devices(backend: str) -> None:
    truth = _satellite()
    short = _satellite(sensors=_sensors()[:2])
    swapped = _satellite(sensors=[_sensors()[1], _sensors()[0], _sensors()[2]])
    renamed = _satellite(wheel_names=("x", None, None))
    with pytest.raises(ValueError, match="model_satellite has 2 sensors; the satellite has 3"):
        _run(truth, short, backend)
    with pytest.raises(ValueError, match=r"model_satellite sensors\[0\] is a Magnetometer"):
        _run(truth, swapped, backend)
    with pytest.raises(ValueError, match=r"reaction_wheels\[0\] is named 'x'"):
        _run(truth, renamed, backend)


# Closed-loop pointing when the controller's model satellite is wrong.
#
# The feedback-linearised MRP law cancels the dynamics with the model inertia
# ``J_m``. For a slew from rest with small rates the true closed loop is, to
# first order, ``J_bus w_dot = J_bus,m nu``; when ``J_m = (1 + e) J`` (rotors
# unchanged and small) this is the error equation
# ``s'' + (1 + e) K_D s' + (1 + e) K_P s = 0``. The reference is that linear
# second-order response, integrated in closed form below: the run must settle
# (2 % of the initial angle) when it predicts, and the error must decay to
# zero, since no disturbance acts. A wheel-axis error only tilts the applied
# torque by a few degrees, so its run must settle like the matched one.

ANGLE = 0.2
TF = 150.0
DT = 0.1


def _linear_settling_time(scale: float, times: np.ndarray) -> float:
    """2 % settling time of x'' + scale K_D x' + scale K_P x = 0, x(0) = 1, x'(0) = 0."""
    a, b = scale * KD, scale * KP
    roots = np.roots([1.0, a, b])
    # Underdamped for every scale tested: roots r +- i w.
    r, w = roots[0].real, abs(roots[0].imag)
    x = np.exp(r * times) * (np.cos(w * times) - r / w * np.sin(w * times))
    outside = np.flatnonzero(np.abs(x) > 0.02)
    return float(times[outside[-1] + 1])


def _linear_envelope(scale: float, t: float) -> float:
    """Bound exp(r t) (1 + |r| / w) of the same linear response."""
    roots = np.roots([1.0, scale * KD, scale * KP])
    r, w = roots[0].real, abs(roots[0].imag)
    return float(np.exp(r * t) * (1.0 + abs(r) / w))


def _measured(model_inertia: np.ndarray, tilt_deg: float, backend: str) -> tuple[np.ndarray, np.ndarray]:
    truth = _satellite(sensors=[])
    model = _satellite(model_inertia, tilt_deg=tilt_deg, sensors=[])
    run = _run(
        truth,
        model,
        backend,
        tf=TF,
        state=_state(ANGLE),
        fmt=ResultsFormat(),
    )
    attitude = np.asarray(run.satellite_attitude)
    angle = np.array([_rotation_angle(_dcm(q)) for q in attitude])
    return np.asarray(run.times_s), angle


def _settling_time(times: np.ndarray, angle: np.ndarray) -> float:
    outside = np.flatnonzero(angle > 0.02 * ANGLE)
    return float(times[outside[-1] + 1])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("error", [0.0, -0.1, 0.1, -0.3, 0.3])
def test_inertia_error_settles_as_the_scaled_linear_loop(backend: str, error: float) -> None:
    times, angle = _measured((1.0 + error) * INERTIA, 0.0, backend)
    predicted = _linear_settling_time(1.0 + error, times)
    measured = _settling_time(times, angle)
    assert abs(measured - predicted) <= 0.02 * predicted + DT
    # No disturbance acts: the error decays inside the linear envelope.
    assert angle[-1] <= 2.0 * ANGLE * _linear_envelope(1.0 + error, TF)
    assert angle[-1] < angle[len(angle) // 2]


@pytest.mark.parametrize("backend", BACKENDS)
def test_wheel_axis_error_settles_like_the_matched_loop(backend: str) -> None:
    times, angle = _measured(INERTIA, 2.0, backend)
    predicted = _linear_settling_time(1.0, times)
    assert abs(_settling_time(times, angle) - predicted) <= 0.02 * predicted + DT
    assert angle[-1] <= 2.0 * ANGLE * _linear_envelope(1.0, TF)
