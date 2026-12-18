"""Accelerometer gravity, saturated-wheel estimator torque, augmented NEES, field-model errors.

Every expected value comes from a closed form, not from a backend:

* a free-falling accelerometer senses only the non-gravitational specific
  force, so with the Sun and Moon as the only force it reads zero, and with a
  body-fixed force F through the center of mass it reads F / m;
* a wheel held at its momentum limit delivers no torque, so a predict-only
  augmented filter fed the true wheel momentum must follow the true body rate,
  which stays at the closed-form cap ``limit / J_zz`` of a one-wheel z slew;
* the NEES of an augmented filter is ``e' P6^-1 e`` with ``e`` the rotation
  vector of ``q_true q_est^-1`` followed by ``w_true - w_est``, evaluated here
  from the recorded truth, estimate and covariance;
* a magnetic field model that is not IGRF14, CHAOS8 or WMM, or no model with
  magnetorquers, is an error from ``simulate()`` on every backend (the check
  itself is tested in ``test_magnetic_setup.py``).
"""

from typing import Any

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    DE421,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.dynamics import (
    BodyFixedForceModel,
    LunisolarForceModel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    Magnetorquer,
    MRPFeedbackLinearized,
    Passthrough,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Accelerometer,
    Gyroscope,
)

BACKENDS = ("Python", "C", "Rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
EPOCH_UTC_JD = 2_461_000.5


def _orbit(radius: float = 7.0e6) -> OrbitalState:
    speed = float(np.sqrt(3.986004415e14 / radius))
    return OrbitalState.from_cartesian((radius, 0.0, 0.0), (0.0, speed, 0.0), EPOCH_UTC_JD)


def _accelerometer_run(backend: str, extra_forces: list) -> np.ndarray:
    environment = Environment(ephemeris=DE421())
    geometry = SatelliteGeometry(10.0, np.eye(3) * 0.2, [])
    forces = [LunisolarForceModel(geometry, environment.ephemeris), *extra_forces]
    satellite = Satellite(
        geometry,
        ADCSSubsystem(
            sensors=[Accelerometer(ZERO, IDENTITY, IDENTITY, 100.0, np.eye(3) * 1e-30, ZERO)],
            N=1,
        ),
    )
    state = State(AttitudeState(IDENTITY, ZERO), _orbit())
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=forces),
        state,
        CoupledSolver(CoupledRK4Propagator(1.0), tf=20.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=1, accelerometer_clean=True),
    )
    sat = next(iter(result.satellites.values()))
    return np.asarray(sat.fields["accelerometer_clean"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_accelerometer_does_not_sense_lunisolar_gravity(backend: str) -> None:
    """Sun and Moon are gravity: free fall under them reads zero (not ~1e-6 m/s^2)."""
    reading = _accelerometer_run(backend, [])
    np.testing.assert_allclose(reading, 0.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_accelerometer_reads_nongravitational_force_with_lunisolar_on(backend: str) -> None:
    """With the Sun and Moon on, a 1 mN body-fixed force on 10 kg reads 1e-4 m/s^2."""
    reading = _accelerometer_run(backend, [BodyFixedForceModel(np.array([1e-3, 0.0, 0.0]))])
    np.testing.assert_allclose(reading, [[1e-4, 0.0, 0.0]] * reading.shape[0], rtol=0, atol=1e-12)


# --- Estimator torque of saturated wheels ------------------------------------

WHEEL_LIMIT = 2e-4
Z_INERTIA = 0.00667


def _wheel_estimator_run(
    backend: str,
    estimator: Any,
    *,
    every: int = 1,
    solver: Solver | CoupledSolver | None = None,
    initial_h: float = 0.0,
    start_at: float = 0.0,
) -> dict:
    """The slew of the wheel-saturation conformance test with a predict-only filter."""
    inertia = np.diag((0.0333, 0.0333, Z_INERTIA))
    wheel = ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 5e-6, 3e-5, WHEEL_LIMIT)
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.01, kd=0.2),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    target = (np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4))
    goal = QuaternionGoal(target)
    modes = [ADCSMode("slew", goal=goal, controller=controller)]
    timeline = []
    if start_at:
        modes.append(
            ADCSMode(
                "estimate",
                goal=goal,
                controller=controller,
                estimator=estimator,
                reset_estimator=True,
            )
        )
        timeline.append((start_at, "estimate"))
        estimator = None
    adcs = ADCSSubsystem(
        reaction_wheels=[wheel],
        N=every,
        estimator=estimator,
        state_machine=ADCSStateMachine(
            initial="slew",
            modes=modes,
            timeline=timeline,
        ),
    )
    satellite = Satellite(SatelliteGeometry(4.0, inertia), adcs=adcs)
    state = State(
        AttitudeState(IDENTITY, ZERO),
        _orbit(),
        WheelMomentumState(wheel_momentum=[initial_h]),
    )
    if solver is None:
        solver = CoupledSolver(CoupledRK4Propagator(0.1), tf=60.0, progress=False)
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            commanded_wheel_torque=True,
            estimated_rate=True,
            estimated_attitude=True,
        ),
        onboard_inputs=OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")
        if start_at
        else OnboardInputs(wheel_momentum="ideal"),
    )
    return dict(next(iter(result.satellites.values())).fields)


def _wheel_estimator() -> AugmentedAttitudeMEKF:
    return AugmentedAttitudeMEKF(
        IDENTITY,
        ZERO,
        np.eye(9) * 1e-6,
        1e-12,
        estimate_external_torque=True,
        external_torque_psd=1e-30,
        inertia=np.diag((0.0333, 0.0333, Z_INERTIA)),
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_augmented_filter_drops_the_command_of_a_held_wheel(backend: str) -> None:
    estimator = _wheel_estimator()
    fields = _wheel_estimator_run(backend, estimator)
    momentum = np.asarray(fields["satellite_wheel_momenta"])[:, 0]
    command = np.asarray(fields["commanded_wheel_torque"])[:, 0]
    # The controller keeps pushing the wheel outward after it reaches its limit.
    pushed = (np.abs(momentum) == WHEEL_LIMIT) & (-command * momentum > 0.0)
    assert pushed.sum() > 100
    true_rate_z = np.asarray(fields["satellite_rate"])[:, 2]
    est_rate_z = np.asarray(fields["estimated_rate"])[:, 2]
    cap = WHEEL_LIMIT / Z_INERTIA
    assert np.abs(true_rate_z).max() <= cap * (1.0 + 1e-9)
    # Fed the command of the held wheel, the filter's rate would run past the cap
    # (the command acts on J_zz for the rest of the run); without it, it holds it.
    assert np.abs(est_rate_z).max() <= cap * 1.05
    np.testing.assert_allclose(est_rate_z[-1], true_rate_z[-1], rtol=0, atol=0.05 * cap)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["rk4", "split", "dop853"])
@pytest.mark.parametrize("initial_h", [0.0, 0.25 * WHEEL_LIMIT])
def test_augmented_filter_keeps_impulse_before_wheel_saturates(
    backend: str, kind: str, initial_h: float
) -> None:
    """The wheel fills between t=0 and the first sample at 10 s."""
    from GenADCS.tests.conformance.propagation.test_analytical_simulations import (
        _solver,
    )

    estimator = _wheel_estimator()
    fields = _wheel_estimator_run(
        backend,
        estimator,
        every=100,
        solver=_solver(kind, 0.1, 20.0),
        initial_h=initial_h,
    )
    # No external torque. J_zz*w_z + h stays equal to the initial wheel
    # momentum. The second interval starts full and adds no further impulse.
    samples = [0, 100, 200]
    np.testing.assert_allclose(
        fields["satellite_wheel_momenta"][samples, 0],
        [initial_h, WHEEL_LIMIT, WHEEL_LIMIT],
        rtol=0,
        atol=1e-12,
    )
    cap = (initial_h - WHEEL_LIMIT) / Z_INERTIA
    for name in ("satellite_rate", "estimated_rate"):
        np.testing.assert_allclose(
            fields[name][samples, 2], [0.0, cap, cap], rtol=0, atol=1e-9
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_enabling_filter_does_not_replay_wheel_impulse(backend: str) -> None:
    """A reset at 20 s sees only the held wheel over the preceding 10 s."""
    fields = _wheel_estimator_run(
        backend,
        _wheel_estimator(),
        every=100,
        solver=CoupledSolver(CoupledRK4Propagator(0.1), tf=20.0, progress=False),
        initial_h=0.25 * WHEEL_LIMIT,
        start_at=20.0,
    )
    np.testing.assert_allclose(
        fields["satellite_wheel_momenta"][[100, 200], 0],
        WHEEL_LIMIT,
        rtol=0,
        atol=1e-12,
    )
    assert np.isnan(fields["estimated_rate"][100, 2])
    np.testing.assert_allclose(fields["estimated_rate"][200], ZERO, rtol=0, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", ["rk4", "split", "dop853"])
@pytest.mark.parametrize(
    "cls", [AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF]
)
def test_augmented_filter_precession_during_a_wheel_ramp(
    backend: str, solver: str, cls: type
) -> None:
    """A z wheel on a spherical body turns the transverse rate through integral(h / J)."""
    dt, inertia, rotor, limit, h0 = 0.25, 0.5, 0.01, 0.02, 0.02
    rate = np.array([0.3, 0.0, 0.0])
    tensor = inertia * np.eye(3)
    estimator = cls(
        IDENTITY,
        rate,
        1e-12 * np.eye(12),
        0.0,
        estimate_inertia=True,
        initial_inertia=tensor,
    )
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=1.0, kd=0.2),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    goal = QuaternionGoal((np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)))
    mode = ADCSMode("slew", goal=goal, controller=controller)
    wheel = ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), rotor, limit, 1.0)
    adcs = ADCSSubsystem(
        N=1,
        estimator=estimator,
        reaction_wheels=[wheel],
        state_machine=ADCSStateMachine(initial="slew", modes=[mode]),
    )
    state = State(
        AttitudeState(IDENTITY, rate),
        _orbit(),
        WheelMomentumState(wheel_momentum=[h0]),
    )
    from GenADCS import (
        AttitudeSolver,
        CoupledDOP853Propagator,
        KeplerianOrbitalPropagator,
        OrbitalSolver,
        RK4AttitudePropagator,
    )

    if solver == "split":
        run = Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
            tf=dt,
            progress=False,
        )
    else:
        prop = CoupledRK4Propagator(dt) if solver == "rk4" else CoupledDOP853Propagator(dt)
        run = CoupledSolver(prop, tf=dt, progress=False)
    result = simulate(
        Satellite(SatelliteGeometry(4.0, tensor), adcs=adcs),
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        run,
        backend=backend,
        resultsformat=ResultsFormat(estimated_rate=True, commanded_wheel_torque=True),
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    ).satellites["sat_000"]

    # Motor torque is capped throughout the first interval, with no momentum
    # saturation. The rotor contributes to the measured relative momentum.
    wz = -limit * dt / (inertia - rotor)
    h1 = h0 - inertia * wz
    # Euler's equation gives d(wx + i wy)/dt = i h(t) (wx + i wy) / J.
    angle = (h0 + h1) * dt / (2.0 * inertia)
    expected = [rate[0] * np.cos(angle), rate[0] * np.sin(angle), wz]
    assert result.commanded_wheel_torque is not None
    assert result.satellite_wheel_momenta is not None
    assert result.estimated_rate is not None
    np.testing.assert_allclose(result.commanded_wheel_torque[0, 0], -limit, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.satellite_wheel_momenta[1, 0], h1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.estimated_rate[1], expected, rtol=0, atol=1e-9)


# --- NEES of the augmented filters -------------------------------------------


def _rotation_vector(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    vector = q[1:]
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        return np.zeros(3)
    angle = 2.0 * np.arctan2(norm, q[0])
    if angle > np.pi:
        angle -= 2.0 * np.pi
    return angle * vector / norm


def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    )


@pytest.mark.parametrize("solver_kind", ["coupled_rk4", "split"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cls", [AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF])
def test_augmented_filters_record_nees(backend: str, cls: type, solver_kind: str) -> None:
    from GenADCS import (
        AttitudeSolver,
        KeplerianOrbitalPropagator,
        OrbitalSolver,
        RK4AttitudePropagator,
    )

    gyro = Gyroscope(
        ZERO, IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, np.array([0.002, -0.001, 0.0015]),
        estimate_bias=True,
    )
    estimator = cls(
        IDENTITY,
        np.array([0.01, 0.0, 0.0]),
        np.eye(9) * 0.01,
        1e-8,
        sensor_bias_psd=1e-12,
        initial_sensor_bias=np.zeros(3),
    )
    satellite = Satellite(
        SatelliteGeometry(10.0, np.diag([1.0, 1.2, 1.5]), []),
        ADCSSubsystem(sensors=[gyro], estimator=estimator, N=1),
    )
    state = State(AttitudeState(IDENTITY, np.array([0.01, -0.02, 0.03])), _orbit())
    if solver_kind == "split":
        solver = Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.5)),
            attitude=AttitudeSolver(RK4AttitudePropagator(0.5)),
            tf=10.0,
            progress=False,
        )
    else:
        solver = CoupledSolver(CoupledRK4Propagator(0.5), tf=10.0, progress=False)
    result = simulate(
        satellite,
        Environment(),
        DynamicsConfig(),
        state,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            estimated_attitude=True,
            estimated_rate=True,
            estimated_covariance=True,
            normalized_estimation_error_squared=True,
        ),
    )
    fields = next(iter(result.satellites.values())).fields
    nees = np.asarray(fields["normalized_estimation_error_squared"])[:, 0]
    q_true = np.asarray(fields["satellite_attitude"])
    w_true = np.asarray(fields["satellite_rate"])
    q_est = np.asarray(fields["estimated_attitude"])
    w_est = np.asarray(fields["estimated_rate"])
    cov = np.asarray(fields["estimated_covariance"])
    rows = np.arange(1, nees.size)
    assert np.all(np.isfinite(nees[rows]))
    for k in rows:
        conjugate = q_est[k] * np.array([1.0, -1.0, -1.0, -1.0])
        error = np.concatenate(
            [_rotation_vector(_multiply(q_true[k], conjugate)), w_true[k] - w_est[k]]
        )
        n = int(round(np.sqrt(cov[k].size)))
        p6 = cov[k].reshape(n, n)[:6, :6]
        expected = error @ np.linalg.solve(p6, error)
        np.testing.assert_allclose(nees[k], expected, rtol=1e-6, atol=1e-9)


# --- Magnetic field model errors ----------------------------------------------


class _CustomField:
    """A field model that is none of IGRF14, CHAOS8 or WMM."""


def _field_run(backend: str, environment: Environment, adcs: ADCSSubsystem) -> None:
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3) * 0.2, []), adcs)
    state = State(AttitudeState(IDENTITY, np.array([0.0, 0.0, 0.01])), _orbit())
    simulate(
        satellite,
        environment,
        DynamicsConfig(),
        state,
        CoupledSolver(CoupledRK4Propagator(1.0), tf=5.0, progress=False),
        backend=backend,
    )


def _mtq_adcs() -> ADCSSubsystem:
    return ADCSSubsystem(magnetorquers=[Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.2)], N=1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_rejects_an_unknown_field_model(backend: str) -> None:
    """Through ``simulate()``: the check of ``_prepare`` runs before any step."""
    environment = Environment(magnetic_field=_CustomField())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="environment.magnetic_field must be IGRF14"):
        _field_run(backend, environment, _mtq_adcs())


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_rejects_magnetorquers_without_a_field_model(backend: str) -> None:
    with pytest.raises(ValueError, match="require environment.magnetic_field"):
        _field_run(backend, Environment(), _mtq_adcs())
