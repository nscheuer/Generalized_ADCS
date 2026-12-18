"""Closed-loop histories through simulate() with analytical or geometric checks."""

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from GenADCS import OnboardInputs
from GenADCS import (
    DE421,
    ADCSSubsystem,
    AttitudeState,
    DynamicsConfig,
    Environment,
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
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    AngularRateGoal,
    QuaternionGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
)
from GenADCS.backends.python.hardware.OBC_subsystem import (
    FDIR,
    CovarianceAbove,
    CovarianceBelow,
    Mode,
    OBCSubsystem,
    StateMachine,
    Transition,
    WheelSaturationMonitor,
)
from GenADCS.tests.conformance._numerical_jacobian import jacobian
from GenADCS.tests.conformance.hardware.ADCS_subsystem.test_mekf_ekf_first_tick import (
    mekf_gyro,
    mekf_predict,
    mekf_tracker,
    qconj,
    qexp,
    qlog,
    qmul,
    skew,
)
from GenADCS.tests.conformance.propagation.test_analytical_simulations import (
    BACKENDS,
    IDENTITY,
    RADIUS,
    SOLVERS,
    V_DIRECTION,
    _check_attitude,
    _close,
    _orbit,
    _solver,
)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", SOLVERS)
def test_wheel_limit_trips_obc_then_reverses_on_next_adcs_tick(backend, kind):
    """The OBC polls every third step and the controller every fourth step."""
    dt, j, rotor, cap, limit = 0.25, 0.1, 0.001, 0.004, 0.0045
    z = np.array([0.0, 0.0, 1.0])
    kd = (j - rotor) / (8 * dt)
    ctrl = AttitudeController(feedback=QuaternionPD(kp=0.01, kd=kd))
    adcs = ADCSSubsystem(
        N=4,
        reaction_wheels=[ReactionWheel((0.0, 0.0, 0.0), tuple(z), rotor, cap, limit)],
        state_machine=ADCSStateMachine(
            initial="spin",
            modes=[
                ADCSMode("spin", goal=AngularRateGoal(0.2 * z), controller=ctrl),
                ADCSMode("brake", goal=AngularRateGoal(np.zeros(3)), controller=ctrl),
            ],
        ),
    )
    obc = OBCSubsystem(
        N=3,
        state_machine=StateMachine(
            initial="run",
            modes=[
                Mode("run", bindings={"adcs": "spin"}),
                Mode("safe", bindings={"adcs": "brake"}),
            ],
            transitions=[],
        ),
        fdir=FDIR([WheelSaturationMonitor(0.95)], safe_mode="safe"),
    )
    env = Environment()
    sat = Satellite(
        SatelliteGeometry(4.0, np.diag([0.08, 0.09, j])), adcs=adcs, obc=obc
    )
    state = State(
        AttitudeState(IDENTITY, np.zeros(3)),
        _orbit(env),
        WheelMomentumState(wheel_momentum=[0.0]),
    )
    rows = simulate(
        sat,
        env,
        DynamicsConfig(),
        state,
        _solver(kind, dt, 5.0),
        backend=backend,
        resultsformat=ResultsFormat(
            obc_mode=True,
            adcs_mode=True,
            satellite_rate=True,
            satellite_wheel_momenta=True,
            commanded_wheel_torque=True,
        ),
        onboard_inputs=OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
    ).satellites["sat_000"]

    # The commands at steps 0 and 4 both clip. With H = j*w + h = 0 the
    # wheel fills at limit*(j-rotor)/(j*cap*dt) = 4.455 steps. It is still
    # below threshold at the first poll (3), full at the second (6), and
    # held there until ADCS acts at 8. Each brake command halves the rate
    # over four steps with a linear ramp between updates.
    k = np.arange(21)
    _close(rows.times_s, k * dt, 1e-12)
    np.testing.assert_array_equal(rows.obc_mode[:, 0], k >= 6)
    np.testing.assert_array_equal(rows.adcs_mode[:, 0], k >= 8)
    peak = limit / j
    elapsed = np.maximum(k - 8, 0)
    held_rate = peak * 0.5 ** (elapsed // 4)
    braking = held_rate * (1.0 - (elapsed % 4) / 8)
    spin = np.minimum(k * dt * cap / (j - rotor), peak)
    rate = np.where(k < 8, spin, braking)
    _close(
        rows.commanded_wheel_torque[:, 0], np.where(k < 8, cap, -kd * held_rate), 1e-12
    )
    _close(rows.satellite_rate, rate[:, None] * z, 1e-11)
    _close(rows.satellite_wheel_momenta[:, 0], -j * rate, 1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", SOLVERS)
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("dt", [0.25, 0.125])
@pytest.mark.parametrize("case", ["on-tick", "next-float", "previous-float", "mid-step"])
def test_wheel_fills_at_the_physical_time(
    backend: str, kind: str, sign: int, dt: float, case: str
) -> None:
    stop, j, rotor, torque = 2.0, 0.1, 1e-4, 1e-3
    acceleration = torque / (j - rotor)
    limit = j * acceleration * (stop - dt / 2 if case == "mid-step" else stop)
    if case == "next-float":
        limit = float(np.nextafter(limit, np.inf))
    elif case == "previous-float":
        limit = float(np.nextafter(limit, 0.0))
    z = np.array([0.0, 0.0, 1.0])
    ctrl = AttitudeController(feedback=QuaternionPD(kp=0.01, kd=0.1))
    adcs = ADCSSubsystem(
        reaction_wheels=[ReactionWheel((0.0, 0.0, 0.0), tuple(z), rotor, torque, limit)],
        state_machine=ADCSStateMachine(
            initial="spin",
            modes=[
                ADCSMode("spin", goal=AngularRateGoal(sign * z), controller=ctrl),
                ADCSMode("coast"),
            ],
            timeline=[(stop, "coast")],
        ),
    )
    env = Environment()
    state = State(
        AttitudeState(IDENTITY, np.zeros(3)),
        _orbit(env),
        WheelMomentumState(wheel_momentum=[0.0]),
    )
    rows = simulate(
        Satellite(SatelliteGeometry(4.0, j * np.eye(3)), adcs=adcs),
        env,
        DynamicsConfig(),
        state,
        _solver(kind, dt, 6.0),
        backend=backend,
        resultsformat=ResultsFormat(
            satellite_rate=True, satellite_attitude=True, satellite_wheel_momenta=True
        ),
        onboard_inputs=OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
    ).satellites["sat_000"]
    assert rows.satellite_rate is not None
    assert rows.satellite_wheel_momenta is not None
    # H = J*w + h stays zero. Torque ends at the earlier of saturation
    # or the coast command, then the body keeps that rate through 6 s.
    active = np.minimum(rows.times_s, min(stop, limit / (j * acceleration)))
    rate = sign * acceleration * active
    angle = rate * (rows.times_s - 0.5 * active)
    _close(rows.satellite_rate[:, 2], rate, 1e-11)
    _close(rows.satellite_wheel_momenta[:, 0], -j * rate, 1e-12)
    _check_attitude(rows.satellite_attitude, Rotation.from_rotvec(-angle[:, None] * z), 1e-9)


def _gyro(mount, noise):
    return Gyroscope(np.zeros(3), mount, IDENTITY, 10.0, noise, np.zeros(3))


def _tracker(mount, noise):
    return AutonomousStarTracker(
        np.zeros(3), mount, IDENTITY, 10.0, noise, np.zeros(3), fov_half_angle=0.001
    )


def _spin_increment(rate: np.ndarray, dt: float) -> np.ndarray:
    """The filter's RK4 turn over ``dt`` of a body spinning at constant ``rate``.

    The 0.1 to 0.2 rad turn takes two normalized RK4 substeps (0.1 rad cap).
    Fixed-axis spin is scalar complex rotation at half the body rate.
    """
    speed = float(np.linalg.norm(rate))
    z = complex(0.0, -0.5 * speed * (dt / 2))
    b = 1 + z / 2
    c = 1 + z * (b / abs(b)) / 2
    d = 1 + z * (c / abs(c))
    half = 1 + z * (1 + 2 * b / abs(b) + 2 * c / abs(c) + d / abs(d)) / 6
    spin = (half / abs(half)) ** 2
    return np.array([spin.real, *(spin.imag * rate / speed)])


def _spherical_predict(
    q: np.ndarray, rate: np.ndarray, p: np.ndarray, psd: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent dynamics prediction for the torque-free sphere below."""
    # Euler's equations give constant rate here. The transition is the
    # derivative of the RK4 step in the left attitude error (issue #882,
    # part 4): the turn moves an attitude error with it, and a rate error
    # changes the turn (differenced). The noise is the linearized system
    # de/dt = -rate x e - dw, d(dw)/dt = noise.
    assert 0.1 < np.linalg.norm(rate) * dt < 0.2
    spin_rate = np.asarray(rate, dtype=float)
    inc = _spin_increment(spin_rate, dt)

    def carried(e: np.ndarray) -> np.ndarray:
        return qlog(qmul(qmul(inc, qexp(e)), qconj(inc)))

    def turned(x: np.ndarray) -> np.ndarray:
        return qlog(qmul(_spin_increment(x, dt), qconj(inc)))

    phi = np.eye(6)
    phi[:3, :3] = jacobian(carried, np.zeros(3))
    phi[:3, 3:] = jacobian(turned, spin_rate)
    predicted = phi @ p @ phi.T
    f = np.zeros((6, 6))
    f[:3, :3] = -skew(rate)
    f[:3, 3:] = -np.eye(3)
    # Integrate exp(F t) G Q G.T exp(F.T t) directly, independently of
    # the filter's Van Loan discretization. G selects the rate columns.
    nodes, weights = np.polynomial.legendre.leggauss(9)
    for node, weight in zip(nodes, weights):
        response = expm(f * (0.5 * dt * (node + 1)))[:, 3:]
        predicted += 0.5 * dt * weight * (response @ psd @ response.T)
    return qmul(inc, q), rate, predicted


@pytest.mark.parametrize("propagation", ["constant_rate", "default"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", SOLVERS)
def test_tracker_occultation_covariance_and_reacquisition(backend, kind, propagation):
    """Spin the tracker across Earth's disk. The gyro keeps reporting throughout."""
    dt = 0.5
    w = np.array([0.0, -0.3, 0.0])
    gyro_r, tracker_r = 4e-6 * np.eye(3), 2.5e-7 * np.eye(3)
    p0, psd = 1e-6 * np.eye(6), 1e-6 * np.eye(3)
    prior = w + np.array([0.001, -0.002, 0.001])
    # Pin the legacy model and exercise the actual default independently.
    options = {} if propagation == "default" else {"propagation": propagation}
    predict = _spherical_predict if propagation == "default" else mekf_predict
    adcs = ADCSSubsystem(
        N=1,
        sensors=[_gyro(IDENTITY, gyro_r), _tracker(IDENTITY, tracker_r)],
        estimator=AttitudeMEKF(IDENTITY, prior, p0, psd, **options),
    )
    high, low = 1.5e-5, 6e-6
    obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="track",
            modes=[Mode("track"), Mode("coast"), Mode("recovered")],
            transitions=[
                Transition("track", "coast", CovarianceAbove(high)),
                Transition("coast", "recovered", CovarianceBelow(low)),
            ],
        )
    )
    env = Environment(ephemeris=DE421())
    sat = Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs, obc=obc)
    rows = simulate(
        sat,
        env,
        DynamicsConfig(),
        State(AttitudeState(IDENTITY, w), _orbit(env)),
        _solver(kind, dt, 12.0),
        backend=backend,
        seed=17,
        resultsformat=ResultsFormat(
            obc_mode=True,
            satellite_attitude=True,
            gyroscope_clean=True,
            autonomous_star_tracker_clean=True,
            gyroscope_reading=True,
            autonomous_star_tracker_reading=True,
            estimated_attitude=True,
            estimated_rate=True,
            estimated_covariance=True,
        ),
    ).satellites["sat_000"]

    # Exact circular orbit and principal-axis spin, independent of recorded truth.
    t = dt * np.arange(25)
    _close(rows.times_s, t, 1e-12)
    body = Rotation.from_rotvec(-t[:, None] * w)
    _check_attitude(rows.satellite_attitude, body, 2e-6)
    phase = np.sqrt(env.planetary_body.gravitational_parameter / RADIUS**3) * t
    nadir = (
        -np.cos(phase)[:, None] * np.array([1, 0, 0])
        - np.sin(phase)[:, None] * V_DIRECTION
    )
    # The tracker looks along body +Z. The limb is at arcsin(R_earth / r).
    occulted = body.apply(nadir)[:, 2] >= np.sqrt(1 - (6_378_137.0 / RADIUS) ** 2)
    tracker = rows.autonomous_star_tracker_reading.reshape(len(t), 4)
    gyro = rows.gyroscope_reading.reshape(len(t), 3)
    np.testing.assert_array_equal(np.flatnonzero(occulted), np.arange(3, 19))
    clean = rows.autonomous_star_tracker_clean.reshape(len(t), 4)
    _close(rows.gyroscope_clean.reshape(len(t), 3), np.tile(w, (len(t), 1)), 1e-12)
    _check_attitude(clean[~occulted], body[~occulted], 2e-6)
    assert np.isnan(clean[occulted]).all()
    assert np.isnan(tracker[occulted]).all()
    assert np.isfinite(tracker[~occulted]).all()
    assert np.isfinite(gyro).all()

    # Condition the independent NumPy MEKF on the actual noisy observations.
    # The OBC sees the previous posterior before this tick's measurements.
    q, rate, p = IDENTITY, prior, p0
    mode = 0
    modes = []
    for k in range(len(t)):
        if mode == 0 and np.trace(p) > high:
            mode = 1
        elif mode == 1 and np.trace(p) < low:
            mode = 2
        modes.append(mode)
        if k:
            q, rate, p = predict(q, rate, p, psd, dt)
        q, rate, p = mekf_gyro(q, rate, p, gyro[k], np.eye(3), np.zeros(3), gyro_r)
        if not occulted[k]:
            q, rate, p = mekf_tracker(q, rate, p, tracker[k], IDENTITY, tracker_r)
        _close(rows.estimated_rate[k], rate, 1e-10)
        _close(rows.estimated_covariance[k].reshape(6, 6), p, 1e-13)
        _close(
            rows.estimated_attitude[k] * np.sign(rows.estimated_attitude[k] @ q),
            q,
            1e-10,
        )
    assert 3 < modes.index(1) < 19
    assert modes.index(2) == 20
    np.testing.assert_array_equal(rows.obc_mode[:, 0], modes)


def _quat(rotation):
    """SciPy's xyzw to GenADCS's wxyz."""
    return rotation.as_quat()[[3, 0, 1, 2]]


def _run_in_frame(backend, kind, change):
    """Express the same three-wheel spacecraft in a new body basis."""
    r = change.as_matrix()

    def tensor(diagonal):
        return r @ np.diag(diagonal) @ r.T

    def attitude(vector):
        return _quat(change * Rotation.from_rotvec(vector))

    # Body-to-sensor maps transform on the right. The noise stays in the
    # physical sensor axes, so the same seed gives the same realization.
    gyro_mount = _quat(Rotation.from_rotvec([0.3, -0.2, 0.4]) * change.inv())
    tracker_mount = _quat(change.inv())
    sensors = [
        _gyro(gyro_mount, np.diag([1e-6, 4e-6, 2e-6])),
        _tracker(tracker_mount, np.diag([5e-6, 1e-6, 3e-6])),
    ]
    basis = np.kron(np.eye(2), r)
    p0 = np.diag([1e-3, 2e-3, 3e-3, 4e-5, 7e-5, 2e-5])
    estimator = AttitudeMEKF(
        attitude([0.11, -0.03, 0.09]),
        r @ [0.03, -0.01, 0.02],
        basis @ p0 @ basis.T,
        tensor([5e-6, 2e-6, 3e-6]),
    )
    feedback = QuaternionPD(
        kp=tensor([0.02, 0.032, 0.04]), kd=tensor([0.04, 0.02, 0.03])
    )
    mode = ADCSMode(
        "point",
        goal=QuaternionGoal(attitude([-0.13, 0.08, -0.07])),
        controller=AttitudeController(feedback=feedback),
    )
    adcs = ADCSSubsystem(
        N=1,
        sensors=sensors,
        estimator=estimator,
        reaction_wheels=[
            ReactionWheel((0.0, 0.0, 0.0), tuple(axis), 0.001, 0.01, 0.03)
            for axis in r.T
        ],
        state_machine=ADCSStateMachine(initial="point", modes=[mode]),
    )
    env = Environment(ephemeris=DE421())
    sat = Satellite(SatelliteGeometry(4.0, tensor([0.08, 0.09, 0.1])), adcs=adcs)
    state = State(
        AttitudeState(attitude([0.09, -0.04, 0.06]), r @ [0.02, -0.015, 0.017]),
        _orbit(env),
        WheelMomentumState(wheel_momentum=[0.003, -0.001, 0.002]),
    )
    return simulate(
        sat,
        env,
        DynamicsConfig(),
        state,
        _solver(kind, 0.125, 2.0),
        backend=backend,
        seed=41,
        resultsformat=ResultsFormat(
            satellite_rate=True,
            satellite_attitude=True,
            satellite_wheel_momenta=True,
            gyroscope_reading=True,
            autonomous_star_tracker_reading=True,
            estimated_attitude=True,
            estimated_rate=True,
            estimated_covariance=True,
            reference_torque=True,
            commanded_wheel_torque=True,
        ),
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    ).satellites["sat_000"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", SOLVERS)
def test_estimator_and_wheel_control_are_independent_of_body_basis(backend, kind):
    """Changing coordinates must leave the physical slew and instrument readings alone."""
    change = Rotation.from_rotvec([0.53, -0.71, 0.38])
    a = _run_in_frame(backend, kind, Rotation.identity())
    b = _run_in_frame(backend, kind, change)
    _close(a.times_s, 0.125 * np.arange(17), 1e-12)
    _close(b.times_s, a.times_s, 1e-12)
    assert np.max(np.abs(a.commanded_wheel_torque)) > 1e-3
    assert np.linalg.norm(a.satellite_rate[-1] - a.satellite_rate[0]) > 0.01
    _close(b.commanded_wheel_torque, a.commanded_wheel_torque, 1e-11)
    _close(b.satellite_wheel_momenta, a.satellite_wheel_momenta, 1e-11)
    _close(b.gyroscope_reading, a.gyroscope_reading, 1e-10)
    for field in ("satellite_rate", "estimated_rate", "reference_torque"):
        _close(b.fields[field], change.apply(a.fields[field]), 1e-10)
    for field in (
        "satellite_attitude",
        "estimated_attitude",
        "autonomous_star_tracker_reading",
    ):
        original = Rotation.from_quat(a.fields[field].reshape(-1, 4)[:, [1, 2, 3, 0]])
        expected = (
            original
            if field == "autonomous_star_tracker_reading"
            else change * original
        )
        _check_attitude(b.fields[field].reshape(-1, 4), expected, 1e-10)
    basis = np.kron(np.eye(2), change.as_matrix())
    expected_p = basis @ a.estimated_covariance.reshape(-1, 6, 6) @ basis.T
    _close(b.estimated_covariance.reshape(-1, 6, 6), expected_p, 1e-13)
