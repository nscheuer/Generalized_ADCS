"""Closed-form histories through the public simulator, independent of backend output."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from GenADCS import OnboardInputs
from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    WheelMomentumState,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import AngularRateGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope

# Some runs here end between recorded rows. The tf-grid warning itself is
# tested in tests/conformance/propagation/test_tf_record_grid_warning.py.
pytestmark = pytest.mark.filterwarnings("ignore:Solver tf = .* recording interval:UserWarning")

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("split", "rk4", "dop853")
RADIUS = 7_000_000.0
V_DIRECTION = np.array([0.0, 0.8, 0.6])
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _orbit(env):
    speed = np.sqrt(env.planetary_body.gravitational_parameter / RADIUS)
    return OrbitalState.from_cartesian(
        [RADIUS, 0.0, 0.0], V_DIRECTION * speed, julian_date=2451545.0
    )


def _solver(kind, dt, tf):
    if kind == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
            tf=tf,
            progress=False,
        )
    prop = (
        CoupledRK4Propagator(dt)
        if kind == "rk4"
        else CoupledDOP853Propagator(dt, rtol=1e-11, atol=1e-13)
    )
    return CoupledSolver(prop, tf=tf, progress=False)


def _close(actual, expected, atol):
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=atol, equal_nan=False)


def _check_attitude(quats, exact, atol):
    # Compare rotations, accepting either sign. Check the norm before SciPy
    # normalizes its input so that a scaled quaternion cannot pass unnoticed.
    assert quats.shape == (len(exact), 4)
    _close(np.linalg.norm(quats, axis=1), 1.0, 2e-12)
    observed = Rotation.from_quat(quats[:, [1, 2, 3, 0]])
    _close((observed * exact.inv()).magnitude(), 0.0, atol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", SOLVERS)
def test_inclined_orbit_with_torque_free_symmetric_top(backend, kind):
    """Simultaneous two-body translation, precession, and decimated recording."""
    env = Environment()
    a, c = 0.08, 0.12
    w0 = np.array([0.009, -0.012, 0.010])
    q0 = np.array([np.cos(0.3), np.sin(0.3), 0.0, 0.0])
    sat = Satellite(SatelliteGeometry(4.0, np.diag([a, a, c])))
    state = State(AttitudeState(q0, w0), _orbit(env))
    dt, tf, stride = 2.0, 601.25, 7
    rows = simulate(
        sat,
        env,
        DynamicsConfig(),
        state,
        _solver(kind, dt, tf),
        backend=backend,
        resultsformat=ResultsFormat(
            N=stride,
            satellite_position=True,
            satellite_velocity=True,
            satellite_attitude=True,
            satellite_rate=True,
        ),
    ).satellites["sat_000"]
    # A partial final step falls outside the recording grid and must be omitted.
    t = np.arange(0.0, tf, stride * dt)
    _close(rows.times_s, t, 1e-12)
    n = np.sqrt(env.planetary_body.gravitational_parameter / RADIUS**3)
    u, v = np.cos(n * t)[:, None], np.sin(n * t)[:, None]
    x = np.array([1.0, 0.0, 0.0])
    _close(rows.satellite_position, RADIUS * (u * x + v * V_DIRECTION), 1e-3)
    _close(rows.satellite_velocity, RADIUS * n * (-v * x + u * V_DIRECTION), 1e-6)

    # Euler's equations give w(t) = Rz(Omega*t) w0. In that rotating frame
    # the body-from-inertial DCM has the constant generator -(w0 + Omega*z).
    omega = (c / a - 1.0) * w0[2]
    precession = Rotation.from_rotvec((omega * t)[:, None] * np.array([0.0, 0.0, 1.0]))
    spin = Rotation.from_rotvec(-t[:, None] * (w0 + [0.0, 0.0, omega]))
    initial = Rotation.from_quat(q0[[1, 2, 3, 0]])
    _close(rows.satellite_rate, precession.apply(w0), 1e-10)
    _check_attitude(rows.satellite_attitude, precession * spin * initial, 3e-8)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", SOLVERS)
def test_sampled_rate_tracking_exchanges_wheel_momentum(backend, kind):
    """A principal-axis wheel tracks a rate command with a zero-order hold."""
    env = Environment()
    j, rotor = 0.10, 0.001
    bus = j - rotor
    dt, every, tf = 0.25, 4, 6.0
    period = every * dt
    start, goal, h0 = 0.03, -0.01, 0.0004
    kd = 0.4 * bus / period
    wheel = ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), rotor, 0.004, 0.01)
    mode = ADCSMode(
        "track",
        goal=AngularRateGoal([0.0, 0.0, goal]),
        controller=AttitudeController(feedback=QuaternionPD(kp=0.1, kd=kd)),
    )
    adcs = ADCSSubsystem(
        N=every,
        reaction_wheels=[wheel],
        state_machine=ADCSStateMachine(initial="track", modes=[mode]),
    )
    sat = Satellite(SatelliteGeometry(4.0, np.diag([0.08, 0.09, j])), adcs=adcs)
    state = State(
        AttitudeState(IDENTITY, [0.0, 0.0, start]),
        _orbit(env),
        WheelMomentumState(wheel_momentum=np.array([h0])),
    )
    rows = simulate(
        sat,
        env,
        DynamicsConfig(),
        state,
        _solver(kind, dt, tf),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            satellite_attitude=True,
            satellite_rate=True,
            satellite_wheel_momenta=True,
            reference_torque=True,
            commanded_wheel_torque=True,
        ),
        onboard_inputs=OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
    ).satellites["sat_000"]
    t = dt * np.arange(round(tf / dt) + 1)
    _close(rows.times_s, t, 1e-12)
    # e[k+1] = r e[k], with constant acceleration between updates. The
    # integral of the completed trapezoids is a finite geometric sum.
    k, s = np.divmod(t, period)
    r = 1.0 - kd * period / bus
    e = (start - goal) * r**k
    u = -kd * e
    w = goal + e + u * s / bus
    phase = (
        goal * t
        + (start - goal) * period * (1 + r) / 2 * (1 - r**k) / (1 - r)
        + e * s
        + u * s * s / (2 * bus)
    )
    z = np.array([0.0, 0.0, 1.0])
    _close(rows.reference_torque, u[:, None] * z, 2e-12)
    _close(rows.commanded_wheel_torque, u[:, None], 2e-12)
    _close(rows.satellite_rate, w[:, None] * z, 2e-11)
    _close(rows.satellite_wheel_momenta, (h0 + j * (start - w))[:, None], 2e-12)
    _check_attitude(
        rows.satellite_attitude, Rotation.from_rotvec(-phase[:, None] * z), 2e-10
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", SOLVERS)
def test_mounted_gyro_mekf_matches_batch_posterior(backend, kind):
    """A spherical body spins at constant rate. Reconstruct the rate posterior
    analytically from the prior and the prefix sum of the recorded observations.
    No filter routines or data from another backend enter the reference.
    """
    env = Environment()
    dt, tf = 0.25, 2.0
    w = np.array([0.03, -0.02, 0.01])
    prior = np.array([-0.01, 0.02, 0.0])
    p = np.diag([0.002, 0.004, 0.001])
    r = np.diag([0.0004, 0.0001, 0.0002])
    mount = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    q_mount = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2.0)
    gyro = Gyroscope(np.zeros(3), q_mount, IDENTITY, 10.0, r, np.zeros(3))
    p0 = np.eye(6) * 1e-3
    p0[3:, 3:] = p
    adcs = ADCSSubsystem(
        N=1,
        sensors=[gyro],
        estimator=AttitudeMEKF(IDENTITY, prior, p0, 0.0),
    )
    sat = Satellite(SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs=adcs)
    rows = simulate(
        sat,
        env,
        DynamicsConfig(),
        State(AttitudeState(IDENTITY, w), _orbit(env)),
        _solver(kind, dt, tf),
        backend=backend,
        seed=17,
        resultsformat=ResultsFormat(
            N=1,
            satellite_rate=True,
            gyroscope_clean=True,
            gyroscope_reading=True,
            estimated_rate=True,
            estimated_covariance=True,
        ),
    ).satellites["sat_000"]
    t = dt * np.arange(round(tf / dt) + 1)
    _close(rows.times_s, t, 1e-12)
    _close(rows.satellite_rate, np.tile(w, (len(t), 1)), 1e-13)
    _close(rows.gyroscope_clean.reshape(-1, 3), np.tile(mount @ w, (len(t), 1)), 1e-13)
    z = rows.gyroscope_reading.reshape(len(t), 3)
    assert np.isfinite(z).all() and np.ptp(z, axis=0).min() > 0.0
    info0 = np.linalg.inv(p)
    gain = mount.T @ np.linalg.inv(r)
    count = np.arange(1, len(t) + 1)[:, None, None]
    cov = np.linalg.inv(info0 + count * (gain @ mount))
    rhs = info0 @ prior + z.cumsum(axis=0) @ gain.T
    _close(rows.estimated_rate, np.einsum("nij,nj->ni", cov, rhs), 2e-11)
    _close(rows.estimated_covariance.reshape(-1, 6, 6)[:, 3:, 3:], cov, 2e-13)


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_satellite_circular_formation(backend):
    """Equal-radius satellites 100 m apart have an exactly rotating baseline."""
    env = Environment()
    n = np.sqrt(env.planetary_body.gravitational_parameter / RADIUS**3)
    offset = 2 * np.arcsin(100.0 / (2 * RADIUS))
    x = np.array([1.0, 0.0, 0.0])

    def member(angle, spin):
        u, v = np.cos(angle), np.sin(angle)
        orbit = OrbitalState.from_cartesian(
            RADIUS * (u * x + v * V_DIRECTION),
            n * RADIUS * (-v * x + u * V_DIRECTION),
            julian_date=2451545.0,
        )
        return State(AttitudeState(IDENTITY, [0.0, 0.0, spin]), orbit)

    result = simulate_constellation(
        Satellite(SatelliteGeometry(4.0, np.eye(3) * 0.1)),
        env,
        DynamicsConfig(),
        [member(-offset / 2, 0.004), member(offset / 2, -0.003)],
        CoupledSolver(CoupledRK4Propagator(2.0), tf=600.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            N=5,
            satellite_position=True,
            satellite_velocity=True,
            satellite_attitude=True,
        ),
    )
    t = np.arange(0.0, 601.0, 10.0)
    assert set(result.satellites) == {"sat_000", "sat_001"}
    a, b = result.satellites["sat_000"], result.satellites["sat_001"]
    for row, spin in ((a, 0.004), (b, -0.003)):
        _close(row.times_s, t, 1e-12)
        _check_attitude(
            row.satellite_attitude,
            Rotation.from_rotvec((-spin * t)[:, None] * np.array([0.0, 0.0, 1.0])),
            5e-10,
        )
    u, v = np.cos(n * t)[:, None], np.sin(n * t)[:, None]
    _close(
        b.satellite_position - a.satellite_position,
        100.0 * (-v * x + u * V_DIRECTION),
        2e-6,
    )
    _close(
        b.satellite_velocity - a.satellite_velocity,
        -100.0 * n * (u * x + v * V_DIRECTION),
        2e-9,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", SOLVERS)
def test_gyro_estimate_drives_the_next_wheel_impulse(backend, kind):
    """Close the loop with an intentionally wrong prior. Each axis of the rate filter
    with zero process noise weights the prior and all readings by precision.
    The wheel acts on this estimate while the physical rate changes.
    """
    dt, tf = 0.25, 2.0
    j, rotor, kd = 0.10, 0.001, 0.025
    start, prior, variance, noise = 0.03, -0.05, 1e-6, 4e-6
    z = np.array([0.0, 0.0, 1.0])
    env = Environment()
    mode = ADCSMode(
        "track",
        goal=AngularRateGoal(np.zeros(3)),
        controller=AttitudeController(feedback=QuaternionPD(kp=0.1, kd=[0.0, 0.0, kd])),
    )
    adcs = ADCSSubsystem(
        N=1,
        reaction_wheels=[ReactionWheel((0.0, 0.0, 0.0), tuple(z), rotor, 0.004, 0.01)],
        sensors=[
            Gyroscope(
                np.zeros(3), IDENTITY, IDENTITY, 10.0, noise * np.eye(3), np.zeros(3)
            )
        ],
        # Constant-rate prediction: the closed form below holds the rate fixed
        # between readings, whereas the dynamics model would follow the wheel.
        estimator=AttitudeMEKF(
            IDENTITY, prior * z, np.eye(6) * variance, 0.0, propagation="constant_rate"
        ),
        state_machine=ADCSStateMachine(initial="track", modes=[mode]),
    )
    sat = Satellite(SatelliteGeometry(4.0, np.diag([0.08, 0.09, j])), adcs=adcs)
    state = State(
        AttitudeState(IDENTITY, start * z),
        _orbit(env),
        WheelMomentumState(wheel_momentum=np.zeros(1)),
    )
    rows = simulate(
        sat,
        env,
        DynamicsConfig(),
        state,
        _solver(kind, dt, tf),
        backend=backend,
        resultsformat=ResultsFormat(
            satellite_rate=True,
            satellite_wheel_momenta=True,
            gyroscope_clean=True,
            gyroscope_reading=True,
            estimated_rate=True,
            commanded_wheel_torque=True,
        ),
        seed=17,
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    ).satellites["sat_000"]
    t = dt * np.arange(round(tf / dt) + 1)
    _close(rows.times_s, t, 1e-12)
    measured = rows.gyroscope_reading.reshape(len(t), 3)
    count = np.arange(1, len(t) + 1)[:, None]
    estimate = (prior * z / variance + measured.cumsum(axis=0) / noise) / (
        1 / variance + count / noise
    )
    # Truth feedback would brake at t=0. The posterior must first spin up.
    assert estimate[0, 2] < 0 < start
    # The gyro also estimates transverse rates. The z component of w x H
    # is (Jy - Jx) wx wy, since the wheel contributes only along z.
    u = -kd * estimate[:, 2] + (0.09 - 0.08) * estimate[:, 0] * estimate[:, 1]
    assert np.max(np.abs(u)) < 0.004
    w = start + dt * np.r_[0.0, u[:-1].cumsum()] / (j - rotor)
    _close(rows.estimated_rate, estimate, 1e-11)
    _close(rows.commanded_wheel_torque, u[:, None], 1e-12)
    _close(rows.satellite_rate, w[:, None] * z, 2e-11)
    _close(rows.gyroscope_clean.reshape(len(t), 3), w[:, None] * z, 2e-11)
    _close(rows.satellite_wheel_momenta, (j * (start - w))[:, None], 2e-12)
