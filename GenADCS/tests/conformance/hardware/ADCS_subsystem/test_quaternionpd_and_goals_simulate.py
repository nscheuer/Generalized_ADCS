"""``QuaternionPD``, ``AngularRateGoal`` and ``CoordinateGoal`` through ``simulate()``.

Every backend runs each case on the coupled RK4 propagator and on the split
solver. Expected values come from the documented law or a closed form, applied
to that run's own recorded state, so no backend is the reference for another.

* ``QuaternionPD`` (``tau = -Kp q_e - Kd w_e + w x H``): the recorded
  reference torque equals the law on the recorded attitude, rate and wheel
  momenta, with ``q_e`` the vector part of ``q_goal (x) q^-1`` taken the short
  way round, ``w_e = w - w_goal`` and ``H = J w + sum_i a_i h_i``.
  A goal without a rate means ``w_goal = 0``.
* ``AngularRateGoal``: the goal carries a rate and no attitude (recorded as
  NaN), so the attitude term vanishes and the law is
  ``tau = -Kd (w - w_goal) + w x H``. For a rate about one principal axis,
  with the wheel on that axis, the gyroscopic term is zero and the torque is
  held over each control period ``T``. The wheel motor reacts on the body
  without the wheel's own spin inertia, ``(J - J_w) dw/dt = tau``, so the rate
  error shrinks by exactly ``1 - kd T / (J - J_w)`` per period.
* ``CoordinateGoal``: body +Z points from the spacecraft to the WGS84
  coordinate and body +X lies in the plane of +Z and the velocity. The line of
  sight is checked against a target position from Skyfield (WGS84 geodetic to
  GCRS with UT1 = UTC and no polar motion, the model's documented
  simplifications), and the recorded goal rate against the rate at which the
  recorded goal attitude turns.
"""

from functools import lru_cache
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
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
    L2Allocator,
    Passthrough,
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    AngularRateGoal,
    CoordinateGoal,
    QuaternionGoal,
    VelocityGoal,
)

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "split")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
EPOCH_UTC_JD = 2_461_000.5
DT = 0.5
TF = 30.0
RADIUS = 6_900_000.0
INERTIA = np.diag((0.08, 0.06, 0.03))
WHEEL_AXES = np.eye(3)
WHEEL_INERTIA = 1e-5
# kd T / J = 0.25 on every axis, so the sampled loop is stable, and
# kp = kd^2 / (2 J) makes each axis critically damped at 0.25 rad/s.
KD = np.diag((0.04, 0.03, 0.015))
KP = np.diag((0.01, 0.0075, 0.00375))

INITIAL_ATTITUDE = np.array([np.cos(0.25), np.sin(0.25) * 0.6, 0.0, np.sin(0.25) * 0.8])
INITIAL_RATE = (0.02, -0.015, 0.01)
INITIAL_WHEEL_MOMENTA = (2e-3, -1e-3, 3e-3)
GOAL_ATTITUDE = np.array([np.cos(0.1), 0.0, np.sin(0.1), 0.0])
GOAL_RATE = np.array([0.004, -0.006, 0.008])

# Single-axis rate case: everything about body z.
AXIS_GAIN = 0.012
AXIS_RATE_GOAL = 0.05
AXIS_RATE_START = 0.01

# Kourou, 300 m above the ellipsoid: about 1,100 km from the spacecraft.
TARGET_LAT_DEG, TARGET_LON_DEG, TARGET_ALT_KM = 5.2, -52.8, 0.3
COORDINATE_TOLERANCE_RAD = 1e-5
COORDINATE_RATE_TOLERANCE = 2e-7  # rad/s
AXIS_RATE_TOLERANCE = 1e-12  # rad/s


def _solver(name: str) -> CoupledSolver | Solver:
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=TF,
            progress=False,
        )
    return CoupledSolver(CoupledRK4Propagator(DT), tf=TF, progress=False)


def _case(name: str) -> tuple[Any, Any, np.ndarray, tuple, tuple]:
    """Goal, feedback, initial attitude, rate and wheel momenta."""
    if name == "attitude":
        return (
            QuaternionGoal(tuple(GOAL_ATTITUDE)),
            QuaternionPD(kp=KP, kd=KD),
            INITIAL_ATTITUDE,
            INITIAL_RATE,
            INITIAL_WHEEL_MOMENTA,
        )
    if name == "rate":
        return (
            AngularRateGoal(tuple(GOAL_RATE)),
            QuaternionPD(kp=KP, kd=KD),
            INITIAL_ATTITUDE,
            INITIAL_RATE,
            INITIAL_WHEEL_MOMENTA,
        )
    if name == "axis_rate":
        return (
            AngularRateGoal((0.0, 0.0, AXIS_RATE_GOAL)),
            QuaternionPD(kp=0.02, kd=AXIS_GAIN),
            IDENTITY,
            (0.0, 0.0, AXIS_RATE_START),
            (0.0, 0.0, 0.0),
        )
    return (
        CoordinateGoal(TARGET_LAT_DEG, TARGET_LON_DEG, TARGET_ALT_KM),
        QuaternionPD(kp=KP, kd=KD),
        IDENTITY,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )


@lru_cache(maxsize=None)
def _run(case: str, solver_name: str, backend: str) -> dict[str, np.ndarray]:
    goal, feedback, attitude, rate, momenta = _case(case)
    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=tuple(axis),
            rotational_inertia=WHEEL_INERTIA,
            max_torque=1.0,  # never reached
            max_momentum=10.0,
        )
        for axis in WHEEL_AXES
    ]
    machine = ADCSStateMachine(
        initial="track",
        modes=[
            ADCSMode(
                "track",
                goal=goal,
                controller=AttitudeController(
                    feedback=feedback, feedforward=Passthrough(), allocator=L2Allocator()
                ),
            )
        ],
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=6.0, inertia=INERTIA, panels=[]),
        adcs=ADCSSubsystem(reaction_wheels=wheels, N=1, state_machine=machine),
    )
    environment = Environment(planetary_body=Earth())
    speed = np.sqrt(environment.planetary_body.gravitational_parameter / RADIUS)
    state = State(
        attitude=AttitudeState(orientation=attitude, rates=rate),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0),
            velocity=(0.0, speed * np.cos(1.0), speed * np.sin(1.0)),
            julian_date=EPOCH_UTC_JD,
        ),
        internal=WheelMomentumState(wheel_momentum=np.array(momenta)),
    )
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver_name),
        backend=backend,
        resultsformat=ResultsFormat(
            satellite_position=True,
            satellite_velocity=True,
            goal_attitude=True,
            goal_rate=True,
            reference_torque=True,
        ),
    ).satellites["sat_000"]
    fields = {name: np.asarray(value, dtype=np.float64) for name, value in result.fields.items()}
    fields["times_s"] = np.asarray(result.times_s, dtype=np.float64)
    return fields


def _error_vector(attitude: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Vector part of ``goal (x) attitude^-1`` (Hamilton, scalar first), short way."""
    gw, gv = goal[:, 0], goal[:, 1:]
    w, v = attitude[:, 0], -attitude[:, 1:]
    scalar = gw * w - np.sum(gv * v, axis=1)
    vector = gw[:, None] * v + w[:, None] * gv + np.cross(gv, v)
    return np.where(scalar[:, None] < 0.0, -vector, vector)


def _dcm(q: np.ndarray) -> np.ndarray:
    """Inertial-to-body matrices: the Hamilton rotation matrix of each quaternion."""
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=-1),
            np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=-1),
            np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=-1),
        ],
        axis=-2,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("case", ("attitude", "rate", "coordinate"))
def test_reference_torque_follows_the_quaternion_pd_law(
    case: str, solver_name: str, backend: str
) -> None:
    fields = _run(case, solver_name, backend)
    attitude, rate = fields["satellite_attitude"], fields["satellite_rate"]
    goal_rate = fields["goal_rate"]
    if case == "rate":
        # No attitude target: the attitude term is absent.
        assert np.all(np.isnan(fields["goal_attitude"]))
        error = np.zeros_like(rate)
    else:
        error = _error_vector(attitude, fields["goal_attitude"])
    if case == "attitude":
        # No rate target: the rate term damps the full body rate. Python
        # records the missing rate as NaN, C++ and Rust as zero.
        assert np.all(np.isnan(goal_rate)) or np.all(goal_rate == 0.0)
        goal_rate = np.zeros_like(rate)
    momentum = rate @ INERTIA.T + fields["satellite_wheel_momenta"] @ WHEEL_AXES
    expected = -error @ KP.T - (rate - goal_rate) @ KD.T + np.cross(rate, momentum)
    torque = fields["reference_torque"]
    assert torque.shape == (int(round(TF / DT)) + 1, 3)
    # The law is far above the tolerance on every axis, and so is the
    # gyroscopic term where the body turns with momentum in the wheels.
    assert np.abs(expected).max(axis=0).min() > 1e-5
    if case != "coordinate":
        assert np.abs(np.cross(rate, momentum)).max() > 1e-5
    # Same arithmetic on the same recorded numbers: worst seen 9e-19 N m.
    np.testing.assert_allclose(torque, expected, rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
def test_quaternion_goal_is_passed_through_and_approached(
    solver_name: str, backend: str
) -> None:
    fields = _run("attitude", solver_name, backend)
    rows = len(fields["times_s"])
    np.testing.assert_allclose(
        fields["goal_attitude"], np.tile(GOAL_ATTITUDE, (rows, 1)), atol=1e-15
    )
    error = np.linalg.norm(
        _error_vector(fields["satellite_attitude"], fields["goal_attitude"]), axis=1
    )
    # sin(half angle) starts near 0.3. A critically damped axis at 0.25 rad/s
    # is left with (1 + 7.5) exp(-7.5) = 0.5% of its error after 30 s.
    assert error[0] > 0.25
    assert error[-1] < 0.05 * error[0]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
def test_angular_rate_goal_carries_a_rate_and_no_attitude(
    solver_name: str, backend: str
) -> None:
    fields = _run("rate", solver_name, backend)
    rows = len(fields["times_s"])
    np.testing.assert_allclose(fields["goal_rate"], np.tile(GOAL_RATE, (rows, 1)), atol=1e-15)
    assert np.all(np.isnan(fields["goal_attitude"]))
    # The rate error shrinks by about 1 - kd T / J = 0.75 per step, so the
    # start is forgotten after 60 steps. What is left is the gyroscopic term
    # held over each step while w x H turns with the body: about
    # |w x H| |w| T / (2 kd) = 2e-6 rad/s. Worst seen 1.4e-6 rad/s.
    np.testing.assert_allclose(fields["satellite_rate"][-1], GOAL_RATE, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
def test_single_axis_rate_error_shrinks_by_the_closed_form_factor(
    solver_name: str, backend: str
) -> None:
    fields = _run("axis_rate", solver_name, backend)
    rate = fields["satellite_rate"]
    np.testing.assert_allclose(rate[:, :2], 0.0, atol=1e-15)
    # (J_z - J_w) dw/dt = -kd (w_k - w_goal), held for T.
    factor = 1.0 - AXIS_GAIN * DT / (INERTIA[2, 2] - WHEEL_INERTIA)
    steps = np.arange(len(rate))
    expected = AXIS_RATE_GOAL + (AXIS_RATE_START - AXIS_RATE_GOAL) * factor**steps
    np.testing.assert_allclose(rate[:, 2], expected, rtol=0.0, atol=AXIS_RATE_TOLERANCE)
    assert abs(rate[-1, 2] - AXIS_RATE_GOAL) < 1e-6


def _target_inertial(times_s: np.ndarray) -> np.ndarray:
    """Target position in GCRS [m] from Skyfield, with UT1 = UTC."""
    api = pytest.importorskip("skyfield.api")
    timescale = api.load.timescale(builtin=True)
    target = api.wgs84.latlon(
        TARGET_LAT_DEG, TARGET_LON_DEG, elevation_m=1e3 * TARGET_ALT_KM
    )
    time = timescale.ut1_jd(EPOCH_UTC_JD + times_s / 86400.0)
    return target.at(time).position.m.T


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
def test_coordinate_goal_points_body_z_at_the_target(solver_name: str, backend: str) -> None:
    fields = _run("coordinate", solver_name, backend)
    position, velocity = fields["satellite_position"], fields["satellite_velocity"]
    frames = _dcm(fields["goal_attitude"])
    x_axis, z_axis = frames[:, 0, :], frames[:, 2, :]

    line_of_sight = _target_inertial(fields["times_s"]) - position
    line_of_sight /= np.linalg.norm(line_of_sight, axis=1, keepdims=True)
    angle = np.linalg.norm(np.cross(z_axis, line_of_sight), axis=1)
    assert np.all(np.sum(z_axis * line_of_sight, axis=1) > 0.0)
    # The target is 1,100 km away, so 1e-5 rad is 11 m at the target, or 0.4
    # arcsec of Earth orientation. Worst seen 3.0e-6 rad: the model's
    # ECEF-to-inertial rotation and Skyfield's differ by about that much.
    assert angle.max() < COORDINATE_TOLERANCE_RAD

    # Roll: +X is the velocity with its +Z part removed.
    along = velocity - np.sum(velocity * z_axis, axis=1, keepdims=True) * z_axis
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    np.testing.assert_allclose(x_axis, along, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
def test_coordinate_goal_rate_is_the_turn_rate_of_the_goal_frame(
    solver_name: str, backend: str
) -> None:
    fields = _run("coordinate", solver_name, backend)
    frames = _dcm(fields["goal_attitude"])
    # Body-frame rate from a central difference of the recorded frames:
    # dC/dt = -[w]x C for a body-from-inertial matrix C.
    derivative = (frames[2:] - frames[:-2]) / (2.0 * DT)
    skew = -derivative @ np.transpose(frames[1:-1], (0, 2, 1))
    turn_rate = 0.5 * np.stack(
        [
            skew[:, 2, 1] - skew[:, 1, 2],
            skew[:, 0, 2] - skew[:, 2, 0],
            skew[:, 1, 0] - skew[:, 0, 1],
        ],
        axis=1,
    )
    recorded = fields["goal_rate"][1:-1]
    assert np.linalg.norm(recorded, axis=1).min() > 4e-3  # rad/s
    # The limit is the 1 s central difference used here (and the 2 s one in
    # the model) on a rate that changes over minutes. Worst seen 5.3e-8 rad/s.
    np.testing.assert_allclose(recorded, turn_rate, rtol=0.0, atol=COORDINATE_RATE_TOLERANCE)


# Python's constellation recorder does not expose goal_rate yet.
@pytest.mark.parametrize(
    ("backend", "path"),
    [(b, s) for b in BACKENDS for s in SOLVERS] + [("C", "constellation"), ("Rust", "constellation")],
)
def test_velocity_goal_uses_configured_mu(backend: str, path: str) -> None:
    # For transverse motion, the velocity direction turns at |a| / |v|.
    mu, speed = 2.0e14, 6_000.0
    environment = Environment()
    environment.planetary_body.gravitational_parameter = mu
    machine = ADCSStateMachine(
        initial="track", modes=[ADCSMode("track", goal=VelocityGoal())]
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=6.0, inertia=INERTIA),
        adcs=ADCSSubsystem(N=1, state_machine=machine),
    )
    state = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(RADIUS, 0.0, 0.0), velocity=(0.0, speed, 0.0), julian_date=EPOCH_UTC_JD
        ),
    )
    fmt = ResultsFormat(goal_rate=True)
    if path == "constellation":
        result = simulate_constellation(
            [satellite], environment, DynamicsConfig(), [state], _solver("rk4"),
            backend=backend, resultsformat=fmt,
        )
    else:
        result = simulate(
            satellite, environment, DynamicsConfig(), state, _solver(path),
            backend=backend, resultsformat=fmt,
        )
    rate = result.satellites["sat_000"].fields["goal_rate"][0]
    assert np.linalg.norm(rate) == pytest.approx(mu / RADIUS**2 / speed, rel=1e-10, abs=0.0)
