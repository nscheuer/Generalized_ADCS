"""``QuaternionPD``, ``AngularRateGoal`` and ``CoordinateGoal`` through ``simulate()``.

Every backend runs each case on the coupled RK4 propagator and on the split
solver. Expected values come from the documented law or a closed form, applied
to that run's own recorded state, so no backend is the reference for another.

* ``QuaternionPD`` (``tau = -Kp q_e - Kd w_e + w x H``): the recorded
  reference torque equals the law on the recorded attitude, rate and wheel
  momenta, with ``q_e`` the vector part of ``q_goal (x) q^-1`` taken the short
  way round, ``w_e = w - w_goal`` and ``H = J w + sum_i a_i h_i``.
  ``QuaternionGoal`` without a rate defaults to ``w_goal = 0``.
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

from functools import cache
from typing import Any

import numpy as np
import pytest

from GenADCS import OnboardInputs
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
from GenADCS.tests.conformance._oracles import import_oracle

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
        CoordinateGoal(TARGET_LAT_DEG, TARGET_LON_DEG, TARGET_ALT_KM, constrain_roll=True),
        QuaternionPD(kp=KP, kd=KD),
        IDENTITY,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    )


@cache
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
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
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
        # QuaternionGoal defaults to an explicit zero body rate.
        np.testing.assert_array_equal(goal_rate, np.zeros_like(rate))
    momentum = rate @ INERTIA.T + fields["satellite_wheel_momenta"] @ WHEEL_AXES
    expected = -error @ KP.T - (rate - goal_rate) @ KD.T + np.cross(rate, momentum)
    torque = fields["reference_torque"]
    assert torque.shape == (round(TF / DT) + 1, 3)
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


# Kourou in GCRS, 5.2° N, 52.8° W, 300 m above WGS84. Skyfield 1.55
# at UTC JD 2461000.5 + t/86400 with UT1 = UTC and no polar motion.
# Keep every 0.5 s sample so CI tests the full pass without Skyfield.
TARGET_TIMES_S = np.arange(0.0, 30.5, 0.5)
TARGET_GCRS_M = np.array(
    [
        (6304836.418, 787117.635, 558318.794),
        (6304807.715, 787347.468, 558318.858),
        (6304779.006, 787577.282, 558318.923),
        (6304750.286, 787807.113, 558318.988),
        (6304721.560, 788036.925, 558319.052),
        (6304692.823, 788266.754, 558319.117),
        (6304664.080, 788496.564, 558319.182),
        (6304635.327, 788726.391, 558319.247),
        (6304606.565, 788956.217, 558319.311),
        (6304577.797, 789186.024, 558319.376),
        (6304549.019, 789415.848, 558319.441),
        (6304520.234, 789645.652, 558319.506),
        (6304491.439, 789875.474, 558319.571),
        (6304462.637, 790105.276, 558319.636),
        (6304433.825, 790335.096, 558319.700),
        (6304405.005, 790564.915, 558319.765),
        (6304376.178, 790794.714, 558319.830),
        (6304347.341, 791024.530, 558319.895),
        (6304318.498, 791254.327, 558319.960),
        (6304289.644, 791484.142, 558320.025),
        (6304260.783, 791713.937, 558320.090),
        (6304231.913, 791943.749, 558320.155),
        (6304203.036, 792173.542, 558320.221),
        (6304174.148, 792403.352, 558320.286),
        (6304145.252, 792633.162, 558320.351),
        (6304116.351, 792862.951, 558320.416),
        (6304087.438, 793092.758, 558320.481),
        (6304058.519, 793322.546, 558320.546),
        (6304029.590, 793552.351, 558320.611),
        (6304000.654, 793782.136, 558320.677),
        (6303971.708, 794011.939, 558320.742),
        (6303942.754, 794241.741, 558320.807),
        (6303913.793, 794471.524, 558320.873),
        (6303884.822, 794701.323, 558320.938),
        (6303855.844, 794931.103, 558321.003),
        (6303826.856, 795160.901, 558321.069),
        (6303797.862, 795390.679, 558321.134),
        (6303768.857, 795620.475, 558321.199),
        (6303739.844, 795850.269, 558321.265),
        (6303710.825, 796080.044, 558321.330),
        (6303681.795, 796309.836, 558321.396),
        (6303652.759, 796539.609, 558321.461),
        (6303623.712, 796769.399, 558321.527),
        (6303594.659, 796999.170, 558321.592),
        (6303565.596, 797228.958, 558321.658),
        (6303536.524, 797458.745, 558321.723),
        (6303507.446, 797688.513, 558321.789),
        (6303478.358, 797918.298, 558321.854),
        (6303449.263, 798148.063, 558321.920),
        (6303420.158, 798377.846, 558321.986),
        (6303391.046, 798607.609, 558322.051),
        (6303361.924, 798837.390, 558322.117),
        (6303332.794, 799067.169, 558322.183),
        (6303303.657, 799296.929, 558322.249),
        (6303274.510, 799526.707, 558322.314),
        (6303245.356, 799756.465, 558322.380),
        (6303216.192, 799986.240, 558322.446),
        (6303187.022, 800215.996, 558322.512),
        (6303157.842, 800445.769, 558322.578),
        (6303128.655, 800675.523, 558322.643),
        (6303099.457, 800905.294, 558322.709),
    ]
)


def test_target_table_matches_skyfield() -> None:
    """Regenerate the independent target positions when Skyfield is installed."""
    api = import_oracle("skyfield.api")
    timescale = api.load.timescale(builtin=True)
    target = api.wgs84.latlon(
        TARGET_LAT_DEG, TARGET_LON_DEG, elevation_m=1e3 * TARGET_ALT_KM
    )
    time = timescale.ut1_jd(EPOCH_UTC_JD + TARGET_TIMES_S / 86400.0)
    np.testing.assert_allclose(target.at(time).position.m.T, TARGET_GCRS_M, rtol=0.0, atol=2e-3)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
def test_coordinate_goal_points_body_z_at_the_target(solver_name: str, backend: str) -> None:
    fields = _run("coordinate", solver_name, backend)
    position, velocity = fields["satellite_position"], fields["satellite_velocity"]
    frames = _dcm(fields["goal_attitude"])
    x_axis, z_axis = frames[:, 0, :], frames[:, 2, :]

    np.testing.assert_allclose(fields["times_s"], TARGET_TIMES_S, rtol=0.0, atol=1e-9)
    line_of_sight = TARGET_GCRS_M - position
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
            [satellite],
            environment,
            DynamicsConfig(),
            [state],
            _solver("rk4"),
            backend=backend,
            resultsformat=fmt,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
            ),
        )
    else:
        result = simulate(
            satellite,
            environment,
            DynamicsConfig(),
            state,
            _solver(path),
            backend=backend,
            resultsformat=fmt,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
            ),
        )
    rate = result.satellites["sat_000"].fields["goal_rate"][0]
    assert np.linalg.norm(rate) == pytest.approx(mu / RADIUS**2 / speed, rel=1e-10, abs=0.0)
