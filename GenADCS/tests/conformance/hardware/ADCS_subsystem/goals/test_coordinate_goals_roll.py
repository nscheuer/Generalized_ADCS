"""``constrain_roll`` of ``CoordinateGoal`` and ``CoordinateFMCGoal``.

Every expected value comes from ``_fmc_geometry`` (a closed-form circular
orbit over a uniformly rotating WGS84 Earth) and from rotations written out
there, never from a goal or from another backend.

- Roll free: the attitude is the shortest-arc rotation of the current one that
  puts the boresight on the line of sight ``z``, and the rate is
  ``z x dz/dt`` in body axes, with ``dz/dt`` from a finite difference of the
  closed-form line of sight.
- Roll fixed: body +X lies along the velocity projected normal to ``z``, and
  the rate is the finite difference of that closed-form frame.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ReactionWheel,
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
    L2Allocator,
    Passthrough,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    CoordinateFMCGoal,
    CoordinateGoal,
)

from . import _fmc_geometry as geo

RUNTIME = SimpleNamespace(mu=geo.MU)
LEVEL = 5.0
STEP = 0.1
# The goal rates are analytic (issue #882). The expected rates difference the
# closed-form frames over +-0.1 s, which is good to about 1.3e-8 rad/s here.
RATE_TOLERANCE = 5e-8
POINTING_TOLERANCE = 1e-6
BORESIGHTS = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.3, -0.4, -0.5))
# An attitude and body rate that line up with nothing else in the problem.
CURRENT_Q = geo.unit(np.array([0.5, -0.3, 0.7, 0.2]))
CURRENT_RATE = np.array([0.01, -0.02, 0.03])


def _state(t, q=CURRENT_Q):
    position, velocity = geo.circular_orbit(t)
    return np.concatenate((q, CURRENT_RATE, position, velocity))


def _evaluate(goal, t):
    q, rate = goal.reference(_state(t), geo.EPOCH_JD + t / 86400.0, RUNTIME)
    return geo.dcm_of_quaternion(np.asarray(q, dtype=float)), np.asarray(rate, dtype=float)


def _off_track_target(e0):
    """A ground point 1.5 deg of latitude and 2 deg of longitude off the t = 0 sub-point."""
    lat, lon = geo.geodetic_of_surface_point(geo.sub_point(0.0, e0))
    lat, lon = lat + 1.5, lon + 2.0
    return lat, lon, geo.geodetic_to_earth_fixed(lat, lon)


def _stare(e0, target):
    """Closed-form inertial direction from the satellite to a ground point."""
    return lambda t: geo.unit(geo.earth_fixed_to_inertial(t, e0) @ target - geo.circular_orbit(t)[0])


def _nadir(t):
    return -geo.unit(geo.circular_orbit(t)[0])


def _shortest_arc(dcm_now, z, boresight):
    """Rotate the current attitude by the smallest angle that puts ``boresight`` on ``z``."""
    turn = np.column_stack(
        [geo.rotate(axis, geo.unit(dcm_now @ z), boresight) for axis in np.eye(3)]
    )
    return turn @ dcm_now


def _assert_free_roll(goal, t, line_of_sight, boresight=(0.0, 0.0, 1.0)):
    boresight = geo.unit(np.asarray(boresight, dtype=float))
    z = line_of_sight(t)
    z_dot = (line_of_sight(t + STEP) - line_of_sight(t - STEP)) / (2.0 * STEP)
    dcm, rate = _evaluate(goal, t)
    assert np.linalg.norm(dcm.T @ boresight - z) < POINTING_TOLERANCE
    expected = _shortest_arc(geo.dcm_of_quaternion(CURRENT_Q), z, boresight)
    # The small line-of-sight difference is magnified in roll near a half turn.
    assert geo.rotation_angle(dcm, expected) < 10.0 * POINTING_TOLERANCE
    assert abs(rate @ boresight) < 1e-15
    np.testing.assert_allclose(
        rate, expected @ np.cross(z, z_dot), rtol=0.0, atol=RATE_TOLERANCE
    )
    assert np.linalg.norm(rate) > 1e-3


def _assert_fixed_roll(goal, t, line_of_sight):
    def frame(time):
        return geo.pointing_dcm(*geo.circular_orbit(time), line_of_sight(time))

    dcm, rate = _evaluate(goal, t)
    assert geo.rotation_angle(dcm, frame(t)) < POINTING_TOLERANCE
    expected = geo.body_rate_from_dcms(frame(t - STEP), frame(t), frame(t + STEP), STEP)
    np.testing.assert_allclose(rate, expected, rtol=0.0, atol=RATE_TOLERANCE)
    return rate


@pytest.mark.parametrize("boresight", BORESIGHTS)
def test_coordinate_goal_free_roll(goals_api, earth_orientation, boresight) -> None:
    lat, lon, target = _off_track_target(earth_orientation)
    goal = goals_api.CoordinateGoal(lat, lon, 0.0, boresight, constrain_roll=False)
    for t in (-120.0, -30.0, 0.0, 45.0):
        _assert_free_roll(goal, t, _stare(earth_orientation, target), boresight)


def test_coordinate_goal_fixed_roll(goals_api, earth_orientation) -> None:
    lat, lon, target = _off_track_target(earth_orientation)
    goal = goals_api.CoordinateGoal(lat, lon, 0.0, constrain_roll=True)
    for t in (-120.0, -30.0, 0.0, 45.0):
        rate = _assert_fixed_roll(goal, t, _stare(earth_orientation, target))
        # The frame rolls about the line of sight: free roll drops this part.
        assert abs(rate[2]) > 1e-5


@pytest.mark.parametrize("level", (1.0, LEVEL))
@pytest.mark.parametrize("constrain_roll", (False, True))
def test_fmc_goal_in_and_out_of_the_pass(
    goals_api, earth_orientation, level, constrain_roll
) -> None:
    lat, lon, target = _off_track_target(earth_orientation)
    closest = geo.closest_approach_time(target, earth_orientation)
    goal = goals_api.CoordinateFMCGoal(lat, lon, 0.0, level, constrain_roll=constrain_roll)
    check = _assert_free_roll if not constrain_roll else _assert_fixed_roll

    def footprint_tracking(t):
        return geo.line_of_sight(t, level, target, closest, earth_orientation)

    for t in (closest - 30.0, closest, closest + 25.0):
        # The off-track target keeps the aim point away from nadir.
        assert geo.off_nadir_deg(geo.circular_orbit(t)[0], footprint_tracking(t)) > 5.0
        check(goal, t, footprint_tracking)
    # The target is below the horizon: nadir pointing with the nadir rate.
    check(goal, closest + 1500.0, _nadir)


def test_velocity_along_the_line_of_sight(goals_api, earth_orientation) -> None:
    """Vertical motion over the target leaves no velocity to fix roll with.

    The radial fallback is parallel as well, so the fixed-roll frame does not
    exist. The free-roll reference needs neither.
    """
    down_target = earth_orientation @ geo.geodetic_to_earth_fixed(0.0, 30.0)
    up = geo.unit(down_target)
    position, velocity = 1.1 * down_target, 10.0 * up
    state = np.concatenate((CURRENT_Q, CURRENT_RATE, position, velocity))
    with pytest.raises(ValueError, match="degenerate"):
        goals_api.CoordinateGoal(0.0, 30.0, constrain_roll=True).reference(
            state, geo.EPOCH_JD, RUNTIME
        )
    q, rate = goals_api.CoordinateGoal(0.0, 30.0, constrain_roll=False).reference(
        state, geo.EPOCH_JD, RUNTIME
    )
    dcm = geo.dcm_of_quaternion(np.asarray(q, dtype=float))
    assert np.linalg.norm(dcm[2] + up) < POINTING_TOLERANCE
    # Only the target moves across the line of sight, with the Earth's rotation.
    target_velocity = (
        geo.earth_fixed_to_inertial(STEP, earth_orientation)
        - geo.earth_fixed_to_inertial(-STEP, earth_orientation)
    ) @ geo.geodetic_to_earth_fixed(0.0, 30.0) / (2.0 * STEP)
    distance = np.linalg.norm(position - down_target)
    expected = dcm @ np.cross(-up, target_velocity / distance)
    np.testing.assert_allclose(rate, expected, rtol=0.0, atol=1e-7)
    assert np.linalg.norm(expected) > 5e-4


@pytest.mark.parametrize("name", ("CoordinateGoal", "CoordinateFMCGoal"))
@pytest.mark.parametrize("value", (1, 0.0, "yes", None, np.bool_(True)))
def test_constrain_roll_must_be_a_bool(goals_api, name, value) -> None:
    with pytest.raises(TypeError, match="constrain_roll must be a bool"):
        getattr(goals_api, name)(10.0, 20.0, constrain_roll=value)


def test_constrain_roll_is_the_last_argument(goals_api) -> None:
    for flag in (False, True):
        goal = goals_api.CoordinateGoal(10.0, 20.0, 0.3, (1.0, 0.0, 0.0), flag)
        assert goal.constrain_roll is flag
        goal = goals_api.CoordinateFMCGoal(10.0, 20.0, 0.3, 2.0, 30.0, flag)
        assert goal.constrain_roll is flag


def test_defaults(goals_api) -> None:
    """The only test that depends on the defaults of ``constrain_roll``."""
    assert goals_api.CoordinateGoal(10.0, 20.0).constrain_roll is False
    assert goals_api.CoordinateFMCGoal(10.0, 20.0).constrain_roll is True


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_free_roll_through_the_state_machine(backend, earth_orientation) -> None:
    """One closed-loop run: a free-roll stare, then free-roll forward-motion compensation."""
    e0 = earth_orientation
    lat, lon, target = _off_track_target(e0)
    closest = geo.closest_approach_time(target, e0)
    dt, switch, tf = 0.5, 40.0, 70.0
    inertia = np.diag((0.08, 0.06, 0.03))
    controller = AttitudeController(
        # Critically damped at 0.25 rad/s on every axis.
        feedback=QuaternionPD(
            kp=np.diag((0.01, 0.0075, 0.00375)), kd=np.diag((0.04, 0.03, 0.015))
        ),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    goals = (
        CoordinateGoal(lat, lon, 0.0, constrain_roll=False),
        CoordinateFMCGoal(lat, lon, 0.0, LEVEL, constrain_roll=False),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=[
            ReactionWheel((0.0, 0.0, 0.0), tuple(axis), 1e-5, 1.0, 10.0) for axis in np.eye(3)
        ],
        N=1,
        state_machine=ADCSStateMachine(
            initial="stare",
            modes=[
                ADCSMode("stare", goal=goals[0], controller=controller),
                ADCSMode("image", goal=goals[1], controller=controller),
            ],
            timeline=[(switch, "image")],
        ),
    )
    position, velocity = geo.circular_orbit(0.0)
    result = simulate(
        Satellite(SatelliteGeometry(mass=6.0, inertia=inertia, panels=[]), adcs),
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        State(
            attitude=AttitudeState(orientation=CURRENT_Q, rates=tuple(CURRENT_RATE)),
            orbit=OrbitalState.from_cartesian(
                position=tuple(position), velocity=tuple(velocity), julian_date=geo.EPOCH_JD
            ),
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        ),
        CoupledSolver(CoupledRK4Propagator(dt), tf=tf, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            satellite_position=True,
            satellite_velocity=True,
            goal_attitude=True,
            goal_rate=True,
        ),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]

    stare = _stare(e0, target)

    def image(t):
        return geo.line_of_sight(t, LEVEL, target, closest, e0)

    times = np.asarray(result.times_s, dtype=float)
    errors = []
    for t, q, q_goal, goal_rate in zip(
        times, result.satellite_attitude, result.goal_attitude, result.goal_rate
    ):
        line_of_sight = stare if t < switch - 1e-9 else image
        z = line_of_sight(t)
        now = geo.dcm_of_quaternion(np.asarray(q, dtype=float))
        goal = geo.dcm_of_quaternion(np.asarray(q_goal, dtype=float))
        # The simulated orbit uses the model's own GM (3e-9 relative difference).
        assert np.linalg.norm(goal[2] - z) < 2e-6
        assert geo.rotation_angle(goal, _shortest_arc(now, z, np.eye(3)[2])) < 2e-5
        assert abs(goal_rate[2]) < 1e-15
        z_dot = (line_of_sight(t + STEP) - line_of_sight(t - STEP)) / (2.0 * STEP)
        np.testing.assert_allclose(goal_rate, goal @ np.cross(z, z_dot), rtol=0.0, atol=5e-6)
        errors.append(np.arcsin(np.linalg.norm(np.cross(now[2], z))))
    errors = np.asarray(errors)
    assert errors[0] > 0.3
    # Settled on the target before the switch and on the aim point at the end.
    before = int(np.searchsorted(times, switch - 1e-9)) - 1
    assert errors[before] < 2e-3 and errors[-1] < 2e-3
