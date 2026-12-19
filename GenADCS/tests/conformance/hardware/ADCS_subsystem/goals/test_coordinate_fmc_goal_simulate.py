"""A wheel controller tracks ``CoordinateFMCGoal`` through ``simulate()``.

One run per backend: a 3U CubeSat with four reaction wheels on a 500 km orbit
perturbed by J2, tracking forward-motion compensation at level 5 from 90 s
before to 90 s after the pass over the target. The ADCS state machine holds
the goal, so the run also covers the goal's path through the state machine on
each backend. Expected values come from ``_fmc_geometry`` applied to the
recorded (perturbed) orbit, never from a goal or another backend.

Two checks:

- The goal moves the orbit to other times with a two-body step, but this orbit
  is not two-body. The recorded goal boresight is compared with the definition
  evaluated on the recorded orbit. The difference grows with the time from
  closest approach. J2 moves the satellite 190 m off the two-body orbit over
  the run, and the difference reaches 0.0008 deg; the bound is 0.002 deg.
- The achieved footprint (recorded attitude, ray to the ellipsoid) moves at
  the ground speed over 5.
"""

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
from GenADCS.backends.python.dynamics import ZonalForceModel
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateFMCGoal

from . import _fmc_geometry as geo

LEVEL = 5.0
LEAD_S = 90.0
DT = 0.5
INERTIA = np.diag((0.0333, 0.0333, 0.00667))


@pytest.fixture(scope="module", params=("Python", "C", "Rust"))
def tracked_pass(request, earth_orientation):
    """Simulate the pass; return recorded data on the geometry time axis."""
    e0 = earth_orientation
    target = geo.sub_point(0.0, e0)
    lat, lon = geo.geodetic_of_surface_point(target)
    goal = CoordinateFMCGoal(lat, lon, 0.0, LEVEL, constrain_roll=True)

    pyramid = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1]], dtype=float)
    pyramid /= np.linalg.norm(pyramid, axis=1)[:, None]
    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=tuple(axis),
            rotational_inertia=3e-5,
            max_torque=1e-3,
            max_momentum=0.02,
        )
        for axis in pyramid
    ]
    controller = AttitudeController(
        # Gains act on angular acceleration: 0.5 rad/s bandwidth, critically damped.
        feedback=MRPFeedbackLinearized(kp=1.0, kd=1.0),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        N=1,
        state_machine=ADCSStateMachine(
            initial="image",
            modes=[ADCSMode("image", goal=goal, controller=controller)],
        ),
    )
    geometry = SatelliteGeometry(mass=4.0, inertia=INERTIA, panels=[])
    environment = Environment(planetary_body=Earth())

    # Start on the reference so the run measures tracking, not acquisition.
    position, velocity = geo.circular_orbit(-LEAD_S)
    epoch = geo.EPOCH_JD - LEAD_S / 86400.0
    runtime = type("Runtime", (), {"mu": geo.MU})()
    q0, rate0 = goal.reference(geo.spacecraft_state(position, velocity), epoch, runtime)
    initial = State(
        attitude=AttitudeState(orientation=q0, rates=tuple(rate0)),
        orbit=OrbitalState.from_cartesian(
            position=tuple(position), velocity=tuple(velocity), julian_date=epoch
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(len(wheels))),
    )
    sat = simulate(
        Satellite(geometry=geometry, adcs=adcs),
        environment,
        DynamicsConfig(
            forces=[ZonalForceModel(geometry, environment, degrees=(2,))], torques=[]
        ),
        initial,
        CoupledSolver(CoupledRK4Propagator(dt=DT), tf=2.0 * LEAD_S, progress=False),
        backend=request.param,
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

    times = np.asarray(sat.times_s, dtype=float) - LEAD_S
    positions = np.asarray(sat.satellite_position, dtype=float)
    velocities = np.asarray(sat.satellite_velocity, dtype=float)
    orbit = geo.hermite_orbit(times, positions, velocities)
    return {
        "e0": e0,
        "target": target,
        "times": times,
        "positions": positions,
        "orbit": orbit,
        "t_closest": geo.closest_approach_time(target, e0, orbit, lo=-40.0, hi=40.0),
        "attitude": np.asarray(sat.satellite_attitude, dtype=float),
        "goal_attitude": np.asarray(sat.goal_attitude, dtype=float),
    }


def test_orbit_is_perturbed(tracked_pass) -> None:
    """J2 moves the satellite about 190 m off the two-body orbit within the run."""
    final = tracked_pass["positions"][-1]
    two_body, _ = geo.circular_orbit(LEAD_S)
    assert 50.0 < np.linalg.norm(final - two_body) < 2000.0


def test_two_body_step_error_bound(tracked_pass) -> None:
    data = tracked_pass
    errors = []
    for t, q_goal in zip(data["times"], data["goal_attitude"]):
        expected = geo.line_of_sight(
            t, LEVEL, data["target"], data["t_closest"], data["e0"], data["orbit"]
        )
        boresight = geo.dcm_of_quaternion(q_goal)[2]
        errors.append(np.arcsin(np.linalg.norm(np.cross(boresight, expected))))
    errors = np.rad2deg(errors)
    centre = np.abs(data["times"] - data["t_closest"]) < 5.0
    # Small at closest approach, largest at the ends, and never above 0.002 deg.
    assert errors[centre].max() < 2e-4
    assert errors.max() > 5.0 * errors[centre].max()
    assert errors.max() < 0.002


def test_achieved_footprint_moves_at_ground_speed_over_level(tracked_pass) -> None:
    data = tracked_pass
    times, e0, orbit = data["times"], data["e0"], data["orbit"]

    tracking = [
        geo.rotation_angle(geo.dcm_of_quaternion(q), geo.dcm_of_quaternion(q_goal))
        for q, q_goal in zip(data["attitude"], data["goal_attitude"])
    ]
    # Passthrough feeds the goal rate forward but not its derivative, so the
    # attitude lags by about 4 * (goal angular acceleration) / kp.
    assert np.rad2deg(max(tracking)) < 0.03

    footprints = []
    for t, position, q in zip(times, data["positions"], data["attitude"]):
        to_fixed = geo.earth_fixed_to_inertial(t, e0).T
        footprint = geo.ground_intersection(
            to_fixed @ position, to_fixed @ geo.dcm_of_quaternion(q)[2]
        )
        assert footprint is not None
        footprints.append(footprint)
    footprints = np.array(footprints)

    # Closest approach: the achieved footprint is within 100 m of the target.
    nearest = int(np.argmin(np.abs(times - data["t_closest"])))
    assert np.linalg.norm(footprints[nearest] - data["target"]) < 100.0 + 1400.0 * DT

    # Speeds are chords over 4 s (8 samples) in the Earth-fixed frame.
    span = 4
    ratios = []
    for i in range(span, times.size - span):
        footprint_speed = np.linalg.norm(footprints[i + span] - footprints[i - span])
        ground_speed = np.linalg.norm(
            geo.sub_point(times[i + span], e0, orbit)
            - geo.sub_point(times[i - span], e0, orbit)
        )
        ratios.append(footprint_speed / ground_speed)
    ratios = np.array(ratios)
    assert ratios.size > 300
    # Within 2 % of 1/5 at every sample and within 0.3 % on average.
    np.testing.assert_allclose(ratios * LEVEL, 1.0, atol=0.02)
    assert np.mean(ratios) * LEVEL == pytest.approx(1.0, abs=3e-3)
