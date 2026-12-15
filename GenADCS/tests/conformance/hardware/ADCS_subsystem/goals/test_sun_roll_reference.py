"""Constrained Sun pointing through low-beta alignments and the polar fallback."""

from typing import NamedTuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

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
    State,
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import SunGoal
from GenADCS.backends.shared.viewer.from_results import _extract_mode_names

JD = 2461000.5
# Geocentric DE421 state [m, m/s] via jplephem 2.24 (0->10 minus 0->3 and
# 3->399) at this UTC epoch converted to TDB as in test_force_constants_simulate.
SUN = np.array([-77081974688.484, -115708519915.241, -50157599770.741])
SUN_V = np.array([25911.49973296, -14155.09249974, -6136.28852564])
RADIUS = 7e6
MU = 3.986004415e14
SPEED = np.sqrt(MU / RADIUS)


class _Runtime(NamedTuple):
    mu: float
    ephemeris_segments: np.ndarray
    ephemeris_times: np.ndarray
    ephemeris_data: np.ndarray


@pytest.fixture(scope="module")
def runtime():
    eph = DE421()
    return _Runtime(MU, eph._segments, eph._times, eph._data)


def _unit(v):
    return v / np.linalg.norm(v)


def _matrix(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


def _state(r, v):
    return np.r_[1.0, np.zeros(6), r, v]


def _frame(sun, r, axis):
    z = _unit(sun - r)
    y = _unit(np.cross(z, axis))
    return np.array([np.cross(y, z), y, z])


def test_roll_reference_validation_and_metadata(goals_api):
    assert not goals_api.SunGoal().constrain_roll
    assert goals_api.SunGoal(constrain_roll=True).roll_reference == "along_track"
    with pytest.raises(ValueError, match="roll_reference"):
        goals_api.SunGoal(constrain_roll=True, roll_reference="unknown")
    with pytest.raises(ValueError, match="constrain_roll"):
        goals_api.SunGoal(roll_reference="orbit_normal")
    goal = goals_api.SunGoal(constrain_roll=True, roll_reference="orbit_normal")
    assert goal.constrain_roll
    assert goal.roll_reference == "orbit_normal"


def test_sun_roll_and_rate(goals_api, runtime):
    r = np.array([RADIUS, 0.0, 0.0])
    v = np.array([0.0, SPEED, 0.0])
    state = _state(r, v)
    tangent = goals_api.SunGoal(constrain_roll=True)
    q, _ = tangent.reference(state, JD, runtime)
    np.testing.assert_allclose(_matrix(q), _frame(SUN, r, v), atol=2e-10)

    # The normal of a two-body orbit is constant. Differentiate the independently
    # constructed frame locally using the relative Sun velocity.
    goal = goals_api.SunGoal(constrain_roll=True, roll_reference="orbit_normal")
    q, w = goal.reference(state, JD, runtime)
    normal = np.cross(r, v)
    expected = _frame(SUN, r, normal)
    np.testing.assert_allclose(_matrix(q), expected, atol=2e-10)
    step = 0.25
    offset = step * (SUN_V - v)
    before = _frame(SUN - offset, r, normal)
    after = _frame(SUN + offset, r, normal)
    omega = expected @ ((after - before) / (2 * step)).T
    np.testing.assert_allclose(w, omega[[2, 0, 1], [1, 2, 0]], atol=2e-13)


def test_orbit_normal_pole_uses_radial(goals_api, runtime):
    # Tilt r so r dot (Sun - r) is zero, then set orbit normal along the Sun line.
    s = _unit(SUN)
    ratio = RADIUS / np.linalg.norm(SUN)
    perp = _unit(np.cross(s, [0.0, 0.0, 1.0]))
    r = RADIUS * (ratio * s + np.sqrt(1 - ratio**2) * perp)
    v = SPEED * _unit(np.cross(SUN - r, r))
    goal = goals_api.SunGoal(constrain_roll=True, roll_reference="orbit_normal")
    q, w = goal.reference(_state(r, v), JD, runtime)
    np.testing.assert_allclose(_matrix(q), _frame(SUN, r, r), atol=2e-10)
    assert np.isfinite(w).all()


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_low_beta_crossing(backend):
    # Put the Sun in the orbital plane, near the initial along-track vector.
    # During this one-second step the projected tangent reverses direction.
    s = _unit(SUN)
    radial = _unit(np.cross(s, [0.0, 0.0, 1.0]))
    phase = -0.5 * SPEED / RADIUS
    r = RADIUS * (np.cos(phase) * radial + np.sin(phase) * s)
    v = SPEED * (np.cos(phase) * s - np.sin(phase) * radial)
    goal = SunGoal(constrain_roll=True, roll_reference="orbit_normal")
    sm = ADCSStateMachine(initial="sun", modes=[ADCSMode("sun", goal=goal)])
    result = simulate(
        Satellite(SatelliteGeometry(10.0, np.eye(3)), ADCSSubsystem(state_machine=sm)),
        Environment(ephemeris=DE421()),
        DynamicsConfig(),
        State(
            AttitudeState((1, 0, 0, 0), (0, 0, 0)),
            OrbitalState.from_cartesian(r, v, JD),
        ),
        CoupledSolver(CoupledRK4Propagator(1.0), tf=1.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(goal_attitude=True, goal_rate=True),
    )
    rows = result.satellites["sat_000"]
    # Exercise the viewer's metadata path using the actual simulation result.
    # This also covers conversion of the native mode tables.
    goals = []
    names = _extract_mode_names(rows, goals)
    assert names["adcs"] == ["sun"]
    assert len(goals) == 1
    assert goals[0].constrain_roll
    assert goals[0].roll_reference == "orbit_normal"

    normal = _unit(np.cross(r, v))
    for q in rows.goal_attitude:
        np.testing.assert_allclose(_matrix(q)[0], normal, atol=3e-7)
    assert np.all(np.linalg.norm(rows.goal_rate, axis=1) < 4e-7)
