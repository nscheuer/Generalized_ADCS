"""Constrained Sun pointing through low-beta alignments and the polar fallback."""

from importlib import import_module
from typing import NamedTuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from GenADCS import (
    DE421,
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
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import SunGoal
from GenADCS.backends.shared.simulationresult import SimulationResult
from GenADCS.backends.shared.simulationresult.satellite_configuration import (
    from_satellite,
    saved_part,
)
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
    hw = import_module(goals_api.__name__.split(".ADCS_subsystem")[0])
    machine = hw.ADCSStateMachine(initial="sun", modes=[hw.ADCSMode("sun", goal=goal)])
    sat = hw.Satellite(
        hw.SatelliteGeometry(10.0, np.eye(3)), hw.ADCSSubsystem(state_machine=machine)
    )
    rebuilt = saved_part(from_satellite(sat), "adcs_state_machine").modes[0].goal
    assert isinstance(rebuilt, SunGoal)
    assert rebuilt.roll_reference == "orbit_normal"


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
@pytest.mark.parametrize("solver", ("rk4", "dop853", "split"))
def test_low_beta_crossing(backend, solver, tmp_path):
    # Put the Sun in the orbital plane, near the initial along-track vector.
    # During this one-second step the projected tangent reverses direction.
    s = _unit(SUN)
    radial = _unit(np.cross(s, [0.0, 0.0, 1.0]))
    phase = -0.5 * SPEED / RADIUS
    r = RADIUS * (np.cos(phase) * radial + np.sin(phase) * s)
    v = SPEED * (np.cos(phase) * s - np.sin(phase) * radial)
    goal = SunGoal(constrain_roll=True, roll_reference="orbit_normal")
    sm = ADCSStateMachine(initial="sun", modes=[ADCSMode("sun", goal=goal)])
    if solver == "split":
        integration = Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(1.0)),
            attitude=AttitudeSolver(RK4AttitudePropagator(1.0)),
            tf=1.0,
        )
    else:
        propagator = (
            CoupledRK4Propagator if solver == "rk4" else CoupledDOP853Propagator
        )
        integration = CoupledSolver(propagator(1.0), tf=1.0, progress=False)
    result = simulate(
        Satellite(SatelliteGeometry(10.0, np.eye(3)), ADCSSubsystem(state_machine=sm)),
        Environment(ephemeris=DE421()),
        DynamicsConfig(),
        State(
            AttitudeState((1, 0, 0, 0), (0, 0, 0)),
            OrbitalState.from_cartesian(r, v, JD),
        ),
        integration,
        backend=backend,
        resultsformat=ResultsFormat(goal_attitude=True, goal_rate=True),
    )
    rows = result.satellites["sat_000"]
    # The viewer and the saved run must retain the same roll convention.
    loaded = SimulationResult.load(result.save(tmp_path / "sun.h5"))
    replay = loaded.rerun().satellites["sat_000"]
    np.testing.assert_allclose(
        replay.goal_attitude, rows.goal_attitude, rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(replay.goal_rate, rows.goal_rate, rtol=0, atol=1e-14)
    for source in (rows, loaded.satellites["sat_000"]):
        goals = []
        names = _extract_mode_names(source, goals)
        assert names["adcs"] == ["sun"]
        assert len(goals) == 1
        assert goals[0].constrain_roll
        assert goals[0].roll_reference == "orbit_normal"

    normal = _unit(np.cross(r, v))
    assert len(rows.goal_attitude) == 2
    for q in rows.goal_attitude:
        np.testing.assert_allclose(_matrix(q)[0], normal, atol=3e-7)
    assert np.all(np.linalg.norm(rows.goal_rate, axis=1) < 4e-7)
