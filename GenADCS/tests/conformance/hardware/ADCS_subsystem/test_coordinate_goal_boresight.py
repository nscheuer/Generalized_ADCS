"""Coordinate and orbital boresight options checked against closed-form geometry.

The reference line of sight uses the WGS84 geodetic-to-ECEF formula written
out here and the Python backend's IAU ECEF->GCRF matrix (a separately tested
frame helper, not the goal code). The boresight rotation is checked against
hand-written matrices for +X and -Z, and the quaternion-to-DCM map is the
textbook Hamilton formula written out here.
"""

from __future__ import annotations

import math
from importlib import import_module
from typing import Any, NamedTuple

import numpy as np
import pytest

from GenADCS.backends.python.environment.ephemeris.de421 import DE421
from GenADCS.backends.python.helpers.math.frames.conversions import (
    ecef_to_gcrf_matrix,
)

LAT, LON, ALT_KM = 47.3769, 8.5417, 0.4
EPOCH_JD = 2460000.5
STATE = np.array(
    [
        1.0, 0.0, 0.0, 0.0,
        0.01, -0.02, 0.03,
        6878137.0, 120000.0, -45000.0,
        -120.0, 7450.0, 1500.0,
    ],
    dtype=np.float64,
)


class _GoalRuntime(NamedTuple):
    mu: float
    ephemeris_segments: np.ndarray
    ephemeris_times: np.ndarray
    ephemeris_data: np.ndarray


@pytest.fixture(scope="module")
def runtime() -> _GoalRuntime:
    ephemeris = DE421()
    ephemeris.position(0, 2451545.0)
    return _GoalRuntime(
        mu=3.986004418e14,
        ephemeris_segments=np.ascontiguousarray(ephemeris._segments),
        ephemeris_times=np.ascontiguousarray(ephemeris._times),
        ephemeris_data=np.ascontiguousarray(ephemeris._data),
    )


@pytest.fixture(params=("python", "cpp", "rust"), ids=lambda name: name)
def goals(request: Any) -> Any:
    try:
        return import_module(
            f"GenADCS.backends.{request.param}.hardware.ADCS_subsystem.goals"
        )
    except ImportError as exc:
        pytest.fail(f"{request.param} goals unavailable: {exc}")


def _hamilton_dcm(q: np.ndarray) -> np.ndarray:
    """Inertial-to-body DCM of a scalar-first Hamilton quaternion."""
    w, x, y, z = q
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ]
    )


def _line_of_sight() -> np.ndarray:
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    lat, lon, h = math.radians(LAT), math.radians(LON), ALT_KM * 1000.0
    n = a / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    target_ecef = np.array(
        [
            (n + h) * math.cos(lat) * math.cos(lon),
            (n + h) * math.cos(lat) * math.sin(lon),
            (n * (1.0 - e2) + h) * math.sin(lat),
        ]
    )
    rel = ecef_to_gcrf_matrix(EPOCH_JD, EPOCH_JD) @ target_ecef - STATE[7:10]
    return rel / np.linalg.norm(rel)


# Minimal rotation taking +Z to the boresight, written out by hand.
_R_PLUS_X = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
_R_MINUS_Z = np.diag([1.0, -1.0, -1.0])


def test_default_boresight_is_plus_z_and_unchanged(goals: Any, runtime: Any) -> None:
    default = goals.CoordinateGoal(LAT, LON, ALT_KM)
    explicit = goals.CoordinateGoal(LAT, LON, ALT_KM, boresight=[0.0, 0.0, 2.0])
    np.testing.assert_array_equal(default._boresight, [0.0, 0.0, 1.0])
    q0, w0 = default.reference(STATE, EPOCH_JD, runtime)
    q1, w1 = explicit.reference(STATE, EPOCH_JD, runtime)
    np.testing.assert_array_equal(q0, q1)
    np.testing.assert_array_equal(w0, w1)
    np.testing.assert_allclose(
        _hamilton_dcm(np.asarray(q0)).T @ [0.0, 0.0, 1.0],
        _line_of_sight(),
        rtol=0,
        atol=1e-9,
    )


@pytest.mark.parametrize(
    "boresight",
    [(1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 1.0, 1.0), (0.0, 0.0, -1.0), (0.3, -0.4, -0.5)],
)
def test_boresight_points_at_the_coordinate(
    goals: Any, runtime: Any, boresight: tuple[float, float, float]
) -> None:
    b = np.asarray(boresight) / np.linalg.norm(boresight)
    goal = goals.CoordinateGoal(LAT, LON, ALT_KM, boresight=boresight, constrain_roll=True)
    np.testing.assert_allclose(goal._boresight, b, rtol=0, atol=1e-15)
    q, w = goal.reference(STATE, EPOCH_JD, runtime)
    dcm = _hamilton_dcm(np.asarray(q))
    np.testing.assert_allclose(dcm.T @ b, _line_of_sight(), rtol=0, atol=1e-9)
    # The rotated frame and rate are rot * default for the same rotation.
    q0, w0 = goals.CoordinateGoal(LAT, LON, ALT_KM, constrain_roll=True).reference(
        STATE, EPOCH_JD, runtime
    )
    rot = dcm @ _hamilton_dcm(np.asarray(q0)).T
    np.testing.assert_allclose(rot @ [0.0, 0.0, 1.0], b, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(w), rot @ np.asarray(w0), rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    ("boresight", "rot"), [((1.0, 0.0, 0.0), _R_PLUS_X), ((0.0, 0.0, -1.0), _R_MINUS_Z)]
)
def test_boresight_rotation_matches_closed_form(
    goals: Any, runtime: Any, boresight: tuple[float, float, float], rot: np.ndarray
) -> None:
    q0, w0 = goals.CoordinateGoal(LAT, LON, ALT_KM, constrain_roll=True).reference(
        STATE, EPOCH_JD, runtime
    )
    q, w = goals.CoordinateGoal(
        LAT, LON, ALT_KM, boresight=boresight, constrain_roll=True
    ).reference(STATE, EPOCH_JD, runtime)
    np.testing.assert_allclose(
        _hamilton_dcm(np.asarray(q)),
        rot @ _hamilton_dcm(np.asarray(q0)),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(np.asarray(w), rot @ np.asarray(w0), rtol=0, atol=1e-15)


@pytest.mark.parametrize("boresight", [(0.0, 0.0, 0.0), (np.nan, 0.0, 1.0)])
def test_invalid_boresight_raises(goals: Any, boresight: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError):
        goals.CoordinateGoal(LAT, LON, ALT_KM, boresight=boresight)


@pytest.mark.parametrize("pole", [-1.0, 1.0])
@pytest.mark.parametrize("tilt", [0.0, 1e-180, 1e-15, 1e-9, 1.4e-6, 1.43e-6, 1e-5])
def test_constrained_boresight_near_poles(
    goals: Any, runtime: Any, pole: float, tilt: float
) -> None:
    """Preserve the chosen meridian for tilts above roundoff at the antipode."""
    # Near -Z, the axial component can round to -1 while tilt remains nonzero.
    axis = np.array([-math.sqrt(0.75), 0.5, 0.0])
    b = np.array([tilt * axis[1], -tilt * axis[0], pole])
    if tilt == 0.0 or (pole < 0.0 and tilt == 1e-180):
        mount = _R_MINUS_Z if pole < 0 else np.eye(3)
    else:
        # Independent axis-angle quaternion for the known mounting meridian.
        half = 0.5 * math.atan2(tilt, pole)
        mount = _hamilton_dcm(np.r_[math.cos(half), math.sin(half) * axis])

    # At +X with velocity along +Y, the unmounted nadir rows are +Y, -Z, -X.
    radius, speed = 6.8e6, 7640.0
    state = np.r_[1.0, np.zeros(6), radius, 0.0, 0.0, 0.0, speed, 0.0]
    nadir = goals.NadirGoal(boresight=b, constrain_roll=True)
    q, w = nadir.reference(state, EPOCH_JD, runtime)
    frame = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    np.testing.assert_allclose(_hamilton_dcm(q), mount @ frame, rtol=0, atol=2e-14)
    np.testing.assert_allclose(w, mount @ [0.0, -speed / radius, 0.0], rtol=0, atol=1e-15)

    # Ground tracking uses a separate frame construction and mounting path.
    target = goals.CoordinateGoal(LAT, LON, ALT_KM, boresight=b, constrain_roll=True)
    q, _ = target.reference(STATE, EPOCH_JD, runtime)
    z = _line_of_sight()
    y = np.cross(z, STATE[10:13])
    y /= np.linalg.norm(y)
    frame = np.stack((np.cross(y, z), y, z))
    np.testing.assert_allclose(_hamilton_dcm(q), mount @ frame, rtol=0, atol=1e-12)


@pytest.mark.parametrize("goal_kind", ["nadir", "coordinate"])
def test_roundoff_at_minus_z_keeps_the_half_turn_about_x(
    goals: Any, runtime: Any, goal_kind: str
) -> None:
    """An intended half-turn about X must not change roll due to sin(pi)."""
    if goal_kind == "nadir":
        make_goal, args = goals.NadirGoal, ()
    else:
        make_goal, args = goals.CoordinateGoal, (LAT, LON, ALT_KM)
    exact = make_goal(*args, boresight=[0.0, 0.0, -1.0], constrain_roll=True)
    rounded = make_goal(
        *args, boresight=[math.sin(math.pi), 0.0, math.cos(math.pi)], constrain_roll=True
    )
    q0, w0 = exact.reference(STATE, EPOCH_JD, runtime)
    q, w = rounded.reference(STATE, EPOCH_JD, runtime)
    np.testing.assert_array_equal(_hamilton_dcm(q), _hamilton_dcm(q0))
    np.testing.assert_array_equal(w, w0)


@pytest.mark.parametrize("offset", [-1.41e-6, -1e-9, 1e-9, 1.41e-6, 1.42e-6])
def test_free_roll_near_opposition_keeps_the_shortest_slew(
    goals: Any, runtime: Any, offset: float
) -> None:
    """The cross product still fixes the turn even when the dot rounds to -1."""
    s, c = math.sin(offset), math.cos(offset)
    # A target in the YZ plane rotates onto body +Z about X. At orbital
    # position +X, nadir rotates onto the tilted boresight about -Z.
    turn = math.copysign(math.pi - abs(offset), offset)
    w, v = math.cos(turn / 2.0), math.sin(turn / 2.0)
    vector = goals.VectorGoal([0.0, s, -c])
    q, _ = vector.reference(STATE, EPOCH_JD, runtime)
    np.testing.assert_allclose(q, [w, v, 0.0, 0.0], rtol=0, atol=1e-15)

    nadir = goals.NadirGoal(boresight=[c, s, 0.0])
    state = np.r_[1.0, np.zeros(6), 7e6, 0.0, 0.0, 0.0, 7500.0, 0.0]
    q, _ = nadir.reference(state, EPOCH_JD, runtime)
    np.testing.assert_allclose(q, [w, 0.0, 0.0, -v], rtol=0, atol=1e-15)


@pytest.mark.parametrize("tilt", [0.0, math.sin(math.pi)])
def test_free_roll_unresolved_opposition_keeps_the_fallback_axis(
    goals: Any, runtime: Any, tilt: float
) -> None:
    for target, axis, expected in [
        ([0.0, tilt, -1.0], [0, 0, 1], [0, 0, 1, 0]),
        ([-1.0, 0.0, tilt], [1, 0, 0], [0, 0, 0, 1]),
    ]:
        goal = goals.VectorGoal(target, body_axis=axis)
        q, _ = goal.reference(STATE, EPOCH_JD, runtime)
        np.testing.assert_array_equal(q, expected)


@pytest.mark.parametrize("offset", [1e-15, 3e-15, 1e-14, 1e-12, 1e-9, 1e-7])
def test_free_roll_near_opposition_points_a_general_boresight_at_the_target(
    goals: Any, runtime: Any, offset: float
) -> None:
    """Off the axes the cross product carries rounding along the boresight."""
    rng = np.random.default_rng(946)
    worst = 0.0
    for _ in range(200):
        boresight = rng.normal(size=3)
        boresight /= np.linalg.norm(boresight)
        side = np.cross(boresight, rng.normal(size=3))
        side /= np.linalg.norm(side)
        target = -math.cos(offset) * boresight + math.sin(offset) * side
        goal = goals.VectorGoal(target.tolist(), body_axis=boresight.tolist())
        q, _ = goal.reference(STATE, EPOCH_JD, runtime)
        worst = max(worst, float(np.linalg.norm(_hamilton_dcm(q) @ target - boresight)))
    assert worst < 1e-14
