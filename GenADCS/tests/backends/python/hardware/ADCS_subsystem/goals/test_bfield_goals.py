"""Python-backend tests for BFieldGoal, AntiBFieldGoal and PerpBFieldGoal.

Expected values are worked out by hand: the pointing axis from the field
vector, body +X from the hand-projected along-track direction (roll fixed),
the shortest-arc attitude from the current one (roll free), and the body rate
from closed-form rotations of the reference frame.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest

from GenADCS.backends.python.environment.ephemeris.de421 import DE421
from GenADCS.backends.python.environment.magnetic_field_model.igrf14.igrf14 import IGRF14
from GenADCS.backends.python.hardware.ADCS_subsystem import goals
from GenADCS.backends.python.hardware.ADCS_subsystem.goals._bfield_kernels import (
    FIELD_RATE_STEP_S,
    _bfield_goal,
    _bfield_reference,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    GOAL_ANTI_BFIELD,
    GOAL_BFIELD,
    GOAL_PERP_BFIELD,
    GoalTable,
    evaluate_goal,
    require_goal_field_model,
)

MU = 3.986004418e14
JD = 2460000.5
Z = np.array([0.0, 0.0, 1.0])
ALONG, AGAINST, PERP = 0, 1, 2


class _Runtime(NamedTuple):
    mu: float
    ephemeris_segments: np.ndarray
    ephemeris_times: np.ndarray
    ephemeris_data: np.ndarray
    magnetic_kind: int
    magnetic_times: np.ndarray
    magnetic_g: np.ndarray
    magnetic_h: np.ndarray
    magnetic_static_g: np.ndarray
    magnetic_static_h: np.ndarray
    magnetic_include_static: bool


@pytest.fixture(scope="module")
def igrf() -> IGRF14:
    return IGRF14()


@pytest.fixture(scope="module")
def runtime(igrf: IGRF14) -> _Runtime:
    eph = DE421()
    eph.position(0, 2451545.0)
    return _Runtime(
        MU,
        np.ascontiguousarray(eph._segments),
        np.ascontiguousarray(eph._times),
        np.ascontiguousarray(eph._data),
        1,
        igrf._epochs,
        igrf._g,
        igrf._h,
        np.empty((0, 0)),
        np.empty((0, 0)),
        False,
    )


def _state(r, v) -> np.ndarray:
    return np.array([1.0, 0, 0, 0, 0, 0, 0, *r, *v], dtype=np.float64)


STATE = _state([7.0e6, 0.0, 0.0], [0.0, 7.5e3, 0.0])


def _body_axes(q: np.ndarray) -> np.ndarray:
    """Rows are the body axes in inertial coordinates (Hamilton, scalar first)."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ]
    )


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _projected(t, z) -> np.ndarray:
    return _unit(t - np.dot(t, z) * z)


def _ref(state, b, b_dot, mode, boresight=Z, constrain_roll=True):
    return _bfield_reference(
        state,
        np.asarray(b, dtype=np.float64),
        np.asarray(b_dot, dtype=np.float64),
        mode,
        np.asarray(boresight, dtype=np.float64),
        MU,
        constrain_roll,
    )


def _check_frame(ref, z, x) -> None:
    q, w = ref
    assert q.shape == (4,) and w.shape == (3,)
    assert abs(np.linalg.norm(q) - 1.0) < 1e-15
    m = _body_axes(q)
    np.testing.assert_allclose(m[2], z, rtol=0, atol=1e-14)
    np.testing.assert_allclose(m[0], x, rtol=0, atol=1e-14)
    np.testing.assert_allclose(m[1], np.cross(z, x), rtol=0, atol=1e-14)
    assert abs(np.linalg.det(m) - 1.0) < 1e-14


@pytest.mark.parametrize(
    "b", [[0.0, 0.0, 2e-5], [1e-5, 2e-5, -3e-5], [-4e-6, 1.5e-5, 2.2e-5]]
)
def test_pointing_directions(b) -> None:
    t = np.array([0.0, 1.0, 0.0])
    v_hat = np.array([0.0, 1.0, 0.0])
    b_hat = _unit(b)
    zero = np.zeros(3)
    _check_frame(_ref(STATE, b, zero, ALONG), b_hat, _projected(t, b_hat))
    _check_frame(_ref(STATE, b, zero, AGAINST), -b_hat, _projected(t, -b_hat))
    perp = _unit(np.cross(b_hat, v_hat))
    ref = _ref(STATE, b, zero, PERP)
    _check_frame(ref, perp, _projected(t, perp))
    assert abs(np.dot(_body_axes(ref[0])[2], b_hat)) < 1e-15


def test_degenerate_cases() -> None:
    zero = np.zeros(3)
    ex, ey, ez = np.eye(3)
    b_t = [0.0, 3e-5, 0.0]
    # B along the along-track direction: roll falls back to radial (+X).
    _check_frame(_ref(STATE, b_t, zero, ALONG), ey, ex)
    _check_frame(_ref(STATE, b_t, zero, AGAINST), -ey, ex)
    # B along v: PerpB falls back to B_hat x e_x = e_y x e_x = -e_z.
    _check_frame(_ref(STATE, b_t, zero, PERP), -ez, ey)
    # B along v along e_x: second fallback B_hat x e_y = e_z.
    state_x = _state([0.0, 7.0e6, 0.0], [-7.5e3, 0.0, 0.0])
    _check_frame(_ref(state_x, [2e-5, 0.0, 0.0], zero, PERP), ez, -ex)
    # The 1e-6 threshold of 0.2.2.
    q, _ = _ref(STATE, 3e-5 * np.array([0.0, 1.0, 2e-6]), zero, PERP)
    np.testing.assert_allclose(_body_axes(q)[2], -ex, rtol=0, atol=1e-12)
    b = np.array([0.0, 1.0, 5e-7])
    expected = _unit(np.cross(_unit(b), ex))
    assert expected[2] < -0.999
    q, _ = _ref(STATE, 3e-5 * b, zero, PERP)
    np.testing.assert_allclose(_body_axes(q)[2], expected, rtol=0, atol=1e-12)


def test_errors(runtime: _Runtime) -> None:
    with pytest.raises(ValueError):
        _ref(STATE, np.zeros(3), np.zeros(3), ALONG)
    with pytest.raises(ValueError):
        goals.BFieldGoal(boresight=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        goals.PerpBFieldGoal(boresight=[np.nan, 0.0, 1.0])
    for cls in (goals.BFieldGoal, goals.AntiBFieldGoal, goals.PerpBFieldGoal):
        with pytest.raises(ValueError, match="environment.magnetic_field"):
            cls().reference(STATE, JD, None)
        with pytest.raises(ValueError, match="environment.magnetic_field"):
            cls().reference(STATE, JD, runtime._replace(magnetic_kind=0))
    with pytest.raises(ValueError, match="environment.magnetic_field"):
        require_goal_field_model(np.array([0, GOAL_PERP_BFIELD]), 0)
    require_goal_field_model(np.array([0, 1, 6]), 0)
    require_goal_field_model(np.array([0, GOAL_BFIELD]), 2)


def test_reference_rates() -> None:
    r = np.array([7.0e6, 0.0, 0.0])
    v = np.array([0.0, 7.5e3, 0.0])
    n = np.linalg.norm(v) / np.linalg.norm(r)
    # B = r, dB/dt = v: zenith frame turning at n about the orbit normal (body y).
    np.testing.assert_allclose(_ref(STATE, r, v, ALONG)[1], [0, n, 0], rtol=0, atol=1e-16)
    # -B: nadir frame, body y = -orbit normal.
    np.testing.assert_allclose(_ref(STATE, r, v, AGAINST)[1], [0, -n, 0], rtol=0, atol=1e-16)
    # B turning in the orbit plane at omega about +Z: body y = +-Z.
    phi, omega = 0.3, 2e-3
    b = 3e-5 * np.array([np.cos(phi), np.sin(phi), 0.0])
    b_dot = 3e-5 * omega * np.array([-np.sin(phi), np.cos(phi), 0.0])
    np.testing.assert_allclose(_ref(STATE, b, b_dot, ALONG)[1], [0, omega, 0], rtol=0, atol=1e-16)
    np.testing.assert_allclose(_ref(STATE, b, b_dot, AGAINST)[1], [0, -omega, 0], rtol=0, atol=1e-16)
    # Fixed B along +Z: x along-track turning at n about +Z = body z.
    fixed = np.array([0.0, 0.0, 2e-5])
    np.testing.assert_allclose(_ref(STATE, fixed, np.zeros(3), ALONG)[1], [0, 0, n], rtol=0, atol=1e-16)
    # PerpB with fixed B along +Z: z = e_z x v_hat turns with v_hat at
    # nu = mu / (r^2 |v|); body y = -Z.
    nu = MU / (np.dot(r, r) * np.linalg.norm(v))
    np.testing.assert_allclose(_ref(STATE, fixed, np.zeros(3), PERP)[1], [0, -nu, 0], rtol=0, atol=1e-16)


@pytest.mark.parametrize("mode", [ALONG, AGAINST, PERP])
def test_rate_matches_attitude_derivative(mode: int) -> None:
    """Body rate equals -dC/dt C^T from finite differences of the attitude."""
    state = _state([6.9e6, 1.2e6, -0.4e6], [-1.1e3, 6.8e3, 3.1e3])
    r, v = state[7:10], state[10:13]
    a = -MU * r / np.linalg.norm(r) ** 3
    b = np.array([1.3e-5, -2.1e-5, 2.4e-5])
    b_dot = np.array([4e-8, 3e-8, -5e-8])
    dt = 1e-2

    def attitude(s: float) -> np.ndarray:
        shifted = state.copy()
        shifted[7:10] = r + v * s + 0.5 * a * s * s
        shifted[10:13] = v + a * s
        return _body_axes(_ref(shifted, b + b_dot * s, b_dot, mode)[0])

    c_dot = (attitude(dt) - attitude(-dt)) / (2.0 * dt)
    skew = -c_dot @ attitude(0.0).T
    rate_fd = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    _, w = _ref(state, b, b_dot, mode)
    np.testing.assert_allclose(w, rate_fd, rtol=0, atol=1e-9)


def test_custom_boresight() -> None:
    b = np.array([1e-5, 2e-5, -3e-5])
    boresight = np.array([0.0, 1.0, 0.0])
    q, _ = _ref(STATE, b, np.zeros(3), ALONG, boresight)
    np.testing.assert_allclose(_body_axes(q)[1], _unit(b), rtol=0, atol=1e-14)
    q, _ = _ref(STATE, b, np.zeros(3), AGAINST, boresight)
    np.testing.assert_allclose(_body_axes(q)[1], -_unit(b), rtol=0, atol=1e-14)


def test_field_model_central_difference(runtime: _Runtime, igrf: IGRF14) -> None:
    """The model path uses B at r and a +-1 s central difference along the arc."""
    state = _state([6.9e6, 1.2e6, -0.4e6], [-1.1e3, 6.8e3, 3.1e3])
    r, v = state[7:10], state[10:13]
    a = -MU * r / np.linalg.norm(r) ** 3
    h = FIELD_RATE_STEP_S
    assert h == 1.0
    b = igrf.field_inertial_tesla(r, JD)
    b_plus = igrf.field_inertial_tesla(r + v * h + 0.5 * a * h * h, JD + h / 86400.0)
    b_minus = igrf.field_inertial_tesla(r - v * h + 0.5 * a * h * h, JD - h / 86400.0)
    b_dot = (b_plus - b_minus) / (2.0 * h)
    for mode, cls in ((ALONG, goals.BFieldGoal), (AGAINST, goals.AntiBFieldGoal), (PERP, goals.PerpBFieldGoal)):
        for constrain_roll in (False, True):
            q, w = cls(constrain_roll=constrain_roll).reference(state, JD, runtime)
            q_ref, w_ref = _ref(state, b, b_dot, mode, Z, constrain_roll)
            assert abs(abs(np.dot(q, q_ref)) - 1.0) < 1e-14
            np.testing.assert_allclose(w, w_ref, rtol=0, atol=1e-15)
            q_k, w_k = _bfield_goal(state, JD, runtime, mode, Z, constrain_roll)
            np.testing.assert_array_equal(q_k, q)
        q_default, _ = cls().reference(state, JD, runtime)
        q_free, _ = cls(constrain_roll=False).reference(state, JD, runtime)
        np.testing.assert_array_equal(q_default, q_free)


def test_goal_table_and_evaluate_goal(runtime: _Runtime, igrf: IGRF14) -> None:
    table = GoalTable()
    assert table.register(goals.BFieldGoal()) == 1
    assert table.register(goals.AntiBFieldGoal(boresight=[0.0, 2.0, 0.0])) == 2
    assert table.register(goals.PerpBFieldGoal()) == 3
    assert table.register(goals.BFieldGoal(constrain_roll=True)) == 4
    kinds, params, names = table.to_arrays()
    assert list(kinds[1:4]) == [GOAL_BFIELD, GOAL_ANTI_BFIELD, GOAL_PERP_BFIELD] == [13, 14, 15]
    assert names[1:] == ("BFieldGoal", "AntiBFieldGoal", "PerpBFieldGoal", "BFieldGoal")
    np.testing.assert_array_equal(params[2, :3], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(params[1:, 3], [0.0, 0.0, 0.0, 1.0])
    q, w = evaluate_goal(2, kinds, params, STATE, JD, runtime)
    b_hat = _unit(igrf.field_inertial_tesla(STATE[7:10], JD))
    np.testing.assert_allclose(_body_axes(q)[1], -b_hat, rtol=0, atol=1e-14)
    assert np.all(np.isfinite(w))
    for idx, constrain_roll in ((1, False), (4, True)):
        q, w = evaluate_goal(idx, kinds, params, STATE, JD, runtime)
        q_goal, w_goal = goals.BFieldGoal(constrain_roll=constrain_roll).reference(
            STATE, JD, runtime
        )
        np.testing.assert_array_equal(q, q_goal)
        np.testing.assert_array_equal(w, w_goal)


def _quat_about_z(angle: float) -> np.ndarray:
    return np.array([np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)])


def test_roll_free_keeps_aligned_attitude() -> None:
    """With the boresight already on the target, the reference is the current attitude."""
    b = np.array([0.0, 0.0, 2e-5])
    for angle in (0.0, 0.7, -2.4):
        q_cur = _quat_about_z(angle)
        state = STATE.copy()
        state[:4] = q_cur
        q, _ = _ref(state, b, np.zeros(3), ALONG, Z, False)
        np.testing.assert_allclose(q, q_cur, rtol=0, atol=1e-15)


def test_roll_free_rates_and_flip() -> None:
    """Rate is z x dz/dt in body axes; an antiparallel boresight flips 180 deg about +Y."""
    omega = 2e-3
    b = np.array([0.0, 0.0, 2e-5])
    b_dot = 2e-5 * omega * np.array([1.0, 0.0, 0.0])
    # Identity attitude: body +Z already on B; z x z_dot = omega e_y.
    q, w = _ref(STATE, b, b_dot, ALONG, Z, False)
    np.testing.assert_allclose(q, [1.0, 0.0, 0.0, 0.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(w, [0.0, omega, 0.0], rtol=0, atol=1e-18)
    # -B is antiparallel to body +Z: q = [0, 0, 1, 0]; (-e_z) x (-omega e_x) = omega e_y,
    # unchanged by the half turn about +Y.
    q, w = _ref(STATE, b, b_dot, AGAINST, Z, False)
    np.testing.assert_allclose(q, [0.0, 0.0, 1.0, 0.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(w, [0.0, omega, 0.0], rtol=0, atol=1e-18)


@pytest.mark.parametrize("mode", [ALONG, AGAINST, PERP])
def test_roll_free_points_boresight(mode: int) -> None:
    state = _state([6.9e6, 1.2e6, -0.4e6], [-1.1e3, 6.8e3, 3.1e3])
    state[:4] = _unit([0.9, 0.2, -0.3, 0.25])
    b = np.array([1.3e-5, -2.1e-5, 2.4e-5])
    b_dot = np.array([4e-8, 3e-8, -5e-8])
    q_fixed, _ = _ref(state, b, b_dot, mode, Z, True)
    z = _body_axes(q_fixed)[2]
    for boresight in (Z, _unit([0.3, -0.5, 0.8])):
        q, _ = _ref(state, b, b_dot, mode, boresight, False)
        # Rows of _body_axes are body axes in inertial; the boresight in
        # inertial coordinates is C^T b.
        np.testing.assert_allclose(_body_axes(q).T @ boresight, z, rtol=0, atol=1e-14)


def test_aliases() -> None:
    assert goals.bfieldgoal is goals.BFieldGoal
    assert goals.antibfieldgoal is goals.AntiBFieldGoal
    assert goals.perpbfieldgoal is goals.PerpBFieldGoal
    np.testing.assert_array_equal(goals.BFieldGoal()._boresight, Z)
    assert goals.BFieldGoal().constrain_roll is False
    assert goals.PerpBFieldGoal(constrain_roll=True).constrain_roll is True
    with pytest.raises(TypeError):
        goals.BFieldGoal(constrain_roll=1)
