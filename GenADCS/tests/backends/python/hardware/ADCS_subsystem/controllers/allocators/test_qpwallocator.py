"""Tests for QPWAllocator and allocate_qpw.

Expected values are solved by hand from the weighted problem
``min ||W (M u - tau)||^2, |u| <= u_max`` or checked with its KKT conditions.
"""

import math

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator import (
    ALLOC_QPW,
    QPWAllocator,
    allocate_qpw,
)

# Command checks use atol 1e-10: allocate_qp's least-effort term (1e-12 in units
# of the largest actuator torque) moves an optimum by up to about 5e-11 here.

# --- independent KKT check of the weighted problem (no allocator code) ---


def torque_columns(a_rw: np.ndarray, a_mtq: np.ndarray, b_body: np.ndarray) -> np.ndarray:
    mtq_cols = [np.cross(a_mtq[:, j], b_body) for j in range(a_mtq.shape[1])]
    if mtq_cols:
        return np.hstack([a_rw, np.column_stack(mtq_cols)])
    return a_rw.copy()


def qpw_weight(tau: np.ndarray, w_par: float, w_perp: float) -> np.ndarray:
    t = tau / np.linalg.norm(tau)
    p_par = np.outer(t, t)
    return math.sqrt(w_par) * p_par + math.sqrt(w_perp) * (np.eye(3) - p_par)


def satisfies_kkt(
    w: np.ndarray,
    m: np.ndarray,
    tau: np.ndarray,
    u: np.ndarray,
    u_max: np.ndarray,
    tol: float,
) -> bool:
    """Feasibility plus KKT signs, gradient scaled to the problem on ``[-1, 1]``."""
    wm = w @ m
    wt = w @ tau
    scale = max([float(np.linalg.norm(wt))] + [
        float(np.linalg.norm(wm[:, i])) * u_max[i] for i in range(m.shape[1])
    ])
    if scale == 0.0:
        return True
    g = wm.T @ (wm @ u - wt) * u_max / scale**2
    for i in range(m.shape[1]):
        lim = u_max[i]
        if abs(u[i]) > lim * (1.0 + 1e-12):
            return False
        if u[i] >= lim * (1.0 - 1e-9):
            if g[i] > tol:
                return False
        elif u[i] <= -lim * (1.0 - 1e-9):
            if g[i] < -tol:
                return False
        elif abs(g[i]) > tol:
            return False
    return True


def pyramid() -> np.ndarray:
    beta = math.radians(54.735610317245346)
    s, c = math.sin(beta), math.cos(beta)
    return np.array([[s, 0.0, -s, 0.0], [0.0, s, 0.0, -s], [c, c, c, c]])


def skew_four() -> np.ndarray:
    a = 1.0 / math.sqrt(3.0)
    return np.array([[1.0, 0.0, 0.0, a], [0.0, 1.0, 0.0, a], [0.0, 0.0, 1.0, a]])


def random_case(rng: np.random.Generator, trial: int) -> dict[str, np.ndarray]:
    """Seeded RW + MTQ case; even trials use the redundant four-wheel pyramid."""
    a_rw = pyramid() if trial % 2 == 0 else np.eye(3)
    n_mtq = trial % 4
    a_mtq = np.eye(3)[:, :n_mtq]
    mag = 0.1 if trial % 3 == 0 else 0.01
    return {
        "a_rw": a_rw,
        "a_mtq": a_mtq,
        "b_body": 2e-5 * rng.uniform(-1.0, 1.0, 3),
        "rw_max": 0.01 * (1.5 + rng.uniform(-1.0, 1.0, a_rw.shape[1])),
        "mtq_max": np.full(n_mtq, 0.5),
        "tau": mag * rng.uniform(-1.0, 1.0, 3),
    }


EYE = np.eye(3)
NO_MTQ = np.zeros((3, 0))
NO_MAX = np.zeros(0)
NO_B = np.zeros(3)
ONES3 = np.ones(3)


def test_qpw_allocator_kind_defaults_and_validation() -> None:
    assert ALLOC_QPW == 4
    alloc = QPWAllocator()
    assert alloc.kind == ALLOC_QPW
    assert alloc.parallel_weight == 1.0
    assert alloc.perpendicular_weight == 100.0
    np.testing.assert_array_equal(alloc.to_params(), [100.0])
    np.testing.assert_array_equal(QPWAllocator(2.0, 50.0).to_params(), [25.0])
    for bad in ((0.0, 1.0), (1.0, -1.0), (math.nan, 1.0), (1.0, math.inf)):
        with pytest.raises(ValueError):
            QPWAllocator(*bad)


@pytest.mark.parametrize("weights", [(1.0, 100.0), (1.0, 1.0), (3.0, 0.5)])
def test_qpw_unsaturated_three_wheels_tracks_request(weights: tuple[float, float]) -> None:
    tau = np.array([0.3, -0.2, 0.5])
    u, m = allocate_qpw(tau, EYE, NO_MTQ, NO_B, ONES3, NO_MAX, *weights)
    np.testing.assert_allclose(u, tau, rtol=0.0, atol=1e-10)
    assert m.shape == (0,)


def test_qpw_hand_solved_saturation_and_weight_direction() -> None:
    """Identity axes, u_max = 1, tau = (2, 1, 0): u = (1, y, 0), y = (3 + 2r) / (1 + 4r)."""
    tau = np.array([2.0, 1.0, 0.0])
    prev_angle = math.inf
    for r in (1.0, 4.0, 100.0, 1e4):
        u, _ = allocate_qpw(tau, EYE, NO_MTQ, NO_B, ONES3, NO_MAX, 1.0, r)
        y = (3.0 + 2.0 * r) / (1.0 + 4.0 * r)
        np.testing.assert_allclose(u, [1.0, y, 0.0], atol=1e-10)
        angle = math.acos(u @ tau / (np.linalg.norm(u) * np.linalg.norm(tau)))
        assert angle < prev_angle
        prev_angle = angle
        assert satisfies_kkt(qpw_weight(tau, 1.0, r), EYE, tau, u, ONES3, 1e-10)
    u1, _ = allocate_qpw(tau, EYE, NO_MTQ, NO_B, ONES3, NO_MAX, 5.0, 5.0)
    np.testing.assert_allclose(u1, [1.0, 1.0, 0.0], rtol=0.0, atol=1e-10)
    ua, _ = allocate_qpw(tau, EYE, NO_MTQ, NO_B, ONES3, NO_MAX, 1.0, 100.0)
    ub, _ = allocate_qpw(tau, EYE, NO_MTQ, NO_B, ONES3, NO_MAX, 7.0, 700.0)
    np.testing.assert_allclose(ua, ub, rtol=0.0, atol=1e-10)
    uc, _ = allocate_qpw(np.array([2.0, 1.0, 0.3]), EYE, NO_MTQ, NO_B, ONES3, NO_MAX, 2.0, 2.0)
    np.testing.assert_allclose(uc, [1.0, 1.0, 0.3], rtol=0.0, atol=1e-10)


def test_qpw_four_wheel_unique_optima() -> None:
    a_rw = skew_four()
    a = 1.0 / math.sqrt(3.0)
    ones4 = np.ones(4)
    tau_diag = np.full(3, 10.0)
    u_d, _ = allocate_qpw(tau_diag, a_rw, NO_MTQ, NO_B, ones4, NO_MAX, 1.0, 100.0)
    np.testing.assert_allclose(u_d, ones4, rtol=0.0, atol=1e-10)
    assert satisfies_kkt(qpw_weight(tau_diag, 1.0, 100.0), a_rw, tau_diag, u_d, ones4, 1e-10)
    tau_face = np.array([4.0, 4.0, 0.0])
    for r in (1.0, 100.0):
        u_f, _ = allocate_qpw(tau_face, a_rw, NO_MTQ, NO_B, ones4, NO_MAX, 1.0, r)
        np.testing.assert_allclose(u_f, [1.0, 1.0, -a, 1.0], atol=1e-10)
        assert satisfies_kkt(qpw_weight(tau_face, 1.0, r), a_rw, tau_face, u_f, ones4, 1e-10)


def test_qpw_single_magnetorquer_projection() -> None:
    """MTQ along x in B = (0, 0, 2e-5), tau = (1, -1, 0) * 1e-5: m = 1 / (1 + r), clipped."""
    a_mtq = np.array([[1.0], [0.0], [0.0]])
    b = np.array([0.0, 0.0, 2e-5])
    tau = np.array([1e-5, -1e-5, 0.0])
    for r in (1.0, 100.0):
        u_rw, m = allocate_qpw(tau, NO_MTQ, a_mtq, b, NO_MAX, np.array([10.0]), 1.0, r)
        assert u_rw.shape == (0,)
        assert abs(m[0] - 1.0 / (1.0 + r)) <= 1e-12
    _, m_c = allocate_qpw(tau, NO_MTQ, a_mtq, b, NO_MAX, np.array([0.2]), 1.0, 1.0)
    assert abs(m_c[0] - 0.2) <= 1e-12


def test_qpw_zero_request_returns_zeros() -> None:
    u_rw, u_mtq = allocate_qpw(
        np.zeros(3), EYE, EYE, np.array([1e-5, 0.0, 2e-5]), ONES3, ONES3, 1.0, 100.0
    )
    assert not np.any(u_rw) and not np.any(u_mtq)


def test_qpw_kkt_on_random_cases() -> None:
    rng = np.random.default_rng(20261208)
    for trial in range(200):
        case = random_case(rng, trial)
        w_par = 1.0 + 0.5 * rng.uniform(-1.0, 1.0)
        w_perp = 50.0 * (1.5 + rng.uniform(-1.0, 1.0))
        u_rw, u_mtq = allocate_qpw(
            case["tau"], case["a_rw"], case["a_mtq"], case["b_body"],
            case["rw_max"], case["mtq_max"], w_par, w_perp,
        )
        m = torque_columns(case["a_rw"], case["a_mtq"], case["b_body"])
        assert satisfies_kkt(
            qpw_weight(case["tau"], w_par, w_perp), m, case["tau"],
            np.concatenate([u_rw, u_mtq]),
            np.concatenate([case["rw_max"], case["mtq_max"]]), 1e-9,
        ), trial


# --- one AttitudeController step: checks the controller passes the weights correctly ---


def _controller_step_wheel_torque(allocator, omega: np.ndarray, w_goal: np.ndarray) -> np.ndarray:
    """One AttitudeController step on three unit-limit orthogonal wheels.

    With unit inertia, zero wheel momentum and the attitude on its goal, the MRP
    feedback-linearized law reduces to ``tau_c = -kd (omega - w_goal)`` (kd = 1).
    """
    from GenADCS.backends.python.environment import Earth, Environment
    from GenADCS.backends.python.hardware import (
        AttitudeController,
        MRPFeedbackLinearized,
        NoDesaturation,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import (
        ControllerTable,
        init_controller_work,
        prepare_controllers,
        step_controller,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        prepare_sensors,
    )

    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=1.0, kd=1.0),
        allocator=allocator,
        desaturation=NoDesaturation(),
    )
    tbl = ControllerTable()
    idx = tbl.register(ctrl)
    rt = prepare_controllers(
        [],
        [],
        np.zeros((0, 3)),
        np.zeros(0),
        table=tbl,
        wheel_axes=np.eye(3),
        wheel_max_torque=np.ones(3),
        total_inertia=np.eye(3),
        bus_inertia=np.eye(3),
    )
    wheel_cmd = np.zeros(3)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    step_controller(
        idx,
        0.1,
        identity,
        omega,
        identity,
        w_goal,
        np.zeros(3),
        np.zeros(0),
        prepare_sensors([], Environment(planetary_body=Earth())),
        rt,
        init_controller_work(),
        wheel_cmd,
        np.zeros(0),
    )
    return wheel_cmd


def test_qpw_controller_step_matches_hand_solution() -> None:
    """omega = (-2, -1, 0) gives tau_c = (2, 1, 0) on unit-limit wheels, so the step
    must command u = (1, (3 + 2r)/(1 + 4r), 0) with r = perpendicular / parallel."""
    omega = np.array([-2.0, -1.0, 0.0])
    for w_par, w_perp in ((1.0, 100.0), (2.0, 200.0), (1.0, 10.0), (1.0, 1.0)):
        r = w_perp / w_par
        u = _controller_step_wheel_torque(QPWAllocator(w_par, w_perp), omega, np.zeros(3))
        np.testing.assert_allclose(u, [1.0, (3.0 + 2.0 * r) / (1.0 + 4.0 * r), 0.0], rtol=0.0, atol=1e-10)
    u_default = _controller_step_wheel_torque(QPWAllocator(), omega, np.zeros(3))
    np.testing.assert_allclose(u_default, [1.0, 203.0 / 401.0, 0.0], rtol=0.0, atol=1e-10)
