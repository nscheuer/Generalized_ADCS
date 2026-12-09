"""Tests for QPGAllocator and allocate_qpg.

Expected values are solved by hand from the weighted problem
``min ||W (M u - tau)||^2, |u| <= u_max`` or checked with its KKT conditions.
"""

import math

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator import (
    ALLOC_QPG,
    QPGAllocator,
    allocate_qpg,
)

# Command checks use atol 1e-10: allocate_qp's least-effort term (1e-12 in units
# of the largest actuator torque) moves an optimum by up to about 5e-11 here.

# --- independent KKT check of the weighted problem (no allocator code) ---


def torque_columns(a_rw: np.ndarray, a_mtq: np.ndarray, b_body: np.ndarray) -> np.ndarray:
    mtq_cols = [np.cross(a_mtq[:, j], b_body) for j in range(a_mtq.shape[1])]
    if mtq_cols:
        return np.hstack([a_rw, np.column_stack(mtq_cols)])
    return a_rw.copy()


def qpg_weight(omega: np.ndarray, gamma: float) -> np.ndarray:
    om2 = float(omega @ omega)
    if om2 < 1e-12 or abs(gamma) < 1e-15:
        return np.eye(3)
    return np.eye(3) + gamma * np.outer(omega, omega) / om2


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
OMEGA_XY = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)


def test_qpg_allocator_kind_and_validation() -> None:
    assert ALLOC_QPG == 5
    alloc = QPGAllocator(0.1)
    assert alloc.kind == ALLOC_QPG
    assert alloc.gamma == 0.1
    np.testing.assert_array_equal(alloc.to_params(), [0.1])
    assert QPGAllocator(-0.5).gamma == -0.5
    for bad in (math.nan, math.inf):
        with pytest.raises(ValueError):
            QPGAllocator(bad)


@pytest.mark.parametrize("gamma", [0.0, 0.1, 3.0])
def test_qpg_unsaturated_three_wheels_tracks_request(gamma: float) -> None:
    tau = np.array([0.3, -0.2, 0.5])
    u, _ = allocate_qpg(tau, EYE, NO_MTQ, NO_B, ONES3, NO_MAX, OMEGA_XY, gamma)
    np.testing.assert_allclose(u, tau, rtol=0.0, atol=1e-10)


def test_qpg_hand_solved_saturation_and_weight_direction() -> None:
    """tau = (2, 0, 0), omega along (1, 1, 0): u = (1, y, 0), y = c / (2 + c), c = 2g + g^2."""
    tau = np.array([2.0, 0.0, 0.0])
    prev = math.inf
    for gamma in (0.0, 0.1, 1.0, 10.0):
        u, _ = allocate_qpg(tau, EYE, NO_MTQ, NO_B, ONES3, NO_MAX, 3.0 * OMEGA_XY, gamma)
        c = 2.0 * gamma + gamma * gamma
        np.testing.assert_allclose(u, [1.0, c / (2.0 + c), 0.0], atol=1e-10)
        if gamma > 0.0:
            assert u[1] > 0.0
        spin_residual = abs(OMEGA_XY @ (u - tau))
        assert spin_residual < prev
        prev = spin_residual
        assert satisfies_kkt(qpg_weight(OMEGA_XY, gamma), EYE, tau, u, ONES3, 1e-10)
    for omega, gamma in ((np.zeros(3), 5.0), (OMEGA_XY, 0.0)):
        u, _ = allocate_qpg(tau, EYE, NO_MTQ, NO_B, ONES3, NO_MAX, omega, gamma)
        np.testing.assert_allclose(u, [1.0, 0.0, 0.0], rtol=0.0, atol=1e-10)


def test_qpg_four_wheel_unique_optima() -> None:
    a_rw = skew_four()
    a = 1.0 / math.sqrt(3.0)
    ones4 = np.ones(4)
    tau_diag = np.full(3, 10.0)
    omega_perp = np.array([1.0, -1.0, 0.0])
    u_d, _ = allocate_qpg(tau_diag, a_rw, NO_MTQ, NO_B, ones4, NO_MAX, omega_perp, 2.0)
    np.testing.assert_allclose(u_d, ones4, rtol=0.0, atol=1e-10)
    assert satisfies_kkt(qpg_weight(omega_perp, 2.0), a_rw, tau_diag, u_d, ones4, 1e-10)
    tau_face = np.array([4.0, 4.0, 0.0])
    for om in (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])):
        u_f, _ = allocate_qpg(tau_face, a_rw, NO_MTQ, NO_B, ones4, NO_MAX, om, 1.5)
        np.testing.assert_allclose(u_f, [1.0, 1.0, -a, 1.0], atol=1e-10)
        assert satisfies_kkt(qpg_weight(om, 1.5), a_rw, tau_face, u_f, ones4, 1e-10)


def test_qpg_single_magnetorquer_projection() -> None:
    """MTQ along x in B = (0, 0, 2e-5), tau = (1, -1, 0) * 1e-5: m = 1 / (2 + c)."""
    a_mtq = np.array([[1.0], [0.0], [0.0]])
    b = np.array([0.0, 0.0, 2e-5])
    tau = np.array([1e-5, -1e-5, 0.0])
    for gamma in (0.0, 1.0):
        _, m = allocate_qpg(tau, NO_MTQ, a_mtq, b, NO_MAX, np.array([10.0]), OMEGA_XY, gamma)
        c = 2.0 * gamma + gamma * gamma
        assert abs(m[0] - 1.0 / (2.0 + c)) <= 1e-12
    _, m_c = allocate_qpg(tau, NO_MTQ, a_mtq, b, NO_MAX, np.array([0.1]), OMEGA_XY, 0.0)
    assert abs(m_c[0] - 0.1) <= 1e-12


def test_qpg_zero_request_returns_zeros() -> None:
    u_rw, u_mtq = allocate_qpg(
        np.zeros(3), EYE, EYE, np.array([1e-5, 0.0, 2e-5]), ONES3, ONES3, OMEGA_XY, 0.1
    )
    assert not np.any(u_rw) and not np.any(u_mtq)


def test_qpg_kkt_on_random_cases() -> None:
    rng = np.random.default_rng(8122026)
    for trial in range(200):
        case = random_case(rng, trial)
        omega = rng.uniform(-1.0, 1.0, 3)
        gamma = 2.5 + 2.0 * rng.uniform(-1.0, 1.0)
        u_rw, u_mtq = allocate_qpg(
            case["tau"], case["a_rw"], case["a_mtq"], case["b_body"],
            case["rw_max"], case["mtq_max"], omega, gamma,
        )
        m = torque_columns(case["a_rw"], case["a_mtq"], case["b_body"])
        assert satisfies_kkt(
            qpg_weight(omega, gamma), m, case["tau"],
            np.concatenate([u_rw, u_mtq]),
            np.concatenate([case["rw_max"], case["mtq_max"]]), 1e-9,
        ), trial


# --- one AttitudeController step: checks the controller passes gamma and the body rate ---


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


def test_qpg_controller_step_matches_hand_solution() -> None:
    """omega = (-1, -1, 0) and goal rate (1, -1, 0) give tau_c = (2, 0, 0). QPG must
    weight along the body rate omega, not the rate error (which is parallel to tau_c and
    would give u_y = 0): u = (1, c/(2 + c), 0) with c = 2 gamma + gamma^2."""
    omega = np.array([-1.0, -1.0, 0.0])
    w_goal = np.array([1.0, -1.0, 0.0])
    for gamma in (1.0, 3.0, 0.5):
        c = 2.0 * gamma + gamma * gamma
        u = _controller_step_wheel_torque(QPGAllocator(gamma), omega, w_goal)
        np.testing.assert_allclose(u, [1.0, c / (2.0 + c), 0.0], rtol=0.0, atol=1e-10)
