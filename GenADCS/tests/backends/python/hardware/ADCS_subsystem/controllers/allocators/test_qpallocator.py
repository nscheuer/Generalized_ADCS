"""Tests for QPAllocator."""

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator import (
    ALLOC_QP,
    QPAllocator,
    allocate_lp,
    allocate_qp,
)


def _achieved_torque(
    a_rw: np.ndarray,
    a_mtq: np.ndarray,
    b_body: np.ndarray,
    u_rw: np.ndarray,
    u_mtq: np.ndarray,
) -> np.ndarray:
    tau = np.zeros(3, dtype=np.float64)
    if a_rw.shape[1] > 0:
        tau += a_rw @ u_rw
    if a_mtq.shape[1] > 0:
        tau += np.cross(a_mtq @ u_mtq, b_body)
    return tau


def test_qp_allocator_kind_and_exact_3rw_3mtq() -> None:
    assert QPAllocator().kind == ALLOC_QP == 3
    a_rw = np.eye(3, dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([2e-5, -1e-5, 3e-5], dtype=np.float64)
    rw_max = np.full(3, 0.1, dtype=np.float64)
    mtq_max = np.full(3, 1.0, dtype=np.float64)
    tau_ref = np.array([0.04, -0.02, 0.03], dtype=np.float64)

    u_rw, u_mtq = allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
    tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
    assert np.allclose(tau, tau_ref, atol=1e-10)
    assert np.all(np.abs(u_rw) <= rw_max + 1e-12)
    assert np.all(np.abs(u_mtq) <= mtq_max + 1e-12)


def test_qp_allocator_underactuated_1rw_3mtq_exact() -> None:
    a_rw = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 4e-5], dtype=np.float64)
    rw_max = np.array([0.05], dtype=np.float64)
    mtq_max = np.full(3, 2.0, dtype=np.float64)
    tau_ref = np.array([3e-5, -4e-5, 0.02], dtype=np.float64)

    u_rw, u_mtq = allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
    tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
    assert np.allclose(tau, tau_ref, atol=1e-10)


def test_qp_allocator_minimizes_l2_error_on_saturation() -> None:
    a_rw = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 4e-5], dtype=np.float64)
    rw_max = np.array([0.01], dtype=np.float64)
    mtq_max = np.full(3, 1.0, dtype=np.float64)
    tau_ref = np.array([2e-5, 1e-5, 0.05], dtype=np.float64)

    u_rw_qp, u_mtq_qp = allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
    u_rw_lp, u_mtq_lp = allocate_lp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
    tau_qp = _achieved_torque(a_rw, a_mtq, b_body, u_rw_qp, u_mtq_qp)
    tau_lp = _achieved_torque(a_rw, a_mtq, b_body, u_rw_lp, u_mtq_lp)

    # QP matches x, y, and saturates z at 0.01 -> smaller L2 error than LP
    assert np.allclose(tau_qp, np.array([2e-5, 1e-5, 0.01]), atol=1e-10)
    assert np.linalg.norm(tau_qp - tau_ref) < np.linalg.norm(tau_lp - tau_ref)


def test_qp_allocator_projects_infeasible_direction_and_handles_zero() -> None:
    # 3 MTQs only (0 RWs) with B along z -> projects onto xy-plane
    a_rw = np.zeros((3, 0), dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 3e-5], dtype=np.float64)
    rw_max = np.zeros(0, dtype=np.float64)
    mtq_max = np.full(3, 1.0, dtype=np.float64)

    u_rw, u_mtq = allocate_qp(
        np.array([1e-5, -5e-6, 1e-5]), a_rw, a_mtq, b_body, rw_max, mtq_max
    )
    tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
    assert u_rw.size == 0
    assert np.allclose(tau, np.array([1e-5, -5e-6, 0.0]), atol=1e-12)

    u_rw2, u_mtq2 = allocate_qp(
        np.zeros(3), np.eye(3), a_mtq, b_body, np.full(3, 0.1), mtq_max
    )
    assert np.allclose(u_rw2, 0.0, atol=1e-14)
    assert np.allclose(u_mtq2, 0.0, atol=1e-14)
