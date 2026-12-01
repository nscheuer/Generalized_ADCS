"""Tests for LPAllocator."""

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator import (
    ALLOC_LP,
    LPAllocator,
    allocate_lp,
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
        m = a_mtq @ u_mtq
        tau += np.cross(m, b_body)
    return tau


def test_lp_allocator_kind_and_exact_3rw_3mtq() -> None:
    assert LPAllocator().kind == ALLOC_LP == 2
    a_rw = np.eye(3, dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([2e-5, -1e-5, 3e-5], dtype=np.float64)
    rw_max = np.full(3, 0.1, dtype=np.float64)
    mtq_max = np.full(3, 1.0, dtype=np.float64)
    tau_ref = np.array([0.04, -0.02, 0.03], dtype=np.float64)

    u_rw, u_mtq = allocate_lp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
    tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
    assert np.allclose(tau, tau_ref, atol=1e-10)
    assert np.all(np.abs(u_rw) <= rw_max + 1e-12)
    assert np.all(np.abs(u_mtq) <= mtq_max + 1e-12)


def test_lp_allocator_underactuated_1rw_3mtq() -> None:
    a_rw = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 4e-5], dtype=np.float64)
    rw_max = np.array([0.05], dtype=np.float64)
    mtq_max = np.full(3, 2.0, dtype=np.float64)
    tau_ref = np.array([3e-5, -4e-5, 0.02], dtype=np.float64)

    u_rw, u_mtq = allocate_lp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
    tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
    assert np.allclose(tau, tau_ref, atol=1e-11)
    assert abs(u_rw[0]) <= rw_max[0] + 1e-12
    assert np.all(np.abs(u_mtq) <= mtq_max + 1e-12)


def test_lp_allocator_preserves_direction_on_saturation() -> None:
    a_rw = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 4e-5], dtype=np.float64)
    rw_max = np.array([0.01], dtype=np.float64)
    mtq_max = np.full(3, 1.0, dtype=np.float64)
    # z-torque exceeds rw_max (0.01), x/y torque can be provided by MTQs
    tau_ref = np.array([2e-5, 1e-5, 0.05], dtype=np.float64)

    u_rw, u_mtq = allocate_lp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
    tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
    t_scale = np.linalg.norm(tau) / np.linalg.norm(tau_ref)
    assert 0.0 < t_scale < 1.0
    assert np.allclose(tau, t_scale * tau_ref, atol=1e-11)
    assert np.isclose(tau[2], 0.01, atol=1e-10)


def test_lp_allocator_returns_zero_when_infeasible_or_zero_ref() -> None:
    # 3 MTQs only (0 RWs) cannot produce torque parallel to B
    a_rw = np.zeros((3, 0), dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 3e-5], dtype=np.float64)
    rw_max = np.zeros(0, dtype=np.float64)
    mtq_max = np.full(3, 1.0, dtype=np.float64)

    u_rw, u_mtq = allocate_lp(
        np.array([1e-5, 0.0, 1e-5]), a_rw, a_mtq, b_body, rw_max, mtq_max
    )
    assert u_rw.size == 0
    assert np.allclose(u_mtq, 0.0, atol=1e-14)

    # Zero reference torque -> zero commands
    a_rw_3 = np.eye(3, dtype=np.float64)
    u_rw2, u_mtq2 = allocate_lp(
        np.zeros(3), a_rw_3, a_mtq, b_body, np.full(3, 0.1), mtq_max
    )
    assert np.allclose(u_rw2, 0.0, atol=1e-14)
    assert np.allclose(u_mtq2, 0.0, atol=1e-14)
