"""Tests for QPAllocator."""

import math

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


def _pyramid_axes() -> np.ndarray:
    """4-RW pyramid spin axes as columns, tilt acos(1/sqrt(3)) so A A^T = (4/3) I."""
    s = math.sqrt(2.0 / 3.0)
    c = 1.0 / math.sqrt(3.0)
    return np.array(
        [[s, 0.0, -s, 0.0], [0.0, s, 0.0, -s], [c, c, c, c]], dtype=np.float64
    )


def _least_effort(a_full: np.ndarray, u_max: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Closed-form min ||u / u_max||^2 s.t. A u = tau (valid when no limit binds)."""
    d2 = np.diag(u_max * u_max)
    return d2 @ a_full.T @ np.linalg.solve(a_full @ d2 @ a_full.T, tau)


def test_qp_allocator_least_effort_on_redundant_4rw_pyramid() -> None:
    # Four wheels, three axes: many commands give the same torque. The QP must
    # return the unique least-effort one. With equal limits that is the
    # pseudo-inverse, here (3/4) A^T tau because A A^T = (4/3) I.
    a_rw = _pyramid_axes()
    a_mtq = np.zeros((3, 0), dtype=np.float64)
    b_body = np.zeros(3, dtype=np.float64)
    tau_ref = np.array([0.008, -0.006, 0.010], dtype=np.float64)

    rw_max = np.full(4, 0.02, dtype=np.float64)
    u_rw, _ = allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, np.zeros(0))
    np.testing.assert_allclose(u_rw, 0.75 * a_rw.T @ tau_ref, rtol=0.0, atol=1e-12)

    # Unequal limits: effort is weighted by the limits, u = D^2 A^T (A D^2 A^T)^-1 tau.
    rw_max = np.array([0.02, 0.02, 0.01, 0.03], dtype=np.float64)
    u_rw, _ = allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, np.zeros(0))
    np.testing.assert_allclose(
        u_rw, _least_effort(a_rw, rw_max, tau_ref), rtol=0.0, atol=1e-12
    )


def test_qp_allocator_least_effort_on_4rw_pyramid_with_mtqs() -> None:
    a_rw = _pyramid_axes()
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([2.1e-5, -1.3e-5, 3.4e-5], dtype=np.float64)
    rw_max = np.full(4, 0.02, dtype=np.float64)
    mtq_max = np.full(3, 0.5, dtype=np.float64)
    tau_ref = np.array([0.008, -0.006, 0.010], dtype=np.float64)

    u_rw, u_mtq = allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
    a_full = np.hstack([a_rw, np.cross(a_mtq.T, b_body).T])
    expected = _least_effort(a_full, np.concatenate([rw_max, mtq_max]), tau_ref)
    np.testing.assert_allclose(u_rw, expected[:4], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(u_mtq, expected[4:], rtol=0.0, atol=1e-12)


def test_qp_allocator_least_effort_with_one_limit_binding() -> None:
    # The unconstrained least-effort split wants 0.0218 on wheel 2 (limit 0.02), so
    # wheel 2 sits at its limit and the other three wheels make up the rest exactly:
    # A_f u_f = tau - 0.02 a_2.
    a_rw = _pyramid_axes()
    rw_max = np.array([0.02, 0.02, 0.01, 0.03], dtype=np.float64)
    tau_ref = np.array([0.01, 0.02, 0.02], dtype=np.float64)

    u_free = np.linalg.solve(a_rw[:, [0, 2, 3]], tau_ref - 0.02 * a_rw[:, 1])
    expected = np.array([u_free[0], 0.02, u_free[1], u_free[2]])

    u_rw, _ = allocate_qp(
        tau_ref, a_rw, np.zeros((3, 0)), np.zeros(3), rw_max, np.zeros(0)
    )
    np.testing.assert_allclose(u_rw, expected, rtol=0.0, atol=1e-12)


def test_qp_allocator_effort_term_does_not_shrink_mtq_torque_at_large_demand() -> None:
    # One z wheel + 3 MTQ, B along z, demand 1000x the wheel limit. The wheel
    # saturates and the MTQs give the x/y torque exactly, with
    # m = (-tau_y / B_z, tau_x / B_z, 0).
    a_rw = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 5e-5], dtype=np.float64)
    tau_ref = np.array([2e-6, -1e-6, 5.0], dtype=np.float64)

    u_rw, u_mtq = allocate_qp(
        tau_ref, a_rw, a_mtq, b_body, np.array([5e-3]), np.full(3, 0.2)
    )
    np.testing.assert_allclose(u_rw, [5e-3], rtol=0.0, atol=1e-15)
    m_expected = np.array([-tau_ref[1] / b_body[2], tau_ref[0] / b_body[2], 0.0])
    np.testing.assert_allclose(u_mtq, m_expected, rtol=0.0, atol=1e-7)
    tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
    assert np.linalg.norm(tau[:2] - tau_ref[:2]) <= 1e-6 * np.linalg.norm(tau_ref[:2])


def test_qp_allocator_mtq_only_puts_no_dipole_along_b_at_large_demand() -> None:
    # MTQ only, demand mostly along B (about 150x what the MTQs can make). Only the
    # part of tau normal to B is reachable; the least-effort dipole for it is
    # m = (B x tau) / |B|^2, with nothing along B.
    b_body = np.array([2.1e-5, -1.3e-5, 3.4e-5], dtype=np.float64)
    b_hat = b_body / np.linalg.norm(b_body)
    perp = np.cross(b_hat, [1.0, 0.0, 0.0])
    tau_ref = 2e-6 * perp / np.linalg.norm(perp) + 1e-3 * b_hat

    _, u_mtq = allocate_qp(
        tau_ref,
        np.zeros((3, 0)),
        np.eye(3, dtype=np.float64),
        b_body,
        np.zeros(0),
        np.full(3, 0.2),
    )
    m_expected = np.cross(b_body, tau_ref) / (b_body @ b_body)
    np.testing.assert_allclose(u_mtq, m_expected, rtol=0.0, atol=1e-10)


def _rotated_mtq_axes() -> np.ndarray:
    """MTQ frame rotated by Rz(0.5) Rx(0.9), so the columns a_j x B are not exact."""
    cp, sp = math.cos(0.5), math.sin(0.5)
    c, s = math.cos(0.9), math.sin(0.9)
    return np.array(
        [[cp, -sp * c, sp * s], [sp, cp * c, -cp * s], [0.0, s, c]], dtype=np.float64
    )


def _least_effort_dipole_normal_to_b(
    a_mtq: np.ndarray, m_max: np.ndarray, b_body: np.ndarray, tau: np.ndarray
) -> np.ndarray:
    """Closed-form least-effort dipole (min sum (m_j / m_max_j)^2) for tau normal to B.

    m = D K^T (K K^T + tr(K K^T) bh bh^T)^-1 P tau with K = [a_j x B m_max_j]. K K^T has
    rank 2 and range normal to B; the added term only fills the direction along B.
    """
    bh = b_body / np.linalg.norm(b_body)
    k = np.cross(a_mtq.T, b_body).T * m_max
    kkt = k @ k.T
    tau_perp = tau - bh * (bh @ tau)
    m = kkt + np.trace(kkt) * np.outer(bh, bh)
    return m_max * (k.T @ np.linalg.solve(m, tau_perp))


def test_qp_allocator_rotated_mtqs_put_no_dipole_along_b_at_large_demand() -> None:
    # Rotated MTQ frame and unequal limits, demand along B about 300x what the MTQs
    # can make, without and with one saturated wheel. The MTQ columns are normal to
    # B only up to rounding; the command must still be the least-effort dipole for
    # the torque normal to B.
    a_mtq = _rotated_mtq_axes()
    mtq_max = np.array([0.2, 0.1, 0.05], dtype=np.float64)
    b_body = np.array([2.1e-5, -1.3e-5, 3.4e-5], dtype=np.float64)
    b_hat = b_body / np.linalg.norm(b_body)
    perp = np.cross(b_hat, [1.0, 0.0, 0.0])
    tau_ref = 1e-6 * perp / np.linalg.norm(perp) + 2.5e-3 * b_hat

    _, u_mtq = allocate_qp(
        tau_ref, np.zeros((3, 0)), a_mtq, b_body, np.zeros(0), mtq_max
    )
    np.testing.assert_allclose(
        u_mtq,
        _least_effort_dipole_normal_to_b(a_mtq, mtq_max, b_body, tau_ref),
        rtol=0.0,
        atol=1e-10,
    )

    # A 4 uN m wheel mostly along B saturates; the MTQs cancel the rest.
    a_w = np.array([0.3, -0.2, 0.9], dtype=np.float64)
    a_w /= np.linalg.norm(a_w)
    u_rw, u_mtq = allocate_qp(
        tau_ref, a_w.reshape(3, 1), a_mtq, b_body, np.array([4e-6]), mtq_max
    )
    np.testing.assert_allclose(u_rw, [4e-6], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        u_mtq,
        _least_effort_dipole_normal_to_b(a_mtq, mtq_max, b_body, tau_ref - 4e-6 * a_w),
        rtol=0.0,
        atol=1e-10,
    )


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
