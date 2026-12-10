"""Conformance tests for QPAllocator and allocate_qp across all backends."""

from importlib import import_module
import math
from typing import Any

import numpy as np


def _alloc_module(adcs_api: Any) -> Any:
    return import_module(f"{adcs_api.__name__}.controllers.allocator")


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


def test_qp_allocator_kind_conformance(adcs_api: Any) -> None:
    assert adcs_api.QPAllocator().kind == 3


def test_qp_allocator_underactuated_and_saturation_conformance(adcs_api: Any) -> None:
    alloc_mod = _alloc_module(adcs_api)
    a_rw = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 4e-5], dtype=np.float64)
    rw_max = np.array([0.01], dtype=np.float64)
    mtq_max = np.full(3, 1.0, dtype=np.float64)

    # Feasible exact case
    tau_exact = np.array([2e-5, -1e-5, 0.005], dtype=np.float64)
    u_rw, u_mtq = alloc_mod.allocate_qp(
        tau_exact, a_rw, a_mtq, b_body, rw_max, mtq_max
    )
    tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
    assert np.allclose(tau, tau_exact, atol=1e-10)
    assert np.all(np.abs(u_rw) <= rw_max + 1e-12)
    assert np.all(np.abs(u_mtq) <= mtq_max + 1e-12)

    # Saturated L2-error-minimizing case
    tau_sat = np.array([2e-5, 1e-5, 0.05], dtype=np.float64)
    u_rw_s, u_mtq_s = alloc_mod.allocate_qp(
        tau_sat, a_rw, a_mtq, b_body, rw_max, mtq_max
    )
    tau_s = _achieved_torque(a_rw, a_mtq, b_body, u_rw_s, u_mtq_s)
    assert np.allclose(tau_s, np.array([2e-5, 1e-5, 0.01]), atol=1e-10)


def test_qp_allocator_projects_infeasible_direction_conformance(adcs_api: Any) -> None:
    alloc_mod = _alloc_module(adcs_api)
    a_rw = np.zeros((3, 0), dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 3e-5], dtype=np.float64)
    rw_max = np.zeros(0, dtype=np.float64)
    mtq_max = np.full(3, 1.0, dtype=np.float64)

    u_rw, u_mtq = alloc_mod.allocate_qp(
        np.array([1e-5, -5e-6, 1e-5]), a_rw, a_mtq, b_body, rw_max, mtq_max
    )
    tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
    assert u_rw.size == 0
    assert np.allclose(tau, np.array([1e-5, -5e-6, 0.0]), atol=1e-12)


def test_qp_allocator_least_effort_on_4rw_pyramid_conformance(adcs_api: Any) -> None:
    """Redundant wheels: every backend returns the unique least-effort command."""
    alloc_mod = _alloc_module(adcs_api)
    # Pyramid tilted acos(1/sqrt(3)), so A A^T = (4/3) I.
    s = math.sqrt(2.0 / 3.0)
    c = 1.0 / math.sqrt(3.0)
    a_rw = np.array(
        [[s, 0.0, -s, 0.0], [0.0, s, 0.0, -s], [c, c, c, c]], dtype=np.float64
    )
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([2.1e-5, -1.3e-5, 3.4e-5], dtype=np.float64)
    rw_max = np.full(4, 0.02, dtype=np.float64)
    mtq_max = np.full(3, 0.5, dtype=np.float64)
    tau_ref = np.array([0.008, -0.006, 0.010], dtype=np.float64)

    # Closed form, no limit binds: min ||u / u_max||^2 s.t. A u = tau.
    a_full = np.hstack([a_rw, np.cross(a_mtq.T, b_body).T])
    d2 = np.diag(np.concatenate([rw_max, mtq_max]) ** 2)
    expected = d2 @ a_full.T @ np.linalg.solve(a_full @ d2 @ a_full.T, tau_ref)

    u_rw, u_mtq = alloc_mod.allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
    np.testing.assert_allclose(u_rw, expected[:4], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(u_mtq, expected[4:], rtol=0.0, atol=1e-12)


def test_qp_allocator_least_effort_with_one_limit_binding_conformance(
    adcs_api: Any,
) -> None:
    """Wheel 2 binds; the other three wheels make up the torque exactly."""
    alloc_mod = _alloc_module(adcs_api)
    s = math.sqrt(2.0 / 3.0)
    c = 1.0 / math.sqrt(3.0)
    a_rw = np.array(
        [[s, 0.0, -s, 0.0], [0.0, s, 0.0, -s], [c, c, c, c]], dtype=np.float64
    )
    rw_max = np.array([0.02, 0.02, 0.01, 0.03], dtype=np.float64)
    tau_ref = np.array([0.01, 0.02, 0.02], dtype=np.float64)

    # The unconstrained least-effort split wants 0.0218 on wheel 2 (limit 0.02).
    u_free = np.linalg.solve(a_rw[:, [0, 2, 3]], tau_ref - 0.02 * a_rw[:, 1])
    expected = np.array([u_free[0], 0.02, u_free[1], u_free[2]])

    u_rw, _ = alloc_mod.allocate_qp(
        tau_ref, a_rw, np.zeros((3, 0)), np.zeros(3), rw_max, np.zeros(0)
    )
    np.testing.assert_allclose(u_rw, expected, rtol=0.0, atol=1e-12)


def test_qp_allocator_mtq_torque_at_large_demand_conformance(adcs_api: Any) -> None:
    """One z wheel + 3 MTQ, demand 1000x the wheel limit: x/y torque stays exact."""
    alloc_mod = _alloc_module(adcs_api)
    a_rw = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 5e-5], dtype=np.float64)
    tau_ref = np.array([2e-6, -1e-6, 5.0], dtype=np.float64)

    u_rw, u_mtq = alloc_mod.allocate_qp(
        tau_ref, a_rw, a_mtq, b_body, np.array([5e-3]), np.full(3, 0.2)
    )
    # The wheel saturates; with B along z, m = (-tau_y / B_z, tau_x / B_z, 0).
    np.testing.assert_allclose(u_rw, [5e-3], rtol=0.0, atol=1e-15)
    m_expected = np.array([-tau_ref[1] / b_body[2], tau_ref[0] / b_body[2], 0.0])
    np.testing.assert_allclose(u_mtq, m_expected, rtol=0.0, atol=1e-7)
    tau = _achieved_torque(a_rw, a_mtq, b_body, np.asarray(u_rw), np.asarray(u_mtq))
    assert np.linalg.norm(tau[:2] - tau_ref[:2]) <= 1e-6 * np.linalg.norm(tau_ref[:2])


def test_qp_allocator_mtq_only_large_demand_along_b_conformance(adcs_api: Any) -> None:
    """MTQ only, demand mostly along B: no dipole along B on any backend."""
    alloc_mod = _alloc_module(adcs_api)
    b_body = np.array([2.1e-5, -1.3e-5, 3.4e-5], dtype=np.float64)
    b_hat = b_body / np.linalg.norm(b_body)
    perp = np.cross(b_hat, [1.0, 0.0, 0.0])
    tau_ref = 2e-6 * perp / np.linalg.norm(perp) + 1e-3 * b_hat

    _, u_mtq = alloc_mod.allocate_qp(
        tau_ref,
        np.zeros((3, 0)),
        np.eye(3, dtype=np.float64),
        b_body,
        np.zeros(0),
        np.full(3, 0.2),
    )
    # Least-effort dipole for the reachable part of tau (normal to B).
    m_expected = np.cross(b_body, tau_ref) / (b_body @ b_body)
    np.testing.assert_allclose(u_mtq, m_expected, rtol=0.0, atol=1e-10)


def test_qp_allocator_rotated_mtqs_large_demand_along_b_conformance(
    adcs_api: Any,
) -> None:
    """Rotated MTQ frame, unequal limits, demand along B: least-effort dipole."""
    alloc_mod = _alloc_module(adcs_api)
    # MTQ frame rotated by Rz(0.5) Rx(0.9), so the columns a_j x B are not exact.
    cp, sp = math.cos(0.5), math.sin(0.5)
    c, s = math.cos(0.9), math.sin(0.9)
    a_mtq = np.array(
        [[cp, -sp * c, sp * s], [sp, cp * c, -cp * s], [0.0, s, c]], dtype=np.float64
    )
    mtq_max = np.array([0.2, 0.1, 0.05], dtype=np.float64)
    b_body = np.array([2.1e-5, -1.3e-5, 3.4e-5], dtype=np.float64)
    b_hat = b_body / np.linalg.norm(b_body)
    perp = np.cross(b_hat, [1.0, 0.0, 0.0])
    tau_ref = 1e-6 * perp / np.linalg.norm(perp) + 2.5e-3 * b_hat  # ~300x the MTQs

    # Closed form for the torque normal to B: m = D K^T (K K^T + tr(K K^T) bh bh^T)^-1
    # P tau, K = [a_j x B m_max_j] (rank 2, range normal to B).
    k = np.cross(a_mtq.T, b_body).T * mtq_max
    kkt = k @ k.T
    m_inv = np.linalg.inv(kkt + np.trace(kkt) * np.outer(b_hat, b_hat))

    def expected(tau: np.ndarray) -> np.ndarray:
        return mtq_max * (k.T @ m_inv @ (tau - b_hat * (b_hat @ tau)))

    _, u_mtq = alloc_mod.allocate_qp(
        tau_ref, np.zeros((3, 0)), a_mtq, b_body, np.zeros(0), mtq_max
    )
    np.testing.assert_allclose(u_mtq, expected(tau_ref), rtol=0.0, atol=1e-10)

    # A 4 uN m wheel mostly along B saturates; the MTQs cancel the rest.
    a_w = np.array([0.3, -0.2, 0.9], dtype=np.float64)
    a_w /= np.linalg.norm(a_w)
    u_rw, u_mtq = alloc_mod.allocate_qp(
        tau_ref, a_w.reshape(3, 1), a_mtq, b_body, np.array([4e-6]), mtq_max
    )
    np.testing.assert_allclose(u_rw, [4e-6], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        u_mtq, expected(tau_ref - 4e-6 * a_w), rtol=0.0, atol=1e-10
    )
