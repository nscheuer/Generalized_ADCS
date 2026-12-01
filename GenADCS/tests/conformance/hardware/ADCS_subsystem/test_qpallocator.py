"""Conformance tests for QPAllocator and allocate_qp across all backends."""

from importlib import import_module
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
