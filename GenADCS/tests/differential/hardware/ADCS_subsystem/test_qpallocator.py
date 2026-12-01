"""Differential tests for QPAllocator and allocate_qp across Python, C++, and Rust."""

from importlib import import_module
from typing import Any

import numpy as np


def _alloc_modules(adcs_backends: dict[str, Any]) -> dict[str, Any]:
    return {
        name: import_module(f"{api.__name__}.controllers.allocator")
        for name, api in adcs_backends.items()
    }


def test_qp_allocator_matches_across_backends(adcs_backends: dict[str, Any]) -> None:
    mods = _alloc_modules(adcs_backends)

    cases = [
        # 3 RW + 3 MTQ exact
        (
            np.array([0.04, -0.02, 0.03], dtype=np.float64),
            np.eye(3, dtype=np.float64),
            np.eye(3, dtype=np.float64),
            np.array([2e-5, -1e-5, 3e-5], dtype=np.float64),
            np.full(3, 0.1, dtype=np.float64),
            np.full(3, 1.0, dtype=np.float64),
        ),
        # Underactuated 1 RW + 3 MTQ exact
        (
            np.array([3e-5, -4e-5, 0.02], dtype=np.float64),
            np.array([[0.0], [0.0], [1.0]], dtype=np.float64),
            np.eye(3, dtype=np.float64),
            np.array([0.0, 0.0, 4e-5], dtype=np.float64),
            np.array([0.05], dtype=np.float64),
            np.full(3, 2.0, dtype=np.float64),
        ),
        # Saturated 1 RW + 3 MTQ
        (
            np.array([2e-5, 1e-5, 0.05], dtype=np.float64),
            np.array([[0.0], [0.0], [1.0]], dtype=np.float64),
            np.eye(3, dtype=np.float64),
            np.array([0.0, 0.0, 4e-5], dtype=np.float64),
            np.array([0.01], dtype=np.float64),
            np.full(3, 1.0, dtype=np.float64),
        ),
        # Infeasible direction 0 RW + 3 MTQ (projects onto xy-plane)
        (
            np.array([1e-5, -5e-6, 1e-5], dtype=np.float64),
            np.zeros((3, 0), dtype=np.float64),
            np.eye(3, dtype=np.float64),
            np.array([0.0, 0.0, 3e-5], dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.full(3, 1.0, dtype=np.float64),
        ),
    ]

    for tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max in cases:
        outputs = {
            name: mod.allocate_qp(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
            for name, mod in mods.items()
        }
        ref_rw, ref_mtq = outputs["python"]
        for name in ("cpp", "rust"):
            u_rw, u_mtq = outputs[name]
            assert np.allclose(u_rw, ref_rw, atol=1e-12, rtol=1e-12), name
            assert np.allclose(u_mtq, ref_mtq, atol=1e-12, rtol=1e-12), name
