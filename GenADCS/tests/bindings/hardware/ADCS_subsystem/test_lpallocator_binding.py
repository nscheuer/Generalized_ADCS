"""Python binding behavior for native LPAllocator and allocate_lp."""

from importlib import import_module
from typing import Any

import numpy as np


def test_lp_allocator_binding_types_and_shapes(
    subsystem_backend: Any, subsystem_backend_name: str
) -> None:
    alloc_mod = import_module(
        f"GenADCS.backends.{subsystem_backend_name}.hardware.ADCS_subsystem.controllers.allocator"
    )
    alloc = subsystem_backend.LPAllocator()
    assert alloc.kind == 2
    assert isinstance(alloc, subsystem_backend.Allocator)
    assert alloc_mod.LPAllocator().kind == 2

    a_rw = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 4e-5], dtype=np.float64)
    rw_max = np.array([0.05], dtype=np.float64)
    mtq_max = np.full(3, 2.0, dtype=np.float64)
    tau_ref = np.array([2e-5, -1e-5, 0.02], dtype=np.float64)

    u_rw, u_mtq = alloc_mod.allocate_lp(
        tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max
    )
    assert isinstance(u_rw, np.ndarray)
    assert isinstance(u_mtq, np.ndarray)
    assert u_rw.shape == (1,)
    assert u_mtq.shape == (3,)
    assert u_rw.dtype == np.float64
    assert u_mtq.dtype == np.float64
