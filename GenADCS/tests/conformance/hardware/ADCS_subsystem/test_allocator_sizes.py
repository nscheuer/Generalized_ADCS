"""Conformance: every backend's allocators reject mismatched sizes with ValueError."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest


def _alloc_module(adcs_api: Any) -> Any:
    return import_module(f"{adcs_api.__name__}.controllers.allocator")


# Four wheels. Only the sizes are checked, so any 4 x 3 a_pinv will do.
A_PINV = np.ones((4, 3))
NULL_PROJ = np.eye(4)
NULL_BASIS = np.ones((4, 1))
U_0 = np.zeros(4)
MAX_TORQUE = np.full(4, 1e-3)
TAU = np.array([1e-4, -2e-4, 3e-4])
B_BODY = np.array([1e-5, 2e-5, 3e-5])


def _rejects(call: Any, arg: str) -> None:
    # ValueError is an Exception, so callers' `except Exception` sees it.
    with pytest.raises(ValueError, match=arg):
        call()


def test_wheel_allocators_reject_mismatched_sizes_conformance(adcs_api: Any) -> None:
    l2 = _alloc_module(adcs_api).allocate_l2
    linf = _alloc_module(adcs_api).allocate_linfinity
    mt_short = MAX_TORQUE[:1].copy()
    pinv_4x2 = A_PINV[:, :2].copy()
    proj_2x4 = NULL_PROJ[:2].copy()
    u_0_short = U_0[:2].copy()
    basis_2x1 = NULL_BASIS[:2].copy()
    _rejects(lambda: l2(TAU, A_PINV, NULL_PROJ, U_0, mt_short), "max_torque")
    _rejects(lambda: l2(TAU, pinv_4x2, NULL_PROJ, U_0, MAX_TORQUE), "a_pinv")
    _rejects(lambda: l2(TAU, A_PINV, proj_2x4, U_0, MAX_TORQUE), "null_proj")
    _rejects(lambda: l2(TAU, A_PINV, NULL_PROJ, u_0_short, MAX_TORQUE), "null_proj")
    _rejects(
        lambda: linf(TAU, A_PINV, NULL_BASIS, NULL_PROJ, U_0, mt_short), "max_torque"
    )
    _rejects(
        lambda: linf(TAU, A_PINV, basis_2x1, NULL_PROJ, U_0, MAX_TORQUE), "null_basis"
    )


@pytest.mark.parametrize("name", ["allocate_lp", "allocate_qp"])
def test_combined_allocators_reject_mismatched_sizes_conformance(
    adcs_api: Any, name: str
) -> None:
    allocate = getattr(_alloc_module(adcs_api), name)
    a_rw = np.eye(3)
    a_mtq = np.eye(3)
    rw_max = np.full(3, 1e-3)
    mtq_max = np.full(3, 0.2)
    short = rw_max[:1].copy()
    none = np.zeros(0)
    a_2x3 = np.eye(3)[:2].copy()
    _rejects(
        lambda: allocate(TAU, a_rw, a_mtq, B_BODY, short, mtq_max), "rw_max_torque"
    )
    _rejects(lambda: allocate(TAU, a_rw, a_mtq, B_BODY, rw_max, none), "mtq_max_dipole")
    _rejects(lambda: allocate(TAU, a_2x3, a_mtq, B_BODY, rw_max, mtq_max), "a_rw")
    _rejects(lambda: allocate(TAU, a_rw, a_2x3, B_BODY, rw_max, mtq_max), "a_mtq")


def test_allocators_accept_consistent_sizes_conformance(adcs_api: Any) -> None:
    # Three orthogonal wheels with a_pinv = I and no null space: the L2 and LP
    # commands are tau itself, inside the 1e-3 limits.
    m = _alloc_module(adcs_api)
    eye3 = np.eye(3)
    u_l2 = m.allocate_l2(TAU, eye3, np.zeros((3, 3)), np.zeros(3), np.full(3, 1e-3))
    np.testing.assert_allclose(u_l2, TAU, rtol=0.0, atol=1e-15)
    # Wheels only, as the controller calls LP/QP when magnetorquers dump momentum.
    u_lp, u_mtq = m.allocate_lp(
        TAU, eye3, np.zeros((3, 0)), B_BODY, np.full(3, 1e-3), np.zeros(0)
    )
    np.testing.assert_allclose(u_lp, TAU, rtol=0.0, atol=1e-12)
    assert np.asarray(u_mtq).size == 0
