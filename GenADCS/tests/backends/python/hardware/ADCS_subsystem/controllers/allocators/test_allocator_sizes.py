"""Input-size checks for the Python allocator kernels."""

from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator import (
    allocate_l2,
    allocate_linfinity,
    allocate_lp,
    allocate_qp,
    desaturate_nullspace,
)

# Four wheels. Only the sizes are checked, so any 4 x 3 a_pinv will do.
A_PINV = np.ones((4, 3))
NULL_PROJ = np.eye(4)
NULL_BASIS = np.ones((4, 1))
U_0 = np.zeros(4)
MAX_TORQUE = np.full(4, 1e-3)
TAU = np.array([1e-4, -2e-4, 3e-4])


@pytest.mark.parametrize(
    ("a_pinv", "null_proj", "u_0", "max_torque", "arg"),
    [
        (A_PINV, NULL_PROJ, U_0, MAX_TORQUE[:1].copy(), "max_torque"),
        (A_PINV[:, :2].copy(), NULL_PROJ, U_0, MAX_TORQUE, "a_pinv"),
        (A_PINV, NULL_PROJ[:2].copy(), U_0, MAX_TORQUE, "null_proj"),
        (A_PINV, NULL_PROJ, U_0[:2].copy(), MAX_TORQUE, "null_proj"),
    ],
)
def test_l2_and_linfinity_reject_mismatched_sizes(
    a_pinv: np.ndarray,
    null_proj: np.ndarray,
    u_0: np.ndarray,
    max_torque: np.ndarray,
    arg: str,
) -> None:
    with pytest.raises(ValueError, match=arg):
        allocate_l2(TAU, a_pinv, null_proj, u_0, max_torque)
    with pytest.raises(ValueError, match=arg):
        allocate_linfinity(TAU, a_pinv, NULL_BASIS, null_proj, u_0, max_torque)


def test_null_basis_rows_are_checked() -> None:
    basis_2x1 = NULL_BASIS[:2].copy()
    u_rw = np.zeros(4)
    with pytest.raises(ValueError, match="null_basis"):
        allocate_linfinity(TAU, A_PINV, basis_2x1, NULL_PROJ, U_0, MAX_TORQUE)
    with pytest.raises(ValueError, match="null_basis"):
        desaturate_nullspace(u_rw, basis_2x1, NULL_PROJ, U_0, MAX_TORQUE)
    with pytest.raises(ValueError, match="max_torque"):
        desaturate_nullspace(u_rw, NULL_BASIS, NULL_PROJ, U_0, MAX_TORQUE[:1].copy())


@pytest.mark.parametrize("allocate", [allocate_lp, allocate_qp])
def test_lp_and_qp_reject_mismatched_sizes(allocate: Any) -> None:
    a_rw = np.eye(3)
    a_mtq = np.eye(3)
    b_body = np.array([1e-5, 2e-5, 3e-5])
    rw_max = np.full(3, 1e-3)
    mtq_max = np.full(3, 0.2)
    with pytest.raises(ValueError, match="rw_max_torque"):
        allocate(TAU, a_rw, a_mtq, b_body, rw_max[:1].copy(), mtq_max)
    with pytest.raises(ValueError, match="mtq_max_dipole"):
        allocate(TAU, a_rw, a_mtq, b_body, rw_max, np.zeros(0))
    with pytest.raises(ValueError, match="a_rw"):
        allocate(TAU, a_rw[:2].copy(), a_mtq, b_body, rw_max, mtq_max)
    with pytest.raises(ValueError, match="a_mtq"):
        allocate(TAU, a_rw, a_mtq[:2].copy(), b_body, rw_max, mtq_max)
    with pytest.raises(ValueError, match="b_body"):
        allocate(TAU, a_rw, a_mtq, b_body[:2].copy(), rw_max, mtq_max)


def test_allocators_accept_consistent_sizes() -> None:
    # Three orthogonal wheels with a_pinv = I and no null space: the L2 and LP
    # commands are tau itself, inside the 1e-3 limits.
    eye3 = np.eye(3)
    u_l2 = allocate_l2(TAU, eye3, np.zeros((3, 3)), np.zeros(3), np.full(3, 1e-3))
    np.testing.assert_allclose(u_l2, TAU, rtol=0.0, atol=1e-15)
    # Wheels only, as the controller calls LP/QP when magnetorquers dump momentum.
    b_body = np.array([1e-5, 2e-5, 3e-5])
    u_lp, u_mtq = allocate_lp(
        TAU, eye3, np.zeros((3, 0)), b_body, np.full(3, 1e-3), np.zeros(0)
    )
    np.testing.assert_allclose(u_lp, TAU, rtol=0.0, atol=1e-12)
    assert u_mtq.size == 0
