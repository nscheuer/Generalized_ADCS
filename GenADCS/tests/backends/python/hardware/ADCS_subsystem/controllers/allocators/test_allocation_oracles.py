"""Independent feasible commands and exact limiting cases for wheel allocation."""

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator import (
    allocate_l2,
    allocate_linfinity,
    allocate_qp,
)


def test_l2_uses_largest_feasible_null_motion() -> None:
    # Parallel x wheels split 0.4 equally. The null request [0.6, -0.6]
    # must be scaled by exactly 1/2 because wheel 0 has a 0.5 limit.
    a = np.eye(3)[:, [0, 0, 1, 2]]
    pinv = np.ascontiguousarray(np.linalg.pinv(a))
    u = allocate_l2(
        np.array([0.4, 0.0, 0.0]),
        pinv,
        np.eye(4) - pinv @ a,
        np.array([0.6, -0.6, 0.0, 0.0]),
        np.full(4, 0.5),
    )
    np.testing.assert_allclose(u, [0.5, -0.1, 0.0, 0.0], rtol=0, atol=1e-14)


def test_multidimensional_nullspace_reduces_peak_near_known_optimum() -> None:
    # [1,1,-1,1,-1] is feasible. The first row also proves max |u| >= 1.
    # The current iterative solver is approximate. This test bounds its
    # deviation on one well-conditioned example with ample headroom.
    a = np.array(
        [
            [1.0, 0.0, 0.0, 0.5, -0.5],
            [0.0, 1.0, 0.0, 0.5, 0.5],
            [0.0, 0.0, 1.0, 2**-0.5, 2**-0.5],
        ]
    )
    pinv = np.ascontiguousarray(np.linalg.pinv(a))
    n = np.ascontiguousarray(np.linalg.svd(a)[2][3:].T)
    target = np.array([2.0, 1.0, -1.0])
    u = allocate_linfinity(target, pinv, n, n @ n.T, np.zeros(5), np.full(5, 2.0))
    np.testing.assert_allclose(a @ u, target, rtol=0, atol=2e-13)
    assert np.max(np.abs(u)) <= 1.02


def test_qp_magnetic_only_perpendicular_projection() -> None:
    # m x B has no z component. The least-effort dipole has m_z = 0.
    _, dipole = allocate_qp(
        np.array([2e-6, -4e-6, 6e-6]),
        np.zeros((3, 0)),
        np.eye(3),
        np.array([0.0, 0.0, 4e-5]),
        np.zeros(0),
        np.full(3, 0.2),
    )
    np.testing.assert_allclose(dipole, [0.1, 0.05, 0.0], atol=2e-13, rtol=0)
