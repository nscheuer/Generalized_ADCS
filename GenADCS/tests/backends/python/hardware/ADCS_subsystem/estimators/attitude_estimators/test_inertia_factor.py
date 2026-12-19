"""Standalone augmented propagation must solve the inertia of each point."""

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_attitude_mekf import (
    omega_dot,
    omega_dot_jacobian,
)


@pytest.mark.parametrize("estimated", [True, False])
def test_pivoted_inertia_solve_with_changing_tensor(estimated: bool) -> None:
    # A physical positive-definite inertia with an off-diagonal larger
    # than J_xx exercises the first pivot as well as the multiple RHS solve.
    q = np.array([1.0, 0.0, 0.0, 0.0])
    z = np.zeros(3)
    torque = np.array([0.001, -0.002, 0.003])
    for scale in (1.0, 1.3, 1.0):
        j = np.array([[0.2, 0.3, 0.0], [0.3, 1.8, 0.0], [0.0, 0.0, 1.83]]) * scale
        n = 6 if estimated else 0
        state = np.r_[j.diagonal(), j[0, 1], 0.0, 0.0][:n]
        meta = np.array([0, int(estimated), 0, 0, 0, 1, n, n + 3])
        args = (q, z, np.r_[state, z], meta, np.eye(3) if estimated else j, torque, z, z)
        np.testing.assert_allclose(j @ omega_dot(*args), torque, atol=2e-17, rtol=0)
        jacobian = omega_dot_jacobian(*args)
        np.testing.assert_allclose(j @ jacobian[:, -3:], np.eye(3), atol=3e-15, rtol=0)
