"""MEKF covariance checks with explicit off-diagonal predictions."""

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_mekf import (
    correct,
    predict,
)


def test_mekf_anisotropic_reset_cross_term() -> None:
    # A scalar x correction by 0.1 rad mixes y and z through the first-order
    # reset. A diagonal posterior before reset need not stay diagonal.
    q = np.array([1.0, 0.0, 0.0, 0.0])
    p = np.diag([0.04, 0.02, 0.08, 0.01, 0.02, 0.03])
    _, _, post = correct(
        q, np.zeros(3), p, np.array([0.2]), np.eye(6)[:1], np.array([[0.04]])
    )
    expected_yz = 0.05 * (0.02 - 0.08)
    np.testing.assert_allclose(post[[1, 2], [2, 1]], expected_yz, atol=1e-15, rtol=0)
    np.testing.assert_allclose(post[0, 0], 0.02, atol=1e-15, rtol=0)


def test_mekf_zero_rate_process_covariance_by_quadrature() -> None:
    # A rate impulse s seconds before the endpoint contributes [-s I, I].
    # Two Gauss points integrate the quadratic outer product exactly.
    a = np.array([[3.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 1.0]]) * 1e-6
    dt = 0.75
    _, _, got = predict(
        np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.zeros((6, 6)), a, dt
    )
    expected = np.zeros((6, 6))
    for s in dt / 2 * (1 + np.array([-1.0, 1.0]) / np.sqrt(3.0)):
        g = np.vstack([-s * np.eye(3), np.eye(3)])
        expected += dt / 2 * g @ a @ g.T
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-20)
