"""Matrix exponential and Van Loan discretization against closed forms.

The fine-step reference integrates dPhi/ds = F Phi with RK4 and sums
Phi Qc Phi^T and Phi B by the trapezoid rule, independently of the Pade code.
"""

import numpy as np
import pytest

from GenADCS.backends.python.helpers.math.matrix_exponential import (
    matrix_exponential,
    van_loan_discretize,
    zero_order_hold_noise,
)


def _reference(f, qc, b, dt, steps):
    h = dt / steps
    phi = np.eye(f.shape[0])
    q = np.zeros_like(f)
    gamma = np.zeros_like(b)
    prev_q, prev_g = phi @ qc @ phi.T, phi @ b
    for _ in range(steps):
        k1 = f @ phi
        k2 = f @ (phi + 0.5 * h * k1)
        k3 = f @ (phi + 0.5 * h * k2)
        k4 = f @ (phi + h * k3)
        phi = phi + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        next_q, next_g = phi @ qc @ phi.T, phi @ b
        q += 0.5 * h * (prev_q + next_q)
        gamma += 0.5 * h * (prev_g + next_g)
        prev_q, prev_g = next_q, next_g
    return phi, q, gamma


def test_skew_exponential_matches_rodrigues_formula():
    v = np.array([0.3, -1.1, 0.7])
    theta = np.linalg.norm(v)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    expected = np.eye(3) + np.sin(theta) / theta * k + (1 - np.cos(theta)) / theta**2 * k @ k
    np.testing.assert_allclose(matrix_exponential(k), expected, rtol=0, atol=1e-14)


def test_nilpotent_exponential_is_its_finite_series():
    n = np.array([[0, 2, -1, 3], [0, 0, 4, 0.5], [0, 0, 0, -2], [0, 0, 0, 0]], dtype=float)
    # N^2 has (0,2) = 8, (0,3) = 3, (1,3) = -8; N^3 has (0,3) = -16.
    expected = np.array(
        [
            [1, 2, -1 + 8 / 2, 3 + 3 / 2 - 16 / 6],
            [0, 1, 4, 0.5 - 8 / 2],
            [0, 0, 1, -2],
            [0, 0, 0, 1],
        ]
    )
    np.testing.assert_allclose(matrix_exponential(n), expected, rtol=0, atol=1e-13)


def test_scaling_and_squaring_handles_large_norms():
    e = matrix_exponential(np.diag([12.0, -30.0, 0.5]))
    assert abs(e[0, 0] / np.exp(12.0) - 1) < 1e-13
    assert abs(e[1, 1] / np.exp(-30.0) - 1) < 1e-12
    assert abs(e[2, 2] - np.exp(0.5)) < 1e-14
    with pytest.raises(ValueError):
        matrix_exponential(np.array([[np.nan]]))


def test_van_loan_double_integrator_matches_closed_form():
    dt, q = 3.0, 2e-4
    phi, qd = van_loan_discretize(np.array([[0.0, 1.0], [0.0, 0.0]]), np.diag([0.0, q]), dt)
    np.testing.assert_allclose(phi, [[1, dt], [0, 1]], rtol=0, atol=1e-15)
    expected = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    np.testing.assert_allclose(qd, expected, rtol=0, atol=1e-17)


def test_van_loan_and_held_input_match_fine_step_integrals():
    f = np.array(
        [
            [-0.05, 0.4, -1.0, 0.0],
            [-0.4, -0.05, 0.0, -1.0],
            [0.0, 0.0, -0.02, 0.15],
            [0.0, 0.0, -0.15, -0.02],
        ]
    )
    qc = np.array(
        [[1e-6, 0, 0, 0], [0, 2e-6, 0, 0], [0, 0, 3e-5, 1e-5], [0, 0, 1e-5, 4e-5]]
    )
    b = np.array([[0.0, 0.0], [0.0, 0.0], [0.7, -0.2], [0.1, 0.9]])
    qu = np.diag([4e-4, 9e-4])
    dt = 5.0
    phi_ref, q_ref, g_ref = _reference(f, qc, b, dt, 200_000)
    phi, qd = van_loan_discretize(f, qc, dt)
    np.testing.assert_allclose(phi, phi_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(qd, q_ref, rtol=0, atol=1e-9 * np.abs(q_ref).max())
    expected = g_ref @ qu @ g_ref.T
    held = zero_order_hold_noise(f, b, qu, dt)
    np.testing.assert_allclose(held, expected, rtol=0, atol=1e-9 * np.abs(expected).max())
    assert not np.any(zero_order_hold_noise(f, b, np.zeros((2, 2)), dt))
