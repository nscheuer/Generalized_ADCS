"""Unit tests for the shared innovation-covariance solve and singular test."""

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.innovation import (
    INNOVATION_PIVOT_TOLERANCE,
    innovation_nis,
    innovation_solve,
    null_direction_covariance,
    sqrt_factor_singular,
)


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def test_solve_matches_numpy_and_is_unit_free() -> None:
    rng = np.random.default_rng(1)
    a = rng.standard_normal((5, 5))
    s = a @ a.T + 0.1 * np.eye(5)
    b = rng.standard_normal((5, 2))
    x, ok = innovation_solve(s, b)
    assert ok
    np.testing.assert_allclose(x, np.linalg.solve(s, b), rtol=1e-12)
    # Rows in wildly different units (rad^2 next to T^2) do not change the decision.
    d = np.diag([1.0, 1e-20, 1e-14, 1.0, 1e-30])
    xd, okd = innovation_solve(d @ s @ d, d @ b)
    assert okd
    np.testing.assert_allclose(d @ xd, x, rtol=1e-9)


def test_singular_threshold_is_relative_pivot() -> None:
    # Unit-diagonal 2x2 with correlation c has pivots 1 and 1 - c^2.
    for gap, expected in ((1e-11, True), (1e-13, False)):
        c = np.sqrt(1.0 - gap)
        s = 1e-25 * np.array([[1.0, c], [c, 1.0]])
        _, ok = innovation_solve(s, np.ones((2, 1)))
        assert ok is expected
    assert INNOVATION_PIVOT_TOLERANCE == 1e-12
    for bad in (np.zeros((3, 3)), np.diag([1.0, -1.0, 1.0]), np.full((2, 2), np.nan)):
        _, ok = innovation_solve(bad, np.ones((bad.shape[0], 1)))
        assert not ok
    assert np.isnan(innovation_nis(np.zeros((3, 3)), np.ones(3)))
    assert innovation_nis(np.diag([4.0, 1.0]), np.array([2.0, 1.0])) == 2.0


def test_sqrt_factor_test_agrees_with_solve() -> None:
    rng = np.random.default_rng(2)
    for gap in (1e-3, 1e-11, 1e-13):
        c = np.sqrt(1.0 - gap)
        s = np.diag([1e-20, 3.0]) @ np.array([[1.0, c], [c, 1.0]]) @ np.diag([1e-20, 3.0])
        _, ok = innovation_solve(s, rng.standard_normal((2, 1)))
        assert sqrt_factor_singular(np.linalg.cholesky(s)) is (not ok)


def test_null_direction_term_only_for_rank_two_jacobians() -> None:
    field = np.array([2e-5, -1e-5, 3e-5])
    p = 1e-4 * np.eye(6)
    h = np.zeros((3, 6))
    h[:, :3] = _skew(field)
    s = h @ p @ h.T + 1e-30 * np.eye(3)
    augmented = null_direction_covariance(s, h, p)
    unit = field / np.linalg.norm(field)
    alpha = 0.5 * np.trace(h @ p @ h.T)
    np.testing.assert_allclose(augmented - s, alpha * np.outer(unit, unit), rtol=1e-12, atol=0)
    # The two observable axes keep the reduced gain; the field axis gets none.
    gain = np.linalg.solve(augmented, h @ p).T
    basis = np.linalg.svd(np.eye(3) - np.outer(unit, unit))[0][:, :2]
    h2 = basis.T @ h
    reduced = p @ h2.T @ np.linalg.inv(h2 @ p @ h2.T + 1e-30 * np.eye(2)) @ basis.T
    np.testing.assert_allclose(gain, reduced, rtol=1e-9, atol=1e-6 * np.abs(reduced).max())
    # A gyro or tracker Jacobian has no left null vector: nothing is added.
    h_gyro = np.zeros((3, 6))
    h_gyro[:, 3:] = np.eye(3)
    np.testing.assert_array_equal(null_direction_covariance(s, h_gyro, p), s)
    # Neither does a magnetometer whose bias is estimated (identity bias columns).
    h_bias = np.hstack([h, np.eye(3)])
    np.testing.assert_array_equal(null_direction_covariance(s, h_bias, 1e-4 * np.eye(9)), s)
