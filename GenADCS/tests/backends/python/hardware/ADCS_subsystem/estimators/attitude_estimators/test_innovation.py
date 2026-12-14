"""Unit tests for the shared innovation-covariance solve and singular test."""

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.innovation import (
    INNOVATION_PIVOT_TOLERANCE,
    innovation_nis,
    innovation_solve,
    magnetic_projection,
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


def test_conditioned_magnetometer_gain_and_nis_match_whitened_svd() -> None:
    field = np.array([2e-5, -1e-5, 3e-5])
    p = np.diag([1e-4, 2e-4, 3e-4])
    h = -_skew(field)
    residual = np.array([3e-8, -7e-8, 4e-8])
    for scale in (1e-7, 1e-15):
        chol = scale * np.array([[0.3, 0.0, 0.0], [0.4, 1.2, 0.0], [0.7, -0.3, 1.6]])
        # Independent reference. Whiten first, then keep the two observable
        # left singular vectors. Even for tiny noise the reduced S is well scaled.
        g = np.linalg.solve(chol, h)
        z = np.linalg.solve(chol, residual)
        axes = np.linalg.svd(g)[0]
        a = axes[:, :2].T @ g
        b = axes[:, :2].T @ z
        s = a @ p @ a.T + np.eye(2)
        reference = np.linalg.solve(chol.T, axes[:, :2] @ np.linalg.solve(s, a @ p)).T
        reference_nis = b @ np.linalg.solve(s, b) + (axes[:, 2] @ z) ** 2

        projected = magnetic_projection(field, field + residual, np.zeros(3), 1.0, chol)
        assert projected is not None
        basis, transform, noise, u, variance = projected
        h2 = basis @ h
        s2 = h2 @ p @ h2.T + noise
        gain = np.linalg.solve(s2, h2 @ p).T @ transform
        nis = innovation_nis(s2, transform @ residual) + (u @ residual) ** 2 / variance
        np.testing.assert_allclose(gain, reference, rtol=1e-11, atol=1e-9)
        np.testing.assert_allclose(nis, reference_nis, rtol=1e-11)


def test_magnetic_projection_limits() -> None:
    field = np.array([0.0, 0.0, 2e-5])
    zero = np.zeros(3)
    chol = np.diag([1e-7, 1e-7, 0.0])
    projected = magnetic_projection(field, field, zero, 1.0, chol)
    assert projected is not None
    basis, transform, noise, _, variance = projected
    assert variance == 0.0
    np.testing.assert_array_equal(basis, transform)
    np.testing.assert_allclose(noise, 1e-14 * np.eye(2))
    assert magnetic_projection(zero, zero, zero, 1.0, chol) is None
    assert magnetic_projection(field, zero, zero, 2e-5, chol) is None
    assert magnetic_projection(zero, field, field, 2e-5, chol) is None
