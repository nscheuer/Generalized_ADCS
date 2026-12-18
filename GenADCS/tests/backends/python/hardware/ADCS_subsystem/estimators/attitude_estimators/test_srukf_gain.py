"""Direct covariance references for the innovation factor used by both SRUKFs."""

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_sequential_srukf import (
    srukf_gain,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.innovation import (
    whiten_in_place,
)


@pytest.mark.parametrize("states", [6, 12])
@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("central", [2.0, -0.25])
def test_gain_and_whitening_match_full_covariance(states: int, width: int, central: float) -> None:
    rng = np.random.default_rng(858)
    count = 2 * states + 1
    dx = rng.normal(size=(count, states))
    dz = rng.normal(size=(count, width))
    weights = np.full(count, 0.5 / states)
    weights[0] = central
    noise = np.tril(np.ones((width, width))) + np.eye(width)
    # Strong row scaling forces pivoting in a general LU solve.
    scale = np.geomspace(1e-6, 1.0, width)
    dz *= scale
    noise *= scale[:, None]
    covariance = dz.T @ np.diag(weights) @ dz + noise @ noise.T
    cross = dx.T @ np.diag(weights) @ dz
    solution = srukf_gain(dx, dz, weights, noise)
    assert solution is not None
    factor, gain = solution
    np.testing.assert_array_equal(factor, np.tril(factor))
    np.testing.assert_allclose(factor @ factor.T, covariance, rtol=1e-12)
    np.testing.assert_allclose(gain, np.linalg.solve(covariance, cross.T).T, rtol=1e-11)
    residual = scale * rng.normal(size=width)
    whitened = residual.copy()
    whiten_in_place(factor, whitened)
    expected_nis = residual @ np.linalg.solve(covariance, residual)
    np.testing.assert_allclose(whitened @ whitened, expected_nis, rtol=1e-12)


def test_rank_deficient_qr_still_checks_the_updated_factor() -> None:
    # The central point restores the missing second direction after QR.
    dx = np.eye(3)
    dz = np.array([[0.0, 2.0], [1.0, 0.0], [-1.0, 0.0]])
    noise = np.zeros((2, 2))
    weights = np.array([1.0, 0.5, 0.5])
    solution = srukf_gain(dx, dz, weights, noise)
    assert solution is not None
    factor, gain = solution
    np.testing.assert_allclose(factor, np.diag([1.0, 2.0]))
    np.testing.assert_allclose(gain, [[0.0, 0.5], [0.5, 0.0], [-0.5, 0.0]])
    weights[0] = 0.0
    assert srukf_gain(dx, dz, weights, noise) is None


def test_nonfinite_rhs_is_a_numerical_failure() -> None:
    dx = np.eye(3)
    dx[0, 0] = np.nan
    with pytest.raises(np.linalg.LinAlgError):
        srukf_gain(dx, np.ones((3, 1)), np.ones(3), np.eye(1))
