"""Exercise both the direct factor and the original eigenvalue repair."""

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_sequential_ukf import (
    _cholesky_psd,  # pyright: ignore[reportPrivateUsage] - exercise the factor before sigma weights
)


@pytest.mark.parametrize("n", [6, 15])
@pytest.mark.parametrize("rho", [0.0, 0.04, 0.8, 1 - 5e-13, 1.0, 1.01])
def test_scaled_correlation_factor(n: int, rho: float) -> None:
    # Equicorrelation has eigenvalues 1-rho and 1+(n-1)*rho.
    scale = np.geomspace(1e-6, 1e3, n)
    correlation = (1 - rho) * np.eye(n) + rho * np.ones((n, n))
    root = _cholesky_psd(correlation * np.outer(scale, scale)) / scale[:, None]
    projection = np.ones((n, n)) / n
    expected = (1 + (n - 1) * rho) * projection
    expected += max(1 - rho, 0) * (np.eye(n) - projection)
    if 1 - rho <= 1e-12:
        expected += 1e-12 * np.eye(n)
    np.testing.assert_allclose(root @ root.T, expected, atol=4e-14, rtol=0)
    assert np.array_equal(root, np.tril(root))
