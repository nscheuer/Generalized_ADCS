"""Check factor lifetime and the near-singular correlation fallback."""

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_attitude_srukf import (
    load_srukf_factor,
    store_srukf_factor,
)


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
def test_take_once_in_mixed_units(scale: float) -> None:
    lower = np.array([[scale, 0.0], [0.6, 0.8]])
    slot = np.zeros(9)
    covariance = store_srukf_factor(lower, slot)
    np.testing.assert_array_equal(slot[:4], lower.ravel())
    np.testing.assert_array_equal(load_srukf_factor(covariance, slot), lower)
    np.testing.assert_array_equal(load_srukf_factor(np.eye(2), slot), np.eye(2))


@pytest.mark.parametrize("rho", [1.0, 1.0 - 1e-14])
def test_degenerate_factor_still_uses_correlation_repair(rho: float) -> None:
    slot = np.ones(4)
    lower = np.array([[1.0, 0.0], [rho, np.sqrt(1.0 - rho**2)]])
    p = store_srukf_factor(lower, slot)
    repaired = load_srukf_factor(p, slot)
    # For this nonnegative spectrum the existing repair adds 1e-12 I
    # to the correlation. An unchecked reuse would return p itself.
    np.testing.assert_allclose(repaired @ repaired.T, p + 1e-12 * np.eye(2), rtol=0, atol=1e-14)
