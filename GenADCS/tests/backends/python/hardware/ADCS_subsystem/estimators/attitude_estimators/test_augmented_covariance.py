"""The augmented parameters walk independently but remain correlated with attitude."""

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_process import (
    propagate_covariance,
)


@pytest.mark.parametrize("n", [6, 9, 12, 15, 24])
@pytest.mark.parametrize("asymmetric", [False, True])
def test_prediction_keeps_parameter_correlations(n: int, asymmetric: bool) -> None:
    rng = np.random.default_rng(857)
    raw = rng.normal(size=(n, n))
    p = raw @ raw.T
    if asymmetric:
        p[-1, 2] += 1e-6
    phi = np.eye(n)
    phi[:6] += 0.01 * rng.normal(size=(6, n))
    noise = np.diag(rng.random(n))
    noise[:6, :6] += 0.01
    before = p.copy()
    dense = phi @ p @ phi.T + noise
    expected = 0.5 * (dense + dense.T)

    prediction = propagate_covariance(phi, p, noise)
    np.testing.assert_allclose(prediction, expected, rtol=2e-14, atol=2e-14)
    np.testing.assert_array_equal(prediction, prediction.T)
    np.testing.assert_array_equal(p, before)
    assert not np.shares_memory(p, prediction)
