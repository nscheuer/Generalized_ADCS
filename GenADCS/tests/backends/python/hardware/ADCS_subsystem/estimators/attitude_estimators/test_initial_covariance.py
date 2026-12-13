"""Check the input contract directly on the Python estimator."""

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF


def test_small_variance_is_not_hidden_by_larger_coordinates():
    q = np.array([1.0, 0.0, 0.0, 0.0])
    p = np.eye(6)
    p[0, 0] = 1e-24
    p[0, 1] = p[1, 0] = 1e-12
    AttitudeMEKF(q, np.zeros(3), p, 0.0)
    for variance in (0.0, 0.9e-24):
        p[0, 0] = variance
        with pytest.raises(ValueError, match="covariance"):
            AttitudeMEKF(q, np.zeros(3), p, 0.0)
    with pytest.raises(ValueError, match="acceleration_psd"):
        AttitudeMEKF(q, np.zeros(3), np.eye(6), -5e-13)
