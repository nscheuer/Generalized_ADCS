"""Matrix validity must be independent of the units of each state."""

import numpy as np
import pytest


@pytest.mark.parametrize(
    "estimator,size",
    [
        ("AttitudeMEKF", 6),
        ("AttitudeEKF", 7),
        ("AugmentedAttitudeMEKF", 9),
    ],
)
@pytest.mark.parametrize("quantity", ["covariance", "acceleration_psd"])
def test_estimator_checks_scaled_matrices(adcs_api, estimator, size, quantity):
    def construct(matrix):
        p, a = np.eye(size), np.eye(3)
        if quantity == "covariance":
            p = matrix
        else:
            a = matrix
        kwargs = {"estimate_external_torque": True} if size == 9 else {}
        return getattr(adcs_api, estimator)(
            np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), p, a, **kwargs
        )

    n = size if quantity == "covariance" else 3
    for scale in (1.0, 1e-10, 1e-18):
        # Rank one, with a zero variance and eight decades between standard deviations.
        v = np.linspace(0, 1, n)
        v[1] = 1e-8
        valid = scale * np.outer(v, v)
        np.testing.assert_array_equal(getattr(construct(valid), quantity), valid)
        for i, j in [(0, 1), (1, 0)]:
            asymmetric = scale * np.eye(n)
            asymmetric[i, j] = scale * 0.25
            with pytest.raises(ValueError, match=quantity):
                construct(asymmetric)
        # Each pair obeys Cauchy-Schwarz, but the 3x3 block has a negative eigenvalue.
        indefinite = scale * np.eye(n)
        indefinite[-3:, -3:] = scale * (1.75 * np.eye(3) - 0.75)
        with pytest.raises(ValueError, match=quantity):
            construct(indefinite)
