"""Matrix validity must be independent of the units of each state."""

from typing import Any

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


@pytest.mark.parametrize(
    "name",
    [
        "AttitudeMEKF",
        "AttitudeSequentialUKF",
        "AttitudeBatchedUKF",
        "AttitudeSequentialSRUKF",
        "AttitudeEKF",
    ],
)
def test_import_validates_destination_covariance(adcs_api, name):
    q = np.array([1.0, 0.0, 0.0, 0.0])
    ekf = name == "AttitudeEKF"
    target = getattr(adcs_api, name)(q, np.zeros(3), np.eye(7 if ekf else 6), 0.0)

    def estimate(covariance):
        return adcs_api.AttitudeEstimate(
            q, (("attitude", 3), ("rate", 3)), np.zeros(6), covariance
        )

    # These pass the exchange format's absolute eigenvalue tolerance.
    negative = np.diag([-5e-13, 1.0, 1.0, 1.0, 1.0, 1.0])
    indefinite = np.eye(6) * 1e-16
    indefinite[0, 1] = indefinite[1, 0] = 5e-16
    for matrix in (negative, indefinite):
        source = estimate(matrix)
        with pytest.raises(ValueError, match="covariance"):
            target.import_estimate(source)

    if not ekf:  # The EKF explicitly symmetrizes the lifted covariance.
        asymmetric = 1e6 * np.eye(6)
        asymmetric[0, 1] = 1e-4
        source = estimate(asymmetric)
        with pytest.raises(ValueError, match="covariance"):
            target.import_estimate(source)

    # Accept a singular, rank-one prior without introducing any jitter.
    v = np.array([0.0, 1e-8, 1.0, 0.0, 0.5, -0.25])
    updated, _ = target.import_estimate(estimate(np.outer(v, v)))
    if ekf:
        v = np.r_[0.0, 0.5 * v[:3], v[3:]]
    np.testing.assert_array_equal(updated.covariance, np.outer(v, v))


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("AttitudeEKF", 7),
        ("AttitudeMEKF", 6),
        ("AttitudeSequentialUKF", 6),
        ("AttitudeBatchedUKF", 6),
        ("AttitudeSequentialSRUKF", 6),
    ],
)
def test_plain_filters_reject_a_zero_quaternion(adcs_api: Any, name: str, size: int) -> None:
    estimator = getattr(adcs_api, name)
    with pytest.raises(ValueError, match="quaternion"):
        estimator(np.zeros(4), np.zeros(3), np.eye(size), 1e-5)
    estimator(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.eye(size), 1e-5)
