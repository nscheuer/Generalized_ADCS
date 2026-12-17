"""Plain filters store one symmetric inertia tensor in every backend."""

from typing import Any

import numpy as np
import pytest

FILTERS = (
    "AttitudeMEKF",
    "AttitudeEKF",
    "AttitudeSequentialUKF",
    "AttitudeBatchedUKF",
    "AttitudeSequentialSRUKF",
)


def _make(api: Any, kind: str, inertia: np.ndarray) -> Any:
    covariance = np.eye(7 if kind == "AttitudeEKF" else 6)
    return getattr(api, kind)(
        np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), covariance, 1e-8, inertia=inertia
    )


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize(
    "diagonal,upper,lower",
    [
        (10.0, 1e-7, 0.0),
        (0.13, 1e-9, 0.0),
        # The lower triangle alone is indefinite. The average is positive definite.
        (1.0, 1.0 - 3e-9, 1.0 + 1e-9),
    ],
)
def test_accepted_inertia_round_trips_as_the_average(
    adcs_api: Any, kind: str, diagonal: float, upper: float, lower: float
) -> None:
    raw = diagonal * np.eye(3)
    raw[0, 1], raw[1, 0] = upper, lower
    expected = diagonal * np.eye(3)
    expected[0, 1] = expected[1, 0] = (upper + lower) / 2
    for supplied in (raw, raw.T):
        estimator = _make(adcs_api, kind, supplied)
        np.testing.assert_array_equal(estimator.inertia, expected)
        restored = _make(adcs_api, kind, estimator.inertia)
        np.testing.assert_array_equal(restored.inertia, expected)


@pytest.mark.parametrize("kind", FILTERS)
@pytest.mark.parametrize(
    "upper,lower",
    [
        (0.200001, 0.2),
        (np.nan, 0.0),
        (np.inf, np.inf),
        (1.0, 1.0),
        # The lower triangle alone is positive definite. The average is indefinite.
        (1.0 + 2e-9, 1.0 - 1e-9),
    ],
)
def test_rejects_asymmetry_nonfinite_or_nonpositive_mean(
    adcs_api: Any, kind: str, upper: float, lower: float
) -> None:
    raw = np.eye(3)
    raw[0, 1], raw[1, 0] = upper, lower
    for supplied in (raw, raw.T):
        with pytest.raises(ValueError, match="inertia"):
            _make(adcs_api, kind, supplied)


@pytest.mark.parametrize("scale", (1e-180, 1.0, 1e180))
def test_symmetry_is_relative_to_frobenius_norm(adcs_api: Any, scale: float) -> None:
    # ||J-J.T|| = sqrt(2) |J01| while ||J|| is approximately sqrt(3) scale.
    raw = scale * np.eye(3)
    raw[0, 1] = scale * 1.2e-8
    stored = _make(adcs_api, "AttitudeMEKF", raw).inertia
    assert stored[1, 0] == stored[0, 1] == raw[0, 1] / 2
    raw[0, 1] = scale * 1.3e-8
    with pytest.raises(ValueError, match="inertia"):
        _make(adcs_api, "AttitudeMEKF", raw)


@pytest.mark.parametrize("scale", (1e-180, 0.1, 0.13, 10.0, 1e180))
def test_singular_block_rejected_at_every_scale(adcs_api: Any, scale: float) -> None:
    raw = scale * np.eye(3)
    raw[0, 1] = raw[1, 0] = scale
    with pytest.raises(ValueError, match="inertia"):
        _make(adcs_api, "AttitudeMEKF", raw)
