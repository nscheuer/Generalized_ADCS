"""The information matrix scales inversely with sensor variance."""

from typing import Any

import numpy as np
import pytest

Q = np.array([1.0, 0.0, 0.0, 0.0])
Z = np.zeros(3)
DIRECTION = np.array([0.0, 0.0, 1.0])


@pytest.mark.parametrize("variance", [1e-180, 1e-6, 1e180])
@pytest.mark.parametrize(
    "kind", ["FineSunSensor", "FineEarthSensor", "AutonomousStarTracker", "Magnetometer"]
)
def test_information_scales_inversely_with_covariance(
    adcs_api: Any, variance: float, kind: str
) -> None:
    cls = getattr(adcs_api.sensors, kind)
    # At the boresight the fine head senses rotations around X and Y.
    # For a unit Z field the magnetometer has the same observable subspace.
    if kind in ("FineSunSensor", "FineEarthSensor"):
        covariance = np.array([[2.0, 0.3], [0.3, 1.0]])
        sensor = cls(Z, Q, Q, variance * covariance, np.zeros(2), np.ones(2))
        info = sensor.fisher_information_matrix(DIRECTION, Q)
        design = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    else:
        covariance = np.array([[2.0, 0.3, -0.1], [0.3, 1.0, 0.2], [-0.1, 0.2, 3.0]])
        sensor = cls(Z, Q, Q, 10.0, variance * covariance, Z)
        if kind == "Magnetometer":
            info = sensor.fisher_information_matrix(DIRECTION, Q, np.zeros((3, 3)))
            design = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        else:
            info = sensor.fisher_information_matrix()
            design = np.eye(3)
    expected = design.T @ np.linalg.solve(covariance, design)
    np.testing.assert_allclose(variance * np.asarray(info), expected, rtol=1e-12, atol=1e-14)
