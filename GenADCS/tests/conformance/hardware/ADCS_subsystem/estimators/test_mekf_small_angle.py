"""Closed-form MEKF covariance for a small single-axis rotation."""

from importlib import import_module
from types import ModuleType

import numpy as np
import pytest


@pytest.mark.parametrize("angle", [0.0, 0.99e-6, 1e-6, -1.01e-6, 9.99e-6, 1.01e-5])
def test_mekf_small_rotation_cross_covariance(adcs_api: ModuleType, angle: float) -> None:
    root = f"{adcs_api.__name__}.estimator.attitude_estimator"
    backend = adcs_api.__name__.split(".")[2]
    if backend == "python":
        predict = import_module(f"{root}.attitude_mekf").predict
    else:
        predict = import_module(f"{root}._attitude_estimator" if backend == "cpp" else root).predict
    _, _, p = predict(
        np.array([1.0, 0.0, 0.0, 0.0]), np.array([angle, 0.0, 0.0]), np.eye(6), np.zeros((3, 3)), 1.0
    )
    # Integrate sin(angle * t) from 0 to 1 using the cancellation-free half-angle identity.
    expected = 0.0 if angle == 0 else 2 * np.sin(angle / 2) ** 2 / angle
    tolerance = 1e-18 if abs(angle) < 1e-5 else 1e-11
    assert np.asarray(p)[2, 4] == pytest.approx(expected, abs=tolerance, rel=0.0)
