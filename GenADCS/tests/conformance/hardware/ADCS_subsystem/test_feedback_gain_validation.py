"""Shared feedback gain checks at the boundary of positive semidefiniteness."""

from typing import Any

import numpy as np
import pytest


@pytest.mark.parametrize("law", ["QuaternionPD", "MRPFeedbackLinearized", "Lovera", "Wisniewski"])
@pytest.mark.parametrize("scale", [1e-18, 1.0, 1e18])
def test_damping_accepts_rotated_null_direction(adcs_api: Any, law: str, scale: float) -> None:
    # Orthogonal u and v give eigenvalues scale, scale/2 and zero.
    u = np.array([2.0, 3.0, 4.0])
    v = np.array([1.0, -2.0, 1.0])
    kd = scale * (np.outer(u, u) / 29.0 + np.outer(v, v) / 12.0)
    controller = getattr(adcs_api, law)(np.eye(3), kd)
    np.testing.assert_array_equal(controller.kd, kd)


@pytest.mark.parametrize("scale", [1e-18, 1.0, 1e18])
def test_gain_roundoff_allowance_is_relative_and_only_for_damping(
    adcs_api: Any, scale: float
) -> None:
    with pytest.raises(ValueError, match="kd must be positive semidefinite"):
        adcs_api.QuaternionPD(np.eye(3), scale * np.diag([1.0, 0.5, -1e-6]))
    with pytest.raises(ValueError, match="kp must be positive definite"):
        adcs_api.QuaternionPD(scale * np.diag([1.0, 0.5, 0.0]), np.eye(3))
    controller = adcs_api.QuaternionPD(scale * np.eye(3), np.zeros((3, 3)))
    np.testing.assert_array_equal(controller.kd, np.zeros((3, 3)))
