"""BodyFixedForceModel conformance on every backend against hand-computed values."""

from typing import Any

import numpy as np


def test_r_cross_f_center_of_mass_and_rotation(dynamics_api: Any) -> None:
    model = dynamics_api.BodyFixedForceModel([1e-3, 0.0, 0.0], point_b=[0.0, 0.1, 0.0])
    force_i, torque_b = model.evaluate([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(force_i, [1e-3, 0.0, 0.0], rtol=0, atol=1e-18)
    np.testing.assert_allclose(torque_b, [0.0, 0.0, -1e-4], rtol=0, atol=1e-20)
    _, shifted = model.evaluate([1.0, 0.0, 0.0, 0.0], center_of_mass=[0.0, 0.04, 0.0])
    np.testing.assert_allclose(shifted, [0.0, 0.0, -6e-5], rtol=0, atol=1e-20)
    h = np.sqrt(0.5)
    turned, _ = dynamics_api.BodyFixedForceModel([1.0, 0.0, 0.0]).evaluate([h, 0.0, 0.0, h])
    np.testing.assert_allclose(turned, [0.0, -1.0, 0.0], atol=1e-15)
