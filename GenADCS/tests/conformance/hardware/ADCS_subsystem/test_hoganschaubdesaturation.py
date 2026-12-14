"""Conformance of HoganSchaubManagement per-wheel targets across all backends."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest


def _desat_module(adcs_api: Any) -> Any:
    return import_module(f"{adcs_api.__name__}.controllers.desaturation")


def test_scalar_target_broadcasts(adcs_api: Any) -> None:
    hs = adcs_api.HoganSchaubManagement(0.5, 0.02, 0.1)
    assert hs.target_momentum == 0.02
    assert not hs.per_wheel
    np.testing.assert_array_equal(hs.target_vector(4), [0.02] * 4)
    np.testing.assert_array_equal(hs.to_params(), [0.5, 0.02, 0.1])


def test_per_wheel_target(adcs_api: Any) -> None:
    t = [0.1, -0.2, 0.0, 0.05]
    hs = adcs_api.HoganSchaubManagement(0.5, target_momentum=t, mtq_gain=0.1)
    assert hs.per_wheel
    np.testing.assert_array_equal(hs.target_momentum, t)
    np.testing.assert_array_equal(hs.target_vector(4), t)
    params = hs.to_params()
    assert params[0] == 0.5 and np.isnan(params[1]) and params[2] == 0.1
    with pytest.raises(ValueError):
        hs.target_vector(3)


@pytest.mark.parametrize("bad", (float("nan"), [0.1, float("inf")], []))
def test_invalid_targets(adcs_api: Any, bad: Any) -> None:
    with pytest.raises(ValueError):
        adcs_api.HoganSchaubManagement(0.5, target_momentum=bad)


def test_u0_hand_values(adcs_api: Any) -> None:
    # u_0 = k (h - h*) = 0.5 * ([0.3, -0.1, 0.1, 0.05] - [0.1, -0.2, 0, 0.05]).
    u0 = _desat_module(adcs_api).hogan_schaub_u0(
        np.array([0.3, -0.1, 0.1, 0.05]), 0.5, np.array([0.1, -0.2, 0.0, 0.05])
    )
    np.testing.assert_allclose(u0, [0.1, 0.05, 0.05, 0.0], rtol=0.0, atol=1e-15)


def test_no_desaturation_targets_are_zero(adcs_api: Any) -> None:
    np.testing.assert_array_equal(adcs_api.NoDesaturation().target_vector(3), np.zeros(3))
