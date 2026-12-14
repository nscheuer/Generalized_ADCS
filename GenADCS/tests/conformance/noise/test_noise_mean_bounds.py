"""Noise mean offset and sample bounds share one Python contract in every backend.

Expected values are worked by hand: with L = chol([[4, 2], [2, 3]]) =
[[2, 0], [1, sqrt 2]], z = (0.5, -0.25) and mean (0.3, -0.2), the shifted
sample is (1.3, 0.5 - 0.25 sqrt 2 - 0.2) = (1.3, -0.0536); clipping it to
[-inf, 1.2] x [0, inf] gives (1.2, 0.0).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture(params=("python", "cpp", "rust"), ids=lambda name: name)
def noise_api(request: Any) -> Any:
    try:
        return import_module(f"GenADCS.backends.{request.param}.noise")
    except ImportError as exc:
        pytest.fail(f"{request.param} noise backend unavailable: {exc}")


class _FixedRng:
    def __init__(self, draw: list[float]) -> None:
        self._draw = np.asarray(draw, dtype=np.float64)

    def standard_normal(self, size: int) -> np.ndarray:
        assert size == self._draw.size
        return self._draw


def test_mean_and_bounds_shape_a_known_draw(noise_api: Any) -> None:
    noise = noise_api.Noise(
        [[4.0, 2.0], [2.0, 3.0]],
        mean=[0.3, -0.2],
        bounds=([-np.inf, 0.0], [1.2, np.inf]),
    )
    np.testing.assert_array_equal(noise.mean, [0.3, -0.2])
    lower, upper = noise.bounds
    np.testing.assert_array_equal(lower, [-np.inf, 0.0])
    np.testing.assert_array_equal(upper, [1.2, np.inf])
    out = noise.apply([1.0, -1.0], 0.1, rng=_FixedRng([0.5, -0.25]))
    np.testing.assert_allclose(out, [2.2, -1.0], rtol=0, atol=1e-15)


def test_scalar_mean_and_bounds_broadcast(noise_api: Any) -> None:
    noise = noise_api.Noise(np.eye(3), mean=0.5, bounds=(-1.0, 2.0))
    np.testing.assert_array_equal(noise.mean, [0.5, 0.5, 0.5])
    np.testing.assert_array_equal(noise.bounds[0], [-1.0, -1.0, -1.0])
    np.testing.assert_array_equal(noise.bounds[1], [2.0, 2.0, 2.0])
    out = noise.apply(np.zeros(3), 0.1, rng=_FixedRng([10.0, -10.0, 0.25]))
    np.testing.assert_allclose(out, [2.0, -1.0, 0.75], rtol=0, atol=1e-15)


def test_defaults_add_zero_mean_unclipped_noise(noise_api: Any) -> None:
    noise = noise_api.Noise([[4.0, 2.0], [2.0, 3.0]])
    assert noise.mean is None and noise.bounds is None
    out = noise.apply([1.0, -1.0], 0.1, rng=_FixedRng([0.5, -0.25]))
    np.testing.assert_allclose(out, [2.0, -1.0 + 0.5 - 0.25 * np.sqrt(2.0)], rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"covariance": np.eye(2), "bounds": (1.0, -1.0)},
        {"covariance": np.eye(2), "mean": [0.0, 0.0, 0.0]},
        {"covariance": np.eye(2), "mean": np.nan},
        {"covariance": np.eye(2), "bounds": (0.0,)},
        {"mean": 1.0},
    ],
)
def test_invalid_mean_and_bounds_raise(noise_api: Any, kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        noise_api.Noise(**kwargs)
