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


@pytest.mark.parametrize("bad", [0.7, np.nan, np.inf])
@pytest.mark.parametrize("upper", [True, False])
def test_covariance_checks_both_triangles(noise_api: Any, bad: float, upper: bool) -> None:
    # A large variance on an unrelated axis must not hide the bad correlation.
    cov = np.diag([1e-14, 1e-14, 1.0])
    cov[0, 1] = bad * 1e-14
    with pytest.raises(ValueError, match="covariance"):
        noise_api.Noise(cov if upper else cov.T)


def test_covariance_and_factor_keep_the_same_snapshot(noise_api: Any) -> None:
    cov = np.array([[4.0, 2.0], [2.0, 3.0]])
    noise = noise_api.Noise(cov)
    cov *= 4
    np.testing.assert_array_equal(noise.covariance, [[4.0, 2.0], [2.0, 3.0]])
    for name in ("covariance", "cholesky_factor"):
        with pytest.raises(ValueError):
            getattr(noise, name)[0, 0] = 0.0
        with pytest.raises(AttributeError):
            setattr(noise, name, cov)
    draw = noise.apply(np.zeros(2), 0.1, rng=_FixedRng([1.0, 0.0]))
    np.testing.assert_array_equal(draw, [2.0, 1.0])


def test_covariance_allows_roundoff_in_correlated_axes(noise_api: Any) -> None:
    cov = np.array([[1e-14, 0.7e-14], [0.7e-14, 1e-14]])
    cov[0, 1] = np.nextafter(cov[0, 1], np.inf)
    factor = noise_api.Noise(cov).cholesky_factor
    np.testing.assert_allclose(factor @ factor.T, cov, rtol=1e-14, atol=0)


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


def test_standalone_seed_restores_the_same_first_draw(noise_api: Any) -> None:
    """Use a high-bit seed and more components than fit in one Philox block."""
    # Independent Philox reference in test_sensor_noise_keying, with counter
    # words (tick, 0, 0x40000000, block), key (7, 0x80000000), Box-Muller.
    first = [
        0.09945807710839508,
        0.30560886892632366,
        0.01081631847737297,
        -0.055510554701086415,
        -1.0835734582824073,
    ]
    second = [
        -0.8421391298253773,
        -0.8503951026624756,
        0.7499652458574975,
        0.042047184803358284,
        1.4155292794934469,
    ]
    noise = noise_api.Noise(np.eye(5))
    value = np.zeros(5)
    noise.seed = 2**63 + 7
    np.testing.assert_allclose(noise.apply(value, 1.0), first, rtol=0, atol=1e-14)
    external = np.random.default_rng(4)
    np.testing.assert_array_equal(
        noise.apply(value, 1.0, rng=external),
        np.random.default_rng(4).standard_normal(5),
    )
    np.testing.assert_allclose(noise.apply(value, 1.0), second, rtol=0, atol=1e-14)
    noise.seed = 2**63 + 7
    np.testing.assert_allclose(noise.apply(value, 1.0), first, rtol=0, atol=1e-14)


@pytest.mark.parametrize("bad", [True, np.bool_(False), -1, 1.0, 2**64])
def test_invalid_seed_preserves_the_stream(noise_api: Any, bad: object) -> None:
    noise = noise_api.Noise(np.eye(2))
    noise.seed = np.uint64(2**64 - 1)
    value = np.zeros(2)
    noise.apply(value, 1.0)
    with pytest.raises(ValueError, match="seed"):
        noise.seed = bad
    assert noise.seed == 2**64 - 1
    # Second draw from the independent Philox reference above at the largest seed.
    expected = [0.43638783635524087, -1.0368284173733993]
    np.testing.assert_allclose(noise.apply(value, 1.0), expected, rtol=0, atol=1e-14)


def test_rejected_measurement_preserves_both_random_streams(noise_api: Any) -> None:
    """A mismatched measurement must consume neither internal nor caller-owned noise."""
    noise = noise_api.Noise(np.eye(2))
    noise.seed = np.uint64(2**64 - 1)
    value = np.zeros(2)
    noise.apply(value, 1.0)
    external = np.random.default_rng(91)
    for rng in (None, external):
        with pytest.raises(ValueError, match="length"):
            noise.apply(np.zeros(3), 1.0, rng=rng)
    # The next internal draw is still tick one, as in the independent seed check.
    expected = [0.43638783635524087, -1.0368284173733993]
    np.testing.assert_allclose(noise.apply(value, 1.0), expected, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(
        external.standard_normal(4), np.random.default_rng(91).standard_normal(4)
    )
