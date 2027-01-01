"""Tests for the Python backend's noise models and Gaussian kernels."""

from collections.abc import Callable
from copy import deepcopy

import numpy as np
import pytest

from GenADCS.backends.python.noise import (
    FlickerNoise,
    GaussianWhiteNoise,
    GaussMarkovNoise,
    Noise,
    QuantizationNoise,
    UniformNoise,
)
from GenADCS.backends.python.noise.noise import gaussian_sample


def test_covariance_noise_cholesky_and_reproducible_sample() -> None:
    noise = Noise([[4.0, 2.0], [2.0, 3.0]])
    factor = noise.cholesky_factor
    assert factor is not None
    np.testing.assert_allclose(factor, [[2.0, 0.0], [1.0, np.sqrt(2.0)]])

    first = gaussian_sample(factor, np.uint64(12), 3)
    np.testing.assert_array_equal(
        first, gaussian_sample(factor, np.uint64(12), 3)
    )
    assert not np.array_equal(
        first, gaussian_sample(factor, np.uint64(12), 4)
    )

    value = np.array([1.0, -1.0])
    draw = np.array([0.5, -0.25])

    class FixedRng:
        def standard_normal(self, size: int) -> np.ndarray:
            assert size == 2
            return draw

    np.testing.assert_allclose(
        noise.apply(
            value,
            0.1,
            rng=FixedRng(),  # pyright: ignore[reportArgumentType] -- deterministic test double provides the RNG method used by apply.
        ),
        value + factor @ draw,
    )


def test_copied_noise_still_protects_both_matrices() -> None:
    model = deepcopy(Noise(np.eye(2)))
    for matrix in (model.covariance, model.cholesky_factor):
        assert matrix is not None
        with pytest.raises(ValueError):
            matrix[0, 0] = 2.0
        with pytest.raises(ValueError):
            matrix.setflags(write=True)


def test_covariance_noise_rejects_invalid_inputs() -> None:
    with pytest.raises(NotImplementedError):
        Noise().apply([1.0], 0.1)
    with pytest.raises(ValueError):
        Noise([[1.0, 0.0], [0.0]])
    with pytest.raises(np.linalg.LinAlgError):
        Noise([[-1.0]])
    with pytest.raises(ValueError):
        Noise(np.eye(2)).apply([1.0], 0.1)


@pytest.mark.parametrize(
    "model",
    [
        FlickerNoise(0.25),
        GaussMarkovNoise(0.5, 12.0),
        QuantizationNoise(0.01),
        UniformNoise(-1.0, 1.0),
    ],
)
def test_parameter_objects_explain_how_to_sample_directly(model) -> None:
    with pytest.raises(NotImplementedError, match=r"Noise\(covariance="):
        model.apply([0.0], 1.0)


def test_white_noise_draws_like_covariance_noise_with_the_same_seed() -> None:
    white, covariance = GaussianWhiteNoise(0.5), Noise(0.25 * np.eye(3))
    np.testing.assert_allclose(
        [white.apply(np.ones(3), 1.0) for _ in range(3)],
        [covariance.apply(np.ones(3), 1.0) for _ in range(3)],
        rtol=1e-15,
    )
    white.seed = covariance.seed = 7
    np.testing.assert_allclose(white.apply(np.zeros(3), 1.0), covariance.apply(np.zeros(3), 1.0))
    rng = np.random.default_rng(3)
    np.testing.assert_array_equal(
        white.apply(np.zeros(2), 1.0, rng=rng), 0.5 * np.random.default_rng(3).standard_normal(2)
    )


@pytest.mark.parametrize(
    "make",
    [
        lambda: GaussianWhiteNoise(-1.0),
        lambda: GaussianWhiteNoise(np.nan),
        lambda: QuantizationNoise(-0.1),
        lambda: QuantizationNoise(np.inf),
        lambda: UniformNoise(1.0, -1.0),
        lambda: UniformNoise(-np.inf, 1.0),
    ],
)
def test_parameter_objects_reject_invalid_values(make: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        make()


def test_concrete_noise_models_store_parameters() -> None:
    assert FlickerNoise(0.25).amplitude == 0.25
    assert GaussMarkovNoise(0.5, 12.0).correlation_time == 12.0
    assert GaussianWhiteNoise(0.1).standard_deviation == 0.1
    assert QuantizationNoise(0.01).step_size == 0.01
    uniform = UniformNoise(-1.0, 1.0)
    assert (uniform.lower, uniform.upper) == (-1.0, 1.0)


def test_mean_offset_is_added_to_every_draw() -> None:
    mean = np.array([1.0, -2.0, 3.0])
    noise = Noise(1e-24 * np.eye(3), mean=mean)
    for _ in range(3):
        np.testing.assert_allclose(noise.apply(np.zeros(3), 1.0), mean, rtol=0, atol=1e-11)
    # A scalar mean broadcasts to every axis.
    np.testing.assert_array_equal(Noise(1e-24 * np.eye(3), mean=0.5).mean, [0.5, 0.5, 0.5])


def test_bounds_clip_the_shifted_sample_for_a_known_draw() -> None:
    # L = [[2, 0], [1, sqrt 2]], z = (0.5, -0.25), mean (0.3, -0.2):
    # mean + L z = (1.3, 0.5 - 0.25 sqrt 2 - 0.2 = -0.0536), clipped to
    # [-inf, 1.2] x [0, inf] gives (1.2, 0.0).
    noise = Noise(
        [[4.0, 2.0], [2.0, 3.0]],
        mean=[0.3, -0.2],
        bounds=([-np.inf, 0.0], [1.2, np.inf]),
    )

    class FixedRng:
        def standard_normal(self, size: int) -> np.ndarray:
            return np.array([0.5, -0.25])

    out = noise.apply(
        np.array([1.0, -1.0]),
        0.1,
        rng=FixedRng(),  # pyright: ignore[reportArgumentType] -- deterministic test double.
    )
    np.testing.assert_allclose(out, [2.2, -1.0], rtol=0, atol=1e-15)


def test_bounded_unit_noise_clips_at_the_gaussian_tail_rate() -> None:
    import math

    expected = math.erfc(0.1 / math.sqrt(2.0))  # 2 Phi(-0.1)
    noise = Noise([[1.0]], bounds=(-0.1, 0.1))
    draws = 20000
    samples = np.array([noise.apply([0.0], 1.0)[0] for _ in range(draws)])
    assert np.all((samples >= -0.1) & (samples <= 0.1))
    fraction = np.mean(np.abs(samples) == 0.1)
    sigma = math.sqrt(expected * (1.0 - expected) / draws)
    assert abs(fraction - expected) < 5.0 * sigma


def test_mean_and_bounds_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        Noise(np.eye(2), bounds=(1.0, -1.0))
    with pytest.raises(ValueError):
        Noise(np.eye(2), mean=[0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        Noise(np.eye(2), mean=np.nan)
    with pytest.raises(ValueError):
        Noise(mean=1.0)
    with pytest.raises(ValueError):
        Noise(np.eye(2), bounds=(0.0,))
