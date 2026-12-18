"""Standalone Rust bindings must not reuse Gaussian values across samples."""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.noise import Noise as PythonNoise
from GenADCS.backends.rust.noise import GaussianWhiteNoise, Noise


@pytest.mark.parametrize("width", [3, 6])
def test_standalone_noise_streams(width):
    x = np.zeros(width)
    models = (Noise(np.eye(width)), GaussianWhiteNoise(1.0))
    histories = [np.array([model.apply(x, 1.0) for _ in range(128)]) for model in models]
    for history in histories:
        assert np.isfinite(history).all()
        assert not np.any(history[:-2, 2] == history[2:, 0])
        if width == 6:
            assert not np.any(history[:-4, 4] == history[4:, 0])
    # Unit white noise draws what unit covariance noise draws at the same seed.
    np.testing.assert_array_equal(*cast(Any, histories))

    # Supplying the same generator to both bindings must consume it in order.
    rng = np.random.default_rng(12)
    actual = [model.apply(x, 1.0, rng=rng) for _ in range(4) for model in models]
    np.testing.assert_array_equal(actual, np.random.default_rng(12).standard_normal((8, width)))


@pytest.mark.parametrize("white", [False, True], ids=["covariance", "white"])
def test_seeded_noise_is_independent_of_other_objects_and_matches_python(white: bool) -> None:
    rust = import_module("GenADCS.backends.rust.noise")
    covariance = 4.0 * np.eye(3) if white else np.diag([1.0, 4.0, 9.0])

    def create() -> Any:
        return rust.GaussianWhiteNoise(2.0) if white else rust.Noise(covariance)

    x = np.zeros(3)
    alone, shared, other = (create() for _ in range(3))
    reference = PythonNoise(covariance)
    for model in (alone, shared, reference):
        model.seed = 7
    other.seed = 8
    expected = np.array([alone.apply(x, 1.0) for _ in range(8)])
    mixed: list[np.ndarray] = []
    for _ in range(8):
        other.apply(x, 1.0)
        mixed.append(shared.apply(x, 1.0))
    np.testing.assert_array_equal(mixed, expected)
    np.testing.assert_allclose([reference.apply(x, 1.0) for _ in range(8)], expected, rtol=1e-12)
    alone.seed = 7
    np.testing.assert_array_equal(alone.apply(x, 1.0), expected[0])
    with pytest.raises(ValueError, match="seed"):
        alone.seed = None
    assert alone.seed == 7


def test_rejected_value_preserves_seeded_draw() -> None:
    model = import_module("GenADCS.backends.rust.noise").Noise(np.eye(3))
    model.seed = 9
    with pytest.raises(ValueError, match="length"):
        model.apply(np.zeros(2), 1.0)
    first = model.apply(np.zeros(3), 1.0)
    model.seed = 9
    np.testing.assert_array_equal(first, model.apply(np.zeros(3), 1.0))


@pytest.mark.parametrize(
    ("covariance", "error"),
    [(None, NotImplementedError), (np.eye(3), ValueError)],
)
def test_rejected_value_preserves_supplied_generator(
    covariance: np.ndarray | None, error: type[Exception]
) -> None:
    rng = np.random.default_rng(77)
    model = import_module("GenADCS.backends.rust.noise").Noise(covariance)
    with pytest.raises(error):
        model.apply(np.zeros(2), 1.0, rng=rng)
    np.testing.assert_array_equal(
        rng.standard_normal(3), np.random.default_rng(77).standard_normal(3)
    )


def test_gaussian_white_reseeding_uses_the_standalone_stream() -> None:
    model = import_module("GenADCS.backends.rust.noise").GaussianWhiteNoise(2.0)
    value = np.zeros(3)
    # Philox stream 0x40000000 at seed 7, tick 0, scaled by the configured sigma.
    first = [-2.5960896063321596, -1.22941893547936, -0.9697093220864032]
    model.seed = 7
    np.testing.assert_allclose(model.apply(value, 1.0), first, rtol=0, atol=1e-14)
    with pytest.raises(ValueError, match="seed"):
        model.seed = True
    assert model.seed == 7
    model.seed = 7
    np.testing.assert_allclose(model.apply(value, 1.0), first, rtol=0, atol=1e-14)
