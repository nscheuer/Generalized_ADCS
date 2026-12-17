"""Standalone Rust bindings must not reuse Gaussian values across samples."""

from importlib import import_module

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
    assert not np.any(np.all(histories[0] == histories[1], axis=1))

    # Supplying the same generator to both bindings must consume it in order.
    rng = np.random.default_rng(12)
    actual = [model.apply(x, 1.0, rng=rng) for _ in range(4) for model in models]
    np.testing.assert_array_equal(actual, np.random.default_rng(12).standard_normal((8, width)))


@pytest.mark.parametrize(
    ("create", "covariance"),
    [
        (lambda: Noise(np.diag([1.0, 4.0, 9.0])), np.diag([1.0, 4.0, 9.0])),
        (lambda: GaussianWhiteNoise(2.0), 4.0 * np.eye(3)),
    ],
)
def test_seeded_noise_is_independent_of_other_objects_and_matches_python(create, covariance):
    x = np.zeros(3)
    alone, shared, other = (create() for _ in range(3))
    reference = PythonNoise(covariance)
    for model in (alone, shared, reference):
        model.seed = 7
    other.seed = 8
    expected = np.array([alone.apply(x, 1.0) for _ in range(8)])
    mixed = []
    for _ in range(8):
        other.apply(x, 1.0)
        mixed.append(shared.apply(x, 1.0))
    np.testing.assert_array_equal(mixed, expected)
    np.testing.assert_allclose([reference.apply(x, 1.0) for _ in range(8)], expected, rtol=1e-12)
    alone.seed = 7
    np.testing.assert_array_equal(alone.apply(x, 1.0), expected[0])
    alone.seed = None
    assert alone.seed is None
    assert not np.any(alone.apply(x, 1.0) == expected)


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
