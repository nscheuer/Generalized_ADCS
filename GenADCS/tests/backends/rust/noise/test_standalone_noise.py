"""Standalone Rust bindings must not reuse Gaussian values across samples."""

import numpy as np
import pytest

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
