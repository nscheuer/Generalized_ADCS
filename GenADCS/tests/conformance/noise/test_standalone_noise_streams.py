"""Standalone noise objects keep their own seed and draw count in every backend.

Each object starts at seed zero and draws the Python sequence, whatever other
objects in the process draw. The C++ package has no parameter classes of its
own; it takes Python's, so those cases check the shared Python objects.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python import noise as python_noise

PARAMETER_OBJECTS = [
    ("FlickerNoise", (0.25,)),
    ("GaussMarkovNoise", (0.5, 12.0)),
    ("QuantizationNoise", (0.01,)),
    ("UniformNoise", (-1.0, 1.0)),
]


@pytest.fixture(params=("python", "cpp", "rust"), ids=lambda name: name)
def noise_api(request: Any) -> Any:
    try:
        return import_module(f"GenADCS.backends.{request.param}.noise")
    except ImportError as exc:
        pytest.fail(f"{request.param} noise backend unavailable: {exc}")


def _model(noise_api: Any, name: str) -> Any:
    return getattr(noise_api, name, getattr(python_noise, name))


def _python_draws(covariance: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    reference = python_noise.Noise(covariance)
    reference.seed = seed
    return np.array([reference.apply(np.zeros(len(covariance)), 1.0) for _ in range(count)])


def test_unseeded_objects_are_independent_and_reproducible(noise_api: Any) -> None:
    covariance = np.diag([1.0, 4.0, 9.0])
    first, second, other = (noise_api.Noise(covariance) for _ in range(3))
    assert first.seed == 0
    other.seed = 3
    x = np.zeros(3)
    alone = np.array([first.apply(x, 1.0) for _ in range(6)])
    mixed: list[np.ndarray] = []
    for _ in range(6):
        other.apply(x, 1.0)
        mixed.append(second.apply(x, 1.0))
    np.testing.assert_array_equal(mixed, alone)
    np.testing.assert_allclose(alone, _python_draws(covariance, 6), rtol=1e-12, atol=0)
    np.testing.assert_allclose(
        [first.apply(x, 1.0) for _ in range(2)],
        _python_draws(covariance, 8)[6:],
        rtol=1e-12,
        atol=0,
    )
    first.seed = 0
    np.testing.assert_array_equal(first.apply(x, 1.0), alone[0])


def test_white_noise_draws_like_covariance_noise(noise_api: Any) -> None:
    white = _model(noise_api, "GaussianWhiteNoise")
    covariance = 4.0 * np.eye(3)
    unseeded = white(2.0)
    np.testing.assert_allclose(
        [unseeded.apply(np.zeros(3), 1.0) for _ in range(4)],
        _python_draws(covariance, 4),
        rtol=1e-12,
        atol=0,
    )
    seeded = white(2.0)
    seeded.seed = 11
    np.testing.assert_allclose(
        [seeded.apply(np.zeros(3), 1.0) for _ in range(4)],
        _python_draws(covariance, 4, seed=11),
        rtol=1e-12,
        atol=0,
    )


@pytest.mark.parametrize("name", ["Noise", "GaussianWhiteNoise"])
def test_seed_must_be_an_unsigned_integer(noise_api: Any, name: str) -> None:
    model = _model(noise_api, name)(np.eye(2) if name == "Noise" else 1.0)
    for bad in (None, True, 1.5, -1):
        with pytest.raises(ValueError, match="seed"):
            model.seed = bad
    assert model.seed == 0


@pytest.mark.parametrize("rng", [None, np.random.default_rng(0)], ids=["own", "rng"])
def test_unconfigured_noise_cannot_sample(noise_api: Any, rng: Any) -> None:
    with pytest.raises(NotImplementedError):
        noise_api.Noise().apply(np.zeros(2), 1.0, rng=rng)


@pytest.mark.parametrize(("name", "args"), PARAMETER_OBJECTS, ids=[p[0] for p in PARAMETER_OBJECTS])
def test_parameter_objects_cannot_sample(noise_api: Any, name: str, args: tuple[Any, ...]) -> None:
    model = _model(noise_api, name)(*args)
    with pytest.raises(NotImplementedError, match=r"Noise\(covariance="):
        model.apply(np.zeros(2), 1.0)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("GaussianWhiteNoise", (-1.0,)),
        ("GaussianWhiteNoise", (np.nan,)),
        ("QuantizationNoise", (-0.1,)),
        ("QuantizationNoise", (np.inf,)),
        ("UniformNoise", (1.0, -1.0)),
        ("UniformNoise", (-np.inf, 1.0)),
    ],
)
def test_parameter_objects_reject_invalid_values(
    noise_api: Any, name: str, args: tuple[Any, ...]
) -> None:
    with pytest.raises(ValueError):
        _model(noise_api, name)(*args)
