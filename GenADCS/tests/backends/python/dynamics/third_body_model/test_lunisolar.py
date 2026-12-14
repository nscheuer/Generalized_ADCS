from types import SimpleNamespace
import pickle

import numpy as np
import pytest

from GenADCS.backends.python.dynamics.third_body_model import (
    LunisolarForceModel,
    lunisolar_acceleration,
)


class _MockEphemeris:
    """Minimal SPK-backed ephemeris exposing the prepared-array interface."""

    def __init__(self) -> None:
        self._segments = np.array([[1, 2, 3, 4, 5]], dtype=np.int64)
        self._times = np.array([[0.0, 1.0]])
        self._data = np.zeros((1, 3))

    @property
    def segments(self) -> np.ndarray:
        return self._segments

    @property
    def times(self) -> np.ndarray:
        return self._times

    @property
    def data(self) -> np.ndarray:
        return self._data


def test_lunisolar_differential_acceleration_is_finite_and_small() -> None:
    a = lunisolar_acceleration(
        np.array([7e6, 0.0, 0.0]),
        np.array([1.5e11, 0.0, 0.0]),
        np.array([0.0, 3.8e8, 0.0]),
        1.3271244e20,
        4.902800076e12,
    )
    assert np.isfinite(a).all() and 1e-8 < np.linalg.norm(a) < 1e-5


@pytest.mark.parametrize(
    "sun,moon", [(np.zeros(3), np.ones(3)), (np.ones(3), np.zeros(3))]
)
def test_lunisolar_rejects_zero_separation(sun: np.ndarray, moon: np.ndarray) -> None:
    with pytest.raises(ValueError, match="distance must be nonzero"):
        lunisolar_acceleration(np.zeros(3), sun, moon, 1.0, 1.0)


@pytest.mark.parametrize("mass", [0.0, -1.0, np.nan])
def test_lunisolar_model_rejects_invalid_mass(mass: float) -> None:
    with pytest.raises(ValueError, match="mass must be finite and positive"):
        LunisolarForceModel(
            SimpleNamespace(mass=mass),
            SimpleNamespace(_segments=[], _times=[], _data=[]),
        )


def test_lunisolar_model_pickle_rebinds_arrays_from_ephemeris() -> None:
    """Pickle stores the ephemeris reference; ``__setstate__`` rebuilds views.

    The copied ``segments``/``times``/``data`` arrays are rebound from the
    ephemeris on unpickle, so the identity checks in the coupled dynamics
    ``_prepare`` keep working across a multiprocessing round trip.
    """
    ephemeris = _MockEphemeris()
    model = LunisolarForceModel(SimpleNamespace(mass=10.0), ephemeris)

    restored = pickle.loads(pickle.dumps(model))

    assert restored.mass == 10.0
    assert restored.ephemeris is not ephemeris
    assert restored.segments is restored.ephemeris._segments
    assert restored.times is restored.ephemeris._times
    assert restored.data is restored.ephemeris._data
    np.testing.assert_array_equal(restored.segments, ephemeris.segments)
    np.testing.assert_array_equal(restored.times, ephemeris.times)
    np.testing.assert_array_equal(restored.data, ephemeris.data)
