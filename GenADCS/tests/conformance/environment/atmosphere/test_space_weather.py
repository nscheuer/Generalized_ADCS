"""Every backend reads the same record and evaluates the same indices.

Expected values are read by hand from the CelesTrak rows in
``tests/fixtures/space_weather`` (see the backend tests for the pymsis
density comparison).
"""

import warnings
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "space_weather"
CELESTRAK = FIXTURES / "SW-2024-03_2024-08.csv"
SYNTHETIC = FIXTURES / "SW-synthetic.csv"


def test_public_names(atmosphere_api: ModuleType) -> None:
    for name in ("from_csv", "from_arrays", "download", "indices", "covers"):
        assert callable(getattr(atmosphere_api.SpaceWeather, name))
    for name in ("FALLBACK_F107", "FALLBACK_F107A", "FALLBACK_AP"):
        assert hasattr(atmosphere_api.NRLMSISE00, name)


def test_celestrak_record(atmosphere_api: ModuleType) -> None:
    record = atmosphere_api.SpaceWeather.from_csv(CELESTRAK)
    assert (record.start_jd, record.end_jd) == (2460371.5, 2460528.5)
    assert record.f107.shape == (157,)
    # 2024-05-10 and the storm day 2024-05-11 (Ap 271), split at midnight.
    assert record.indices(2460441.5 - 1.0 / 86400.0) == (233.2, 176.2, 105.0)
    assert record.indices(2460441.5) == (223.4, 177.1, 271.0)
    # 2024-07-30's 400.7 sfu burst is replaced by its CENTER81 of 221.6.
    assert record.indices(2460522.625) == (221.6, 221.7, 15.0)


def test_synthetic_record(atmosphere_api: ModuleType) -> None:
    record = atmosphere_api.SpaceWeather.from_csv(SYNTHETIC)
    assert (record.start_jd, record.end_jd) == (2462503.5, 2462506.5)
    np.testing.assert_array_equal(record.f107, (100.0, 120.0, 130.0))
    np.testing.assert_array_equal(record.f107a, (120.0, 130.0, 115.0))
    np.testing.assert_array_equal(record.ap, (7.0, 9.0, 11.0))
    # Flags follow the previous day: 01-01 observed, 01-02 burst, 01-03 0 sfu.
    assert record.estimated.dtype == bool
    np.testing.assert_array_equal(record.estimated, (False, True, True))


def test_estimated_flags(atmosphere_api: ModuleType) -> None:
    record = atmosphere_api.SpaceWeather.from_csv(CELESTRAK)
    # Only 2024-07-31 uses a non-observed F10.7 (07-30's burst).
    assert np.flatnonzero(record.estimated).tolist() == [151]
    built = atmosphere_api.SpaceWeather.from_arrays(
        2462503.5, [1.0, 2.0], [1.0, 2.0], [1.0, 2.0], estimated=[False, True]
    )
    np.testing.assert_array_equal(built.estimated, (False, True))
    with pytest.raises(ValueError):
        atmosphere_api.SpaceWeather.from_arrays(2462503.5, [1.0], [1.0], [1.0], estimated=[True, True])


def test_density_warns_like_022(atmosphere_api: ModuleType) -> None:
    model = atmosphere_api.NRLMSISE00(space_weather=atmosphere_api.SpaceWeather.from_csv(CELESTRAK))
    position = np.array([6_778_137.0, 1_000_000.0, -500_000.0])

    def messages(jd: float, **pins: float) -> list[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.density(position, jd, **pins)
        return [str(w.message) for w in caught if str(w.message).startswith("NRLMSISE00:")]

    assert messages(2460441.5) == []
    (outside,) = messages(2460600.0)
    assert "2460371.5 to 2460528.5" in outside
    (estimated,) = messages(2460522.625)
    assert "interpolated or predicted" in estimated
    assert messages(2460600.0, f107=150.0, f107a=150.0, ap=4.0) == []
    assert len(messages(2460600.0, ap=4.0)) == 1


@pytest.mark.parametrize(
    "jd,expected",
    [
        (2462503.5, (100.0, 120.0, 8.0)),
        (2462506.4999, (130.0, 115.0, 8.0)),
        (2462506.5, (150.0, 150.0, 8.0)),
        (2462503.4999, (150.0, 150.0, 8.0)),
    ],
)
def test_pinned_recorded_fallback(atmosphere_api: ModuleType, jd: float, expected: tuple) -> None:
    record = atmosphere_api.SpaceWeather.from_csv(SYNTHETIC)
    model = atmosphere_api.NRLMSISE00(space_weather=record, ap=8.0)
    assert model.indices(jd) == expected
    assert atmosphere_api.NRLMSISE00().indices(jd) == (150.0, 150.0, 4.0)


def test_density_with_record_equals_density_with_hand_indices(atmosphere_api: ModuleType) -> None:
    model = atmosphere_api.NRLMSISE00(space_weather=atmosphere_api.SpaceWeather.from_csv(CELESTRAK))
    position = np.array([6_778_137.0, 1_000_000.0, -500_000.0])
    jd = 2460442.2708333335  # 2024-05-11T18:30 UTC
    explicit = atmosphere_api.NRLMSISE00().density(position, jd, f107=223.4, f107a=177.1, ap=271.0)
    assert model.density(position, jd) == explicit


def test_backends_agree_on_density(atmosphere_api: ModuleType) -> None:
    from GenADCS.backends.python.environment.atmosphere import NRLMSISE00, SpaceWeather

    reference = NRLMSISE00(space_weather=SpaceWeather.from_csv(CELESTRAK))
    model = atmosphere_api.NRLMSISE00(space_weather=atmosphere_api.SpaceWeather.from_csv(CELESTRAK))
    position = np.array([6_778_137.0, 1_000_000.0, -500_000.0])
    for jd in (2460373.5, 2460441.0, 2460441.5, 2460522.625, 2460600.0):
        assert model.indices(jd) == reference.indices(jd)
        np.testing.assert_allclose(model.density(position, jd), reference.density(position, jd), rtol=1e-9)
