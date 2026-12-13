"""Python-to-native conversion of the C++ and Rust space-weather API."""

from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "space_weather"
SYNTHETIC = FIXTURES / "SW-synthetic.csv"


@pytest.fixture(params=("cpp", "rust"), ids=("cpp", "rust"))
def atmosphere(request: Any) -> ModuleType:
    return import_module(f"GenADCS.backends.{request.param}.environment.atmosphere")


def test_from_csv_accepts_str_and_path_and_returns_float_arrays(atmosphere: ModuleType) -> None:
    for path in (SYNTHETIC, str(SYNTHETIC)):
        record = atmosphere.SpaceWeather.from_csv(path)
        for name in ("f107", "f107a", "ap"):
            values = getattr(record, name)
            assert isinstance(values, np.ndarray) and values.dtype == np.float64
            assert values.shape == (3,)
        assert isinstance(record.start_jd, float) and isinstance(record.end_jd, float)
        assert "SpaceWeather" in repr(record)


def test_arrays_accept_lists_tuples_and_numpy(atmosphere: ModuleType) -> None:
    record = atmosphere.SpaceWeather(2462503.5, [1.0, 2.0], (3.0, 4.0), np.array([5, 6]))
    same = atmosphere.SpaceWeather.from_arrays(2462503.5, [1.0, 2.0], [3.0, 4.0], [5.0, 6.0])
    np.testing.assert_array_equal(record.ap, same.ap)
    assert record.indices(2462504.75) == (2.0, 4.0, 6.0)
    assert isinstance(record.indices(2462504.75), tuple)
    assert record.covers(2462503.5) is True and record.covers(2462505.5) is False


def test_native_errors_become_value_errors(atmosphere: ModuleType) -> None:
    with pytest.raises(ValueError):
        atmosphere.SpaceWeather(2462503.0, [1.0], [1.0], [1.0])
    with pytest.raises(ValueError):
        atmosphere.SpaceWeather(2462503.5, [1.0], [1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        atmosphere.SpaceWeather.from_csv(FIXTURES / "missing.csv")
    with pytest.raises(ValueError):
        atmosphere.SpaceWeather.from_csv(SYNTHETIC).indices(2462506.5)


def test_nrlmsise00_keywords_getters_and_record_identity(atmosphere: ModuleType) -> None:
    record = atmosphere.SpaceWeather.from_csv(SYNTHETIC)
    model = atmosphere.NRLMSISE00(space_weather=record, f107a=99.0)
    assert (model.f107, model.f107a, model.ap) == (None, 99.0, None)
    assert model.space_weather is record or model.space_weather.start_jd == record.start_jd
    assert atmosphere.NRLMSISE00().space_weather is None
    assert model.indices(2462505.0) == (120.0, 99.0, 9.0)
    assert (model.FALLBACK_F107, model.FALLBACK_F107A, model.FALLBACK_AP) == (150.0, 150.0, 4.0)
    with pytest.raises(TypeError):
        atmosphere.NRLMSISE00(150.0)  # keyword-only, as in 0.2.2
    with pytest.raises(ValueError):
        atmosphere.NRLMSISE00(ap=float("nan"))


def test_density_keywords_override_configured_indices(atmosphere: ModuleType) -> None:
    model = atmosphere.NRLMSISE00(space_weather=atmosphere.SpaceWeather.from_csv(SYNTHETIC))
    position = np.array([6_778_137.0, 0.0, 0.0])
    jd = 2462505.0  # 2030-01-03: 120, 130, 9
    assert model.density(position, jd) == atmosphere.nrlmsise00_density(position, jd, 120.0, 130.0, 9.0)
    assert model.density(position, jd, ap=4.0) == atmosphere.nrlmsise00_density(position, jd, 120.0, 130.0, 4.0)
    assert model.density([6_778_137.0, 0.0, 0.0], jd) == model.density(position, jd)
