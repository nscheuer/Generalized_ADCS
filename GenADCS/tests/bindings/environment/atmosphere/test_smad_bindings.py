"""Python-to-native conversion for SMADAtmosphere in the C++ and Rust backends."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest


@pytest.fixture(params=("cpp", "rust"), ids=("cpp", "rust"))
def environment_api(request: Any) -> Any:
    return import_module(f"GenADCS.backends.{request.param}.environment")


def test_smad_accepts_sequences_and_integer_tables(environment_api: Any) -> None:
    model = environment_api.SMADAtmosphere(altitude_range=(0, 500, 1000), rho_range=[1e-9, 1e-12, 1e-13])
    assert isinstance(model.altitude_range, np.ndarray)
    assert model.altitude_range.dtype == np.float64
    np.testing.assert_array_equal(model.altitude_range, [0.0, 500.0, 1000.0])
    np.testing.assert_allclose(model.log_density, np.log([1e-9, 1e-12, 1e-13]))
    assert isinstance(model.interpolate(500), float)
    assert isinstance(model.density([7.0e6, 0.0, 0.0]), float)
    assert model.density([[7.0e6, 0.0, 0.0]] * 2, 2451545.0).shape == (2,)
    assert model.interpolate(np.zeros((2, 3))).shape == (2, 3)


def test_smad_rejects_bad_shapes(environment_api: Any) -> None:
    model = environment_api.SMADAtmosphere()
    with pytest.raises(ValueError, match=r"\(3,\) or \(N, 3\)"):
        model.density(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="strictly ordered"):
        environment_api.SMADAtmosphere(altitude_range=[[0.0, 1.0]], rho_range=[[1.0, 0.5]])


def test_smad_round_trips_through_environment(environment_api: Any) -> None:
    env = environment_api.Environment(atmosphere=environment_api.SMADAtmosphere())
    assert type(env.atmosphere).__name__ == "SMADAtmosphere"
    assert env.atmosphere.interpolate(400.0) == pytest.approx(3.29e-12, rel=1e-13)
    np.testing.assert_allclose(
        env.atmosphere.velocity(np.array([7.0e6, 0.0, 0.0]), 0.0),
        [0.0, 7.2921150e-5 * 7.0e6, 0.0],
    )
