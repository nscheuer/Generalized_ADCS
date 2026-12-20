"""An epoch outside a model's data raises the same ValueError on every backend."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

POSITION = np.array([6778137.0, 0.0, 0.0])
VELOCITY = np.array([0.0, 7668.0, 0.0])
JD_1890 = 2411368.5  # 1890-01-01, before IGRF-14 and DE421
JD_1990 = 2447892.5  # 1990-01-01, before CHAOS-8.7
JD_2031 = 2462867.5  # 2031-01-01, after IGRF-14
JD_2080 = 2480563.5  # 2080-01-01, after DE421


class Environment:
    def __init__(self, backend: str) -> None:
        package = f"GenADCS.backends.{backend}.environment"
        self.magnetic_field_model = import_module(f"{package}.magnetic_field_model")
        self.ephemeris = import_module(f"{package}.ephemeris")


@pytest.fixture(params=("python", "cpp", "rust"), ids=lambda name: name)
def environment(request: Any) -> Environment:
    try:
        return Environment(request.param)
    except ImportError as exc:
        pytest.fail(f"{request.param} environment backend unavailable: {exc}")


@pytest.mark.parametrize("utc_jd", (JD_1890, JD_2031))
def test_igrf14_epoch_outside_coefficients_is_value_error(
    environment: Environment, utc_jd: float
) -> None:
    model = environment.magnetic_field_model.IGRF14()
    message = "IGRF-14 coefficients cover 1900-01-01 to 2030-01-01"
    with pytest.raises(ValueError, match=message):
        model.field(POSITION, utc_jd)
    with pytest.raises(ValueError, match=message):
        model.field_and_rate_inertial_tesla(POSITION, VELOCITY, utc_jd)


@pytest.mark.parametrize("utc_jd", (JD_1990, JD_2080))
def test_chaos8_epoch_outside_coefficients_is_value_error(
    environment: Environment, utc_jd: float
) -> None:
    model = environment.magnetic_field_model.CHAOS8()
    message = "Epoch outside CHAOS-8.7 core coefficient range"
    with pytest.raises(ValueError, match=message):
        model.field(POSITION, utc_jd)
    with pytest.raises(ValueError, match=message):
        model.field_and_rate_inertial_tesla(POSITION, VELOCITY, utc_jd)


@pytest.mark.parametrize("tdb_jd", (JD_1890, JD_2080))
def test_de421_epoch_outside_kernel_is_value_error(environment: Environment, tdb_jd: float) -> None:
    ephemeris = environment.ephemeris.DE421()
    message = "no SPK segment covers the requested target and epoch"
    for body in (0, 2):
        with pytest.raises(ValueError, match=message):
            ephemeris.position(body, tdb_jd)
        with pytest.raises(ValueError, match=message):
            ephemeris.velocity(body, tdb_jd)
