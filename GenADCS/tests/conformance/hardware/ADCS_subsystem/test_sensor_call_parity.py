"""Sensor calls that take the same keywords and give the same result on every backend.

Issue #934: ``Sensor(..., owner=...)``, the ``earthshine`` keyword of
``scalar_sun_measurement`` and a one-element coarse Sun noise draw. The C++
backend binds neither the ``Sensor`` base class nor the measurement kernels,
so it has nothing to compare and skips.
"""

from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import kernels as reference

Q = np.array([1.0, 0.0, 0.0, 0.0])
SUN = np.array([0.0, 0.6, 0.8])
NORMAL = np.array([0.0, 0.0, 1.0])


def close(value: float, expected: float) -> bool:
    return abs(value - expected) <= 1e-14


def backend_name(adcs_api: ModuleType) -> str:
    return adcs_api.__name__.split(".")[2]


def sensor_class(adcs_api: ModuleType) -> Any:
    model = getattr(import_module(f"{adcs_api.__name__}.sensors"), "Sensor", None)
    if model is None:
        pytest.skip(f"the {backend_name(adcs_api)} backend binds no Sensor base class")
    return model


def kernels(adcs_api: ModuleType) -> Any:
    name = backend_name(adcs_api)
    if name == "python":
        return reference
    if name == "rust":
        return import_module(f"{adcs_api.__name__}._subsystem")
    pytest.skip(f"the {name} backend binds no measurement kernels")


def build_sensor(adcs_api: ModuleType, **kwargs: Any) -> Any:
    bias = import_module(f"GenADCS.backends.{backend_name(adcs_api)}.bias").Bias
    two_axis = bias(np.zeros(2), np.full(2, 1e-3))
    return sensor_class(adcs_api)(np.zeros(3), Q, Q, 10.0, np.eye(3) * 1e-4, two_axis, **kwargs)


@pytest.mark.parametrize(
    "kwargs, name",
    [({}, "Sensor"), ({"owner": None}, "Sensor"), ({"owner": "Imu"}, "Imu")],
)
def test_owner_names_the_sensor_in_bias_model_errors(
    adcs_api: ModuleType, kwargs: dict[str, Any], name: str
) -> None:
    message = f"^{name} bias model has 2 entries for a 3-output sensor$"
    with pytest.raises(ValueError, match=message):
        build_sensor(adcs_api, **kwargs)


def test_owner_is_keyword_only(adcs_api: ModuleType) -> None:
    model = sensor_class(adcs_api)
    with pytest.raises(TypeError):
        model(np.zeros(3), Q, Q, 10.0, np.eye(3), np.zeros(3), False, "Imu")
    sensor = model(np.zeros(3), Q, Q, 10.0, np.eye(3), np.zeros(3), owner="Imu")
    np.testing.assert_array_equal(sensor.bias, np.zeros(3))


# (sensitivity, bias, earthshine, with_bias, with_noise, draw, saturation)
Case = tuple[float, float, float, bool, bool, np.ndarray | None, float]
CASES: list[Case] = [
    (2.0, 0.0, 0.0, False, False, None, 10.0),
    (2.0, 0.1, 0.3, True, False, None, 10.0),
    (2.0, -0.2, 0.25, True, True, np.array([0.5]), 10.0),
    (2.0, 0.0, 0.7, False, False, None, 1.8),
    (2.0, 0.0, -5.0, False, False, None, 10.0),
]


@pytest.mark.parametrize("case", CASES)
def test_scalar_sun_measurement_takes_earthshine(adcs_api: ModuleType, case: Case) -> None:
    sensitivity, bias, earthshine, with_bias, with_noise, draw, saturation = case
    args = (SUN, Q, Q, Q, NORMAL, sensitivity, bias, 0.5, saturation, with_bias, with_noise)
    measured = kernels(adcs_api).scalar_sun_measurement(
        *args, noise_draw=draw, earthshine=earthshine
    )
    expected = sensitivity * 0.8 + earthshine + (bias if with_bias else 0.0)
    if with_noise and draw is not None:
        expected += 0.5 * float(draw[0])
    assert close(measured, min(max(expected, 0.0), saturation))
    assert measured == reference.scalar_sun_measurement(
        *args, noise_draw=draw, earthshine=earthshine
    )


def test_scalar_sun_earthshine_defaults_to_zero(adcs_api: ModuleType) -> None:
    measure = kernels(adcs_api).scalar_sun_measurement
    args = (SUN, Q, Q, Q, NORMAL, 2.0, 0.0, 0.5, 10.0, False, False)
    assert measure(*args) == measure(*args, None, 0.0)
    assert close(measure(*args), 1.6)
    assert close(measure(*args, None, 0.4), 2.0)


def test_scalar_sun_takes_a_one_element_draw(adcs_api: ModuleType) -> None:
    measure = kernels(adcs_api).scalar_sun_measurement
    args = (SUN, Q, Q, Q, NORMAL, 2.0, 0.0, 0.5, 10.0, False, True)
    one = measure(*args, np.array([0.5]))
    assert one == measure(*args, noise_draw=np.array([0.5]))
    assert close(one, 1.85)
