"""Coarse Sun sensor pair across the C++ and Rust Python bindings.

Checks argument conversion (a scalar or a (positive, negative) sensitivity, a
bias value or a bias model), the exposed attributes, the C++ conversion used by
``simulate`` and the saved-configuration round trip that rebuilds a result's
satellite. Expected values are the constructor arguments.
"""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.cpp.simulate import _to_cpp_sensor
from GenADCS.backends.python.bias import Bias
from GenADCS.backends.shared.simulationresult.satellite_configuration import (
    from_satellite,
    to_satellite,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
QUARTER = np.array([np.cos(0.1), 0.0, np.sin(0.1), 0.0])


def _pair(module: Any, sensitivity: Any = (0.3, 0.2), bias: Any = 0.01) -> Any:
    return module.CoarseSunSensorPair(
        np.array([0.1, 0.2, 0.3]),
        QUARTER,
        IDENTITY,
        np.array([0.0, 3.0, 0.0]),
        sensitivity,
        4e-6,
        bias,
        estimate_bias=True,
    )


def test_attributes_and_sensitivity_forms(subsystem_backend: Any) -> None:
    sensors = import_module(f"{subsystem_backend.__name__}.sensors")
    pair = _pair(sensors)
    np.testing.assert_allclose(pair.position, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(pair.orientation, QUARTER)
    np.testing.assert_allclose(pair.axis, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(pair.sensitivity, [0.3, 0.2])
    assert pair.noise_variance == 4e-6
    assert pair.noise_std == pytest.approx(2e-3)
    assert pair.bias == 0.01
    assert pair.estimate_bias is True
    assert pair.enabled is True
    np.testing.assert_allclose(_pair(sensors, 0.4).sensitivity, [0.4, 0.4])
    np.testing.assert_allclose(_pair(sensors, [0.4]).sensitivity, [0.4, 0.4])
    with pytest.raises((ValueError, TypeError)):
        _pair(sensors, (0.3, 0.2, 0.1))
    with pytest.raises((ValueError, TypeError)):
        _pair(sensors, (0.3, -0.2))
    modelled = _pair(sensors, bias=Bias([0.02], [1e-5], scale_factor_error=[0.1]))
    assert modelled.bias == 0.02
    np.testing.assert_allclose(modelled.bias_model.scale_factor_error, [0.1])
    np.testing.assert_allclose(modelled.bias_model.std_bias, [1e-5])


def test_cpp_conversion_keeps_the_configuration() -> None:
    import GenADCS.backends.cpp.hardware.ADCS_subsystem.sensors as cpp_sensors

    source = _pair(
        import_module("GenADCS.backends.python.hardware.ADCS_subsystem.sensors"),
        bias=Bias([0.02], [1e-5], scale_factor_error=[0.1]),
    )
    source.enabled = False
    converted = _to_cpp_sensor(source, cpp_sensors)
    assert isinstance(converted, cpp_sensors.CoarseSunSensorPair)
    np.testing.assert_allclose(converted.axis, source.axis)
    np.testing.assert_allclose(converted.sensitivity, source.sensitivity)
    assert converted.noise_variance == source.noise_variance
    assert converted.bias == source.bias
    np.testing.assert_allclose(converted.bias_model.scale_factor_error, [0.1])
    assert converted.estimate_bias is True
    assert converted.enabled is False


@pytest.mark.parametrize("backend", ("cpp", "rust"))
def test_saved_configuration_rebuilds_the_pair(backend: str) -> None:
    sensors = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors")
    pair = _pair(sensors)
    pair.enabled = False
    hardware = import_module(f"GenADCS.backends.{backend}.hardware")
    satellite = hardware.Satellite(
        hardware.SatelliteGeometry(4.0, np.diag([0.031, 0.029, 0.011])),
        hardware.ADCSSubsystem(sensors=[pair]),
    )
    name = "C" if backend == "cpp" else "Rust"
    saved = from_satellite(satellite, name)
    rebuilt = to_satellite(saved, name).adcs.sensors[0]
    assert isinstance(rebuilt, sensors.CoarseSunSensorPair)
    np.testing.assert_allclose(rebuilt.axis, pair.axis)
    np.testing.assert_allclose(rebuilt.sensitivity, pair.sensitivity)
    np.testing.assert_allclose(rebuilt.orientation, pair.orientation)
    assert rebuilt.noise_variance == pair.noise_variance
    assert rebuilt.bias == pair.bias
    assert rebuilt.enabled is False and rebuilt.estimate_bias is True
    sun = np.array([0.2, -0.7, 0.4])
    assert rebuilt.noiseless_biased_measurement(sun, IDENTITY) == pytest.approx(
        pair.noiseless_biased_measurement(sun, IDENTITY), abs=1e-15
    )
