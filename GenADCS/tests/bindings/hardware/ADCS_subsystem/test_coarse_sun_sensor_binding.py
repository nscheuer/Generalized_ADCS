"""Binding surface of the native coarse Sun sensor's earthshine options."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

import GenADCS
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor as PythonCoarseSunSensor,
)
from GenADCS.backends.shared.simulationresult.satellite_configuration import (
    from_satellite,
    to_satellite,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
POSITION = np.array([6878137.0, 0.0, 0.0])
SUN = 1.495978707e11 * np.array([1.0, 0.0, 0.0]) - POSITION


def _args() -> tuple[Any, ...]:
    return (np.zeros(3), IDENTITY, IDENTITY, np.array([-1.0, 0.0, 0.0]), 0.5, 10.0,
            1e-4, 0.0, np.pi / 2.0, False)


def test_earthshine_keywords_attributes_and_position(subsystem_backend: Any) -> None:
    css = import_module(f"{subsystem_backend.__name__}.sensors").CoarseSunSensor
    sensor = css(*_args(), albedo=0.3, earth_radius=6378137.0)
    assert sensor.albedo == 0.3 and sensor.earth_radius == 6378137.0
    # albedo and earth_radius are keyword-only, as in the Python sensor.
    with pytest.raises(TypeError):
        css(*_args(), 0.3)
    sensor.albedo = 0.2
    sensor.earth_radius = 6.4e6
    assert sensor.albedo == 0.2 and sensor.earth_radius == 6.4e6
    with pytest.raises(ValueError):
        sensor.earth_radius = -1.0
    # `position` is optional and may be passed by keyword or as None.
    plain = sensor.noiseless_biasfree_measurement(SUN, IDENTITY, position=None)
    assert plain == sensor.noiseless_biasfree_measurement(SUN, IDENTITY) == 0.0
    assert sensor.noisy_biased_measurement(SUN, IDENTITY, position=POSITION) >= 0.0
    for method, delta in (
        ("jacobian_relative_quaternion", IDENTITY),
        ("jacobian_relative_mrp", np.zeros(3)),
        ("jacobian_relative_angle_vector", np.zeros(3)),
    ):
        row = getattr(sensor, method)(SUN, IDENTITY, delta, position=POSITION)
        assert np.asarray(row).shape == (3,)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_saved_configuration_keeps_earthshine(backend: str) -> None:
    sensors = [PythonCoarseSunSensor(*_args(), albedo=0.3, earth_radius=6.4e6),
               PythonCoarseSunSensor(*_args())]
    sat = GenADCS.Satellite(
        GenADCS.SatelliteGeometry(4.0, np.diag([0.0333, 0.0333, 0.00667])),
        adcs=GenADCS.ADCSSubsystem(N=1, sensors=sensors),
    )
    rebuilt = to_satellite(from_satellite(sat, backend), backend).adcs.sensors
    assert (rebuilt[0].albedo, rebuilt[0].earth_radius) == (0.3, 6.4e6)
    assert (rebuilt[1].albedo, rebuilt[1].earth_radius) == (0.0, 6378137.0)
