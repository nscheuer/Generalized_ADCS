"""Without a model satellite, a filter assumes no misalignment or bias, whatever the sensor.

Each attitude sensor runs alone with a misalignment and a bias. The default
must match a model satellite whose sensor was built by hand without them, and
must differ from a filter that is given the true values.
"""

from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF
from GenADCS.backends.shared.sensor_records import lower_sensors, nominal_sensors

EPOCH = 2_461_000.5
POSITION = np.array([-7.0e6, 0.0, 0.0])  # on the sunlit side at EPOCH
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
MISALIGNMENT = np.array([1.0, 0.01, -0.015, 0.005]) / np.sqrt(1.00035)  # about 2 degrees
READINGS = {
    "Gyroscope": "gyroscope_reading",
    "Magnetometer": "magnetometer_reading",
    "AutonomousStarTracker": "autonomous_star_tracker_reading",
    "CoarseSunSensor": "coarse_sun_sensor_reading",
    "FineSunSensor": "fine_sun_sensor_reading",
    "FineEarthSensor": "fine_earth_sensor_reading",
}


def _facing(direction: np.ndarray) -> np.ndarray:
    """Mounting that turns a body direction to 0.2 rad from the sensor's z axis."""
    unit = direction / np.linalg.norm(direction)
    seen = np.array([0.0, np.sin(0.2), np.cos(0.2)])
    q = np.concatenate(([1.0 + unit @ seen], np.cross(unit, seen)))
    return q / np.linalg.norm(q)


def _sensor(api: ModuleType, name: str, errors: bool) -> Any:
    sun = DE421().sun_position_eci(EPOCH) - POSITION
    target = -POSITION if name == "FineEarthSensor" else sun
    mount = (np.zeros(3), _facing(target), MISALIGNMENT if errors else IDENTITY)
    size = float(errors)
    cls = getattr(api, name)
    if name == "Gyroscope":
        return cls(*mount, 5.0, 1e-8 * np.eye(3), size * np.array([1e-3, -2e-3, 3e-3]))
    if name == "Magnetometer":
        return cls(*mount, 1e-3, 1e-16 * np.eye(3), size * np.array([1e-6, -2e-6, 3e-6]))
    if name == "AutonomousStarTracker":
        # It applies no bias, so only the misalignment is an error.
        return cls(*mount, np.pi, 1e-8 * np.eye(3), np.zeros(3), 0.01)
    if name == "CoarseSunSensor":
        return cls(*mount, np.array([0.0, 0.0, 1.0]), 1.0, 2.0, 1e-6, size * 0.05, 1.5)
    if name in ("FineSunSensor", "FineEarthSensor"):
        bias = size * np.array([0.01, -0.02])
        return cls(*mount, 1e-8 * np.eye(2), bias, np.array([1.0, 1.0]))
    if name == "GNSS":
        return cls(np.diag([4.0] * 3 + [0.01] * 3), size * np.arange(1.0, 7.0))
    return cls(*mount, 6.0, 1e-4 * np.eye(3), size * np.array([0.1, 0.2, 0.3]))


def _satellite(sensor: Any) -> Satellite:
    covariance = np.diag([1e-2] * 3 + [1e-4] * 3)
    estimator = AttitudeMEKF(IDENTITY, np.zeros(3), covariance, 1e-8)
    return Satellite(
        SatelliteGeometry(4.0, np.eye(3)), ADCSSubsystem(sensors=[sensor], estimator=estimator)
    )


def _run(satellite: Satellite, backend: str, name: str, model: Any) -> dict[str, np.ndarray]:
    result = simulate(
        satellite,
        Environment(magnetic_field=IGRF14(), ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        State(
            AttitudeState(IDENTITY, np.array([0.01, -0.02, 0.005])),
            OrbitalState.from_cartesian(POSITION, np.array([0.0, 7500.0, 0.0]), EPOCH),
        ),
        CoupledSolver(CoupledRK4Propagator(0.5), tf=2.0, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        resultsformat=ResultsFormat(
            estimated_attitude=True, estimated_rate=True, **{READINGS[name]: True}
        ),
        seed=5,
        model_satellite=model,
    )
    return result.satellites["sat_000"].fields


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("name", READINGS)
def test_default_filter_does_not_know_the_errors(
    adcs_api: ModuleType, name: str, backend: str
) -> None:
    api = import_module(f"{adcs_api.__name__}.sensors")
    satellite = _satellite(_sensor(api, name, errors=True))
    default = _run(satellite, backend, name, None)
    by_hand = _run(satellite, backend, name, _satellite(_sensor(api, name, errors=False)))
    told = _run(satellite, backend, name, satellite)
    assert np.isfinite(default[READINGS[name]]).all()
    np.testing.assert_array_equal(default[READINGS[name]], told[READINGS[name]])
    for field in ("estimated_attitude", "estimated_rate"):
        np.testing.assert_array_equal(default[field], by_hand[field], err_msg=field)
    difference = max(
        float(np.max(np.abs(default[field] - told[field])))
        for field in ("estimated_attitude", "estimated_rate")
    )
    assert difference > 1e-4


@pytest.mark.parametrize("name", (*READINGS, "GNSS", "Accelerometer"))
def test_only_the_misalignment_and_bias_are_removed(adcs_api: ModuleType, name: str) -> None:
    api = import_module(f"{adcs_api.__name__}.sensors")
    sensor = _sensor(api, name, errors=True)
    sensor.enabled = False
    expected = _sensor(api, name, errors=False)
    expected.enabled = False
    nominal = nominal_sensors([sensor])
    assert nominal is not None
    assert type(nominal[0]) is type(sensor)
    assert lower_sensors(nominal) == lower_sensors([expected])
    assert nominal_sensors([expected]) is None
