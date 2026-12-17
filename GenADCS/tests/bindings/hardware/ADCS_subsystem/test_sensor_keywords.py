"""Keyword inputs match the Python sensor API on the C++ bindings."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
DIRECTION = np.array([0.0, 0.0, 1.0])
VECTOR = np.array([0.1, 0.2, -0.3])


def _sensor(api: Any, name: str) -> Any:
    cls = getattr(api, name)
    if name == "GNSS":
        return cls(noise=1e-8 * np.eye(6), bias=np.zeros(6))
    mount = dict(position=np.zeros(3), orientation=IDENTITY, misalignment=IDENTITY)
    if name in ("FineSunSensor", "FineEarthSensor"):
        return cls(
            **mount, noise=1e-8 * np.eye(2), bias=np.zeros(2), fov_half_angles=np.ones(2)
        )
    if name == "CoarseSunSensor":
        return cls(
            **mount, normal=DIRECTION, sensitivity=1.0, saturation_value=10.0,
            noise_variance=1e-8, bias=0.0, fov_half_angle=1.0,
        )
    return cls(**mount, saturation_value=10.0, noise=1e-8 * np.eye(3), bias=np.zeros(3))


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize(
    "name, inputs, expected",
    [
        ("Gyroscope", dict(angular_velocity_body=VECTOR), VECTOR),
        ("Magnetometer", dict(field_inertial=VECTOR, attitude=IDENTITY), VECTOR),
        (
            "Accelerometer",
            dict(acceleration_inertial=VECTOR, gravity_inertial=DIRECTION, attitude=IDENTITY),
            VECTOR - DIRECTION,
        ),
        (
            "GNSS",
            dict(position_inertial=VECTOR, velocity_inertial=DIRECTION),
            np.r_[VECTOR, DIRECTION],
        ),
        ("AutonomousStarTracker", dict(attitude=IDENTITY), IDENTITY),
        ("CoarseSunSensor", dict(sun_inertial=DIRECTION, attitude=IDENTITY), 1.0),
        ("FineSunSensor", dict(sun_inertial=DIRECTION, attitude=IDENTITY), np.zeros(2)),
        ("FineEarthSensor", dict(earth_inertial=DIRECTION, attitude=IDENTITY), np.zeros(2)),
    ],
)
def test_sensor_keywords(
    backend: str, name: str, inputs: dict[str, Any], expected: Any
) -> None:
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors")
    sensor = _sensor(api, name)
    # Reverse the order so the call depends on the names, including the Earth
    # direction on the C++ sensor that inherits from the Sun sensor.
    kwargs = dict(reversed(inputs.items()))
    for kind in (
        "noiseless_biasfree", "noiseless_biased", "noisy_biasfree", "noisy_biased"
    ):
        method = getattr(sensor, f"{kind}_measurement")
        reading = method(**kwargs)
        assert np.shape(reading) == np.shape(expected)
        if kind.startswith("noiseless"):
            np.testing.assert_allclose(reading, expected, atol=1e-14)

    if name in ("Gyroscope", "GNSS"):
        return
    if name == "AutonomousStarTracker":
        np.testing.assert_allclose(
            sensor.residual(estimated_attitude=IDENTITY, measured_attitude=IDENTITY),
            np.zeros(3),
        )
        kwargs = {}
    else:
        assert np.isfinite(
            sensor.jacobian_relative_quaternion(delta_quaternion=IDENTITY, **kwargs)
        ).all()
    assert np.isfinite(sensor.jacobian_relative_mrp(delta_mrp=VECTOR, **kwargs)).all()
    assert np.isfinite(
        sensor.jacobian_relative_angle_vector(delta_angle=VECTOR, **kwargs)
    ).all()
    if name == "Magnetometer":
        information = sensor.fisher_information_matrix(field_covariance=np.eye(3), **kwargs)
        assert information.shape == (3, 3)
