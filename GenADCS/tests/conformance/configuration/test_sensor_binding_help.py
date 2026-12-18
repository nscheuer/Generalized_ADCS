"""The common sensor API must explain measurements in Python help()."""

from importlib import import_module
from types import ModuleType

import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem import sensors

METHODS = (
    "advance_bias",
    "noiseless_",
    "noisy_",
    "jacobian_",
    "availability",
    "fisher_information_matrix",
)


@pytest.mark.parametrize("backend", ("cpp", "rust"))
@pytest.mark.parametrize("name", sorted(set(sensors.__all__) - {"Sensor"}))
def test_native_sensor_help(backend: str, name: str) -> None:
    native: ModuleType = import_module(
        f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors"
    )
    reference = getattr(sensors, name)
    model = getattr(native, name)
    public = [
        key
        for key in dir(reference)
        if key.startswith(METHODS) and callable(getattr(reference, key))
    ]
    assert public
    for key in public:
        text = (getattr(model, key).__doc__ or "").strip()
        if text.startswith(key + "("):
            text = text.partition("\n")[2].strip()
        assert text, f"{backend}.{name}.{key} needs help beyond its signature"


@pytest.mark.parametrize("backend", ("cpp", "rust"))
@pytest.mark.parametrize(
    "name, quantity, units",
    [
        ("Accelerometer", "specific force", "m/s^2"),
        ("Gyroscope", "angular rate", "rad/s"),
        ("Magnetometer", "magnetic field", "tesla"),
        ("GNSS", "inertial position", "m/s"),
        ("CoarseSunSensor", "noise_variance", "radians"),
        ("FineEarthSensor", "fov_half_angles", "radians"),
        ("FineSunSensor", "fov_half_angles", "radians"),
        ("AutonomousStarTracker", "sun exclusion", "radians"),
    ],
)
def test_native_sensor_class_help(backend: str, name: str, quantity: str, units: str) -> None:
    """The API reference shows the class docstring even when it omits __init__."""
    native = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors")
    text = " ".join((getattr(native, name).__doc__ or "").lower().split())
    assert quantity in text and units in text
    if name != "GNSS":
        assert "body" in text and "scalar-first" in text
    if name == "AutonomousStarTracker":
        assert "fov_half_angle" in text and "star_fov_half_angle" in text
