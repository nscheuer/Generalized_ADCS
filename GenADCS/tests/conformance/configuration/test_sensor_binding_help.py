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
