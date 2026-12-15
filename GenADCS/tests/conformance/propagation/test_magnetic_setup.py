"""Reject unavailable magnetic models before entering a compiled step."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer


@pytest.mark.parametrize("hardware", ("magnetorquer", "magnetometer"))
def test_magnetic_hardware_requires_builtin_field(
    propagation_backend: SimpleNamespace, hardware: str
) -> None:
    backend = propagation_backend
    prepare = import_module(
        f"GenADCS.backends.{backend.name}.propagation.coupled_propagators._coupled_dynamics"
    )._prepare
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    adcs = g.ADCSSubsystem()
    if hardware == "magnetorquer":
        adcs.magnetorquers = [g.Magnetorquer((0, 0, 0), (1, 0, 0), 0.1)]
    else:
        adcs.sensors = [
            Magnetometer(
                np.zeros(3), identity, identity, 1.0, 1e-18 * np.eye(3), np.zeros(3)
            )
        ]
    satellite = g.Satellite(g.SatelliteGeometry(1.0, np.eye(3)), adcs=adcs)
    dynamics = g.DynamicsConfig()

    # A same-name subclass can override the field calculation. The kernels
    # only know the bundled coefficients, so accepting it changes the model.
    subclass = type("WMM", (g.WMM,), {})
    for field in (None, object(), subclass()):
        with pytest.raises(ValueError, match="environment.magnetic_field"):
            prepare(satellite, g.Environment(magnetic_field=field), dynamics)

    for api in (g, backend.environment):
        for name, kind in (("IGRF14", 1), ("CHAOS8", 2), ("WMM", 3)):
            model = getattr(api, name)()
            runtime = prepare(satellite, g.Environment(magnetic_field=model), dynamics)
            assert runtime.magnetic_kind == kind
