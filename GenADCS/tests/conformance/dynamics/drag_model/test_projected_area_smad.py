"""Drag force and torque models evaluated with the tabulated SMAD atmosphere."""

from importlib import import_module
from typing import Any

import numpy as np

R_E_KM = 6378.1363
OMEGA_EARTH = 7.2921150e-5


def test_drag_models_use_smad_density(dynamics_api: Any) -> None:
    name = dynamics_api.__name__.split(".")[2]
    environment_api = import_module(f"GenADCS.backends.{name}.environment")
    hardware_api = import_module(f"GenADCS.backends.{name}.hardware")
    panel = hardware_api.SatellitePanel(
        orientation=(0.0, 0.0, 0.0),
        position=(0.5, 0.0, 0.0),
        dimensions=(1.0, 2.0),
        eta_s=0.0,
        eta_d=0.0,
        eta_a=1.0,
        cd=2.2,
    )
    geometry = hardware_api.SatelliteGeometry(4.0, np.eye(3), panels=[panel])
    env = environment_api.Environment(atmosphere=environment_api.SMADAtmosphere())
    radius = (R_E_KM + 400.0) * 1000.0
    position = np.array([radius, 0.0, 0.0])
    velocity = np.array([0.0, 0.0, 7600.0])
    quaternion = np.array([1.0, 0.0, 0.0, 0.0])

    force = dynamics_api.ProjectedAreaDragForceModel(geometry).evaluate(
        position, velocity, quaternion, 2451545.0, env
    )
    torque = dynamics_api.ProjectedAreaDragTorqueModel(geometry).evaluate(
        position, velocity, quaternion, 2451545.0, env
    )

    # Flat plate, normal +Z, table density 3.29e-12 kg/m^3 at 400 km.
    v_rel = velocity - np.array([0.0, OMEGA_EARTH * radius, 0.0])
    speed = float(np.linalg.norm(v_rel))
    expected = -0.5 * 3.29e-12 * speed * 2.0 * 2.2 * (v_rel[2] / speed) * v_rel
    np.testing.assert_allclose(force, expected, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(torque, np.cross([0.5, 0.0, 0.0], expected), rtol=1e-9, atol=1e-30)
