"""Backend namespaces and a fully configured run for the run-config tests."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

BACKEND_NAMES = {"python": "Python", "cpp": "C", "rust": "Rust"}
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
# Neither value is exact in float32, so a codec that loses precision fails the tests.
EPOCH_JD = 2461000.5 + 1.0 / 3.0
X0 = 6_878_137.3


def load_backend(name: str) -> SimpleNamespace:
    def module(path: str):
        return import_module(f"GenADCS.backends.{name}.{path}")

    return SimpleNamespace(
        name=name,
        backend=BACKEND_NAMES[name],
        env=module("environment"),
        gravity=module("environment.gravity"),
        config=module("config"),
        dynamics=module("dynamics"),
        hardware=module("hardware"),
        sensors=module("hardware.ADCS_subsystem.sensors"),
        propagation=module("propagation"),
        solver=module("solver"),
        state=module("state"),
        simulate=module("simulate").simulate,
        simulate_constellation=module("simulate_constellation").simulate_constellation,
        ResultsFormat=module("simulate").ResultsFormat,
    )


@pytest.fixture(params=tuple(BACKEND_NAMES), ids=lambda name: name)
def api(request: Any) -> SimpleNamespace:
    try:
        return load_backend(request.param)
    except ImportError as exc:
        pytest.fail(f"{request.param} backend is unavailable; build its extension first: {exc}")


def geometry(api: SimpleNamespace):
    hw = api.hardware
    panels = [
        hw.SatellitePanel((0.05, 0.0, 0.0), (0.0, 1.5707963267948966, 0.0), (0.1, 0.2), 0.1, 0.2, 0.7, 2.2),
        hw.SatellitePanel((0.0, -0.05, 0.01), (1.5707963267948966, 0.0, 0.0), (0.1, 0.3), 0.3, 0.3, 0.4, 2.0),
    ]
    return hw.SatelliteGeometry(4.0, np.diag([0.031, 0.029, 0.011]), panels, [0.001, -0.002, 0.0])


def satellite(api: SimpleNamespace, sensors: bool = True):
    hw = api.hardware
    adcs = hw.ADCSSubsystem(
        [hw.ReactionWheel(ZERO, axis, 1.2e-5, 2e-3, 1e-2) for axis in np.eye(3)],
        [hw.Magnetorquer(ZERO, axis, 0.2) for axis in np.eye(3)],
    )
    if sensors:
        adcs.sensors = [
            api.sensors.Gyroscope(ZERO, IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, np.array([1e-4, -2e-4, 5e-5])),
            api.sensors.Magnetometer(ZERO, IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-16, np.zeros(3)),
        ]
        adcs.N = 2
    return hw.Satellite(geometry(api), adcs)


def environment(api: SimpleNamespace):
    return api.env.Environment(atmosphere=api.env.NRLMSISE00(), magnetic_field=api.env.IGRF14(),
                               j_gravity=api.gravity.J2(), ephemeris=api.env.DE421())


def full_dynamics(api: SimpleNamespace, env):
    d, geom = api.dynamics, geometry(api)
    return api.config.DynamicsConfig(
        forces=[d.ZonalForceModel(geom, env, degrees=(2, 3)), d.ProjectedAreaDragForceModel(geom),
                d.ProjectedAreaSRPForceModel(geom), d.LunisolarForceModel(geom, env.ephemeris)],
        torques=[d.StaticGravityGradientModel(geom), d.ProjectedAreaDragTorqueModel(geom),
                 d.ProjectedAreaSRPTorqueModel(geom), d.StaticResidualDipoleModel(np.array([1e-3, -2e-3, 5e-4]))],
    )


def cartesian_state(api: SimpleNamespace, offset: float = 0.0):
    st = api.state
    return st.State(
        st.AttitudeState(np.array([0.96, 0.1, -0.2, 0.15]), np.array([0.01, -0.02, 0.03])),
        st.OrbitalState.from_cartesian([X0 + offset, 0.0, 0.0], [0.0, 5000.0, 5612.6], EPOCH_JD),
        st.InternalState(wheel_momentum=np.array([1e-4, 0.0, -2e-4])),
    )


def keplerian_state(api: SimpleNamespace):
    st = api.state
    return st.State(
        st.AttitudeState(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0.0, 0.001, -0.002])),
        st.OrbitalState.from_keplerian(X0, 0.001, 0.9, 0.1, 0.2, 0.3, EPOCH_JD),
        st.InternalState(wheel_momentum=np.zeros(3)),
    )
