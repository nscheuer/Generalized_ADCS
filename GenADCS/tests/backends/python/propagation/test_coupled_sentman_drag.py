"""Sentman drag in the Python coupled equations of motion.

The expected force and torque come from the independent quadrature reference
in ``GenADCS/tests/conformance/dynamics/drag_model``. The density is the backend's
NRLMSISE-00, which is not under test here.
"""

import math

import numpy as np
import pytest

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    SentmanDragForceModel,
    SentmanDragTorqueModel,
)
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.atmosphere.atmospheric_model import (
    co_rotating_atmosphere_velocity,
)
from GenADCS.backends.python.environment.atmosphere.NRMLSISE00.nrlmsise00 import (
    NRLMSISE00,
    nrlmsise00_density,
)
from GenADCS.backends.python.hardware.satellite import Satellite
from GenADCS.backends.python.hardware.satellite_geometry import (
    SatelliteGeometry,
    SatellitePanel,
)
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    _derivative,
    _prepare,
)
from GenADCS.tests.conformance.dynamics.drag_model.sentman_reference import (
    body_force_torque,
    rotation_b_from_i,
)

JD = 2451545.0
INERTIA = np.diag((0.03, 0.035, 0.02))


def _geometry() -> SatelliteGeometry:
    h = math.pi / 2
    panels = [SatellitePanel((0.05, 0, 0), (0, h, 0), (0.1, 0.2)),
              SatellitePanel((-0.05, 0, 0), (0, -h, 0), (0.1, 0.2)),
              SatellitePanel((0, 0.05, 0), (-h, 0, 0), (0.1, 0.2)),
              SatellitePanel((0, 0, 0.1), (0, 0, 0), (0.1, 0.1)),
              SatellitePanel((0.0, 0.3, 0.1), (0.3, 0.2, 0.1), (0.3, 0.1))]
    return SatelliteGeometry(mass=4.0, inertia=INERTIA, panels=panels, center_of_mass=(0.01, -0.02, 0.005))


def _state() -> np.ndarray:
    q = np.array([0.9, 0.2, -0.3, 0.25]) / np.linalg.norm([0.9, 0.2, -0.3, 0.25])
    return np.concatenate([q, [0.01, -0.02, 0.03], [6.778137e6, 0.0, 0.0], [0.0, 6800.0, 3500.0]])


def _runtime(forces, torques):
    environment = Environment(atmosphere=NRLMSISE00())
    return _prepare(Satellite(geometry=_geometry()), environment, DynamicsConfig(forces=forces, torques=torques))


def test_derivative_uses_sentman_force_and_torque() -> None:
    geometry = _geometry()
    parameters = (1100.0, 250.0, 0.85, 16.0)
    runtime = _runtime([SentmanDragForceModel(geometry, *parameters)],
                       [SentmanDragTorqueModel(geometry, *parameters)])
    bare = _runtime([], [])
    y = _state()
    dy = _derivative(y, JD, runtime)
    dy_bare = _derivative(y, JD, bare)
    density = nrlmsise00_density(y[7:10], JD)
    flow_b = rotation_b_from_i(y[:4]) @ (y[10:13] - co_rotating_atmosphere_velocity(y[7:10], JD))
    force_b, torque = body_force_torque(flow_b, density, runtime.normals, runtime.arms, runtime.areas, *parameters)
    omega = y[4:7]
    expected_rate = np.linalg.solve(INERTIA, torque - np.cross(omega, INERTIA @ omega))
    np.testing.assert_allclose(dy[4:7], expected_rate, rtol=1e-11)
    expected_accel = rotation_b_from_i(y[:4]).T @ force_b / 4.0
    np.testing.assert_allclose(dy[10:13] - dy_bare[10:13], expected_accel, rtol=1e-8,
                               atol=1e-9 * np.linalg.norm(expected_accel))


def test_sentman_torque_with_projected_area_force() -> None:
    geometry = _geometry()
    mixed = _runtime([ProjectedAreaDragForceModel(geometry)], [SentmanDragTorqueModel(geometry)])
    projected = _runtime([ProjectedAreaDragForceModel(geometry)], [ProjectedAreaDragTorqueModel(geometry)])
    assert (mixed.sentman_force, mixed.sentman_torque) == (False, True)
    y = _state()
    dy_mixed, dy_projected = _derivative(y, JD, mixed), _derivative(y, JD, projected)
    np.testing.assert_array_equal(dy_mixed[10:13], dy_projected[10:13])
    assert not np.array_equal(dy_mixed[4:7], dy_projected[4:7])


def test_prepare_rejects_conflicting_drag_models() -> None:
    geometry = _geometry()
    with pytest.raises(ValueError, match="at most one drag force model"):
        _runtime([ProjectedAreaDragForceModel(geometry), SentmanDragForceModel(geometry)], [])
    with pytest.raises(ValueError, match="at most one drag torque model"):
        _runtime([], [SentmanDragTorqueModel(geometry), SentmanDragTorqueModel(geometry)])
    with pytest.raises(ValueError, match="share gas-surface parameters"):
        _runtime([SentmanDragForceModel(geometry)], [SentmanDragTorqueModel(geometry, 1000.0)])
    with pytest.raises(TypeError, match="force models must be placed"):
        _runtime([], [SentmanDragForceModel(geometry)])
    with pytest.raises(ValueError, match="geometry differs"):
        other = SatelliteGeometry(mass=4.0, inertia=INERTIA, panels=_geometry().panels[:2])
        _runtime([SentmanDragForceModel(other)], [])
