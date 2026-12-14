"""Numba SMAD kernels and their use by the compiled coupled dynamics."""

import math

import numpy as np
import pytest

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.dynamics import ProjectedAreaDragForceModel
from GenADCS.backends.python.environment import Environment, NRLMSISE00, SMADAtmosphere
from GenADCS.backends.python.environment.atmosphere import AtmosphericModel
from GenADCS.backends.python.environment.atmosphere.SMAD import (
    SMAD_ALTITUDE_KM,
    SMAD_DENSITY_KG_M3,
    smad_density,
    smad_density_altitude,
)
from GenADCS.backends.python.hardware import Satellite
from GenADCS.backends.python.hardware.satellite_geometry import (
    SatelliteGeometry,
    SatellitePanel,
)
from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
    ATMOSPHERE_NRLMSISE00,
    ATMOSPHERE_SMAD,
    derivative,
    prepare_runtime,
)

LOG_RHO = np.log(SMAD_DENSITY_KG_M3)


def test_kernel_matches_hand_values() -> None:
    # Geometric mean at an interval midpoint; clamp below; 50 km above the
    # top multiplies by 2.86/3.78 (the 950-1000 km scale height).
    assert smad_density_altitude(425.0, SMAD_ALTITUDE_KM, LOG_RHO) == pytest.approx(
        math.sqrt(3.29e-12 * 1.39e-12), rel=1e-13
    )
    assert smad_density_altitude(-1.0, SMAD_ALTITUDE_KM, LOG_RHO) == pytest.approx(1.2, rel=1e-15)
    assert smad_density_altitude(1050.0, SMAD_ALTITUDE_KM, LOG_RHO) == pytest.approx(
        2.86e-15 * 2.86 / 3.78, rel=1e-13
    )
    position = np.array([0.0, (6378.1363 + 300.0) * 1000.0, 0.0])
    assert smad_density(position, 0.0, SMAD_ALTITUDE_KM, LOG_RHO) == pytest.approx(2.30e-11, rel=1e-9)


def test_model_is_an_atmospheric_model_with_corotation() -> None:
    model = SMADAtmosphere()
    assert isinstance(model, AtmosphericModel)
    np.testing.assert_allclose(
        model.velocity(np.array([7.0e6, 0.0, 0.0]), 0.0), [0.0, 7.2921150e-5 * 7.0e6, 0.0]
    )
    np.testing.assert_allclose(model.log_density, LOG_RHO)
    assert model.interpolate(np.array([[0.0, 400.0]])).shape == (1, 2)


def _drag_setup(atmosphere: object):
    panel = SatellitePanel(
        orientation=(0.0, 0.0, 0.0),
        position=(0.0, 0.0, 0.0),
        dimensions=(1.0, 1.0),
        eta_s=0.0,
        eta_d=0.0,
        eta_a=1.0,
        cd=2.0,
    )
    geometry = SatelliteGeometry(1.0, np.eye(3), panels=[panel])
    environment = Environment(atmosphere=atmosphere)
    dynamics = DynamicsConfig(forces=[ProjectedAreaDragForceModel(geometry)])
    return prepare_runtime(Satellite(geometry), environment, dynamics)


def test_runtime_selects_smad_and_derivative_uses_table_density() -> None:
    runtime = _drag_setup(SMADAtmosphere())
    assert runtime.atmosphere_kind == ATMOSPHERE_SMAD
    np.testing.assert_array_equal(runtime.atmosphere_altitude_km, SMAD_ALTITUDE_KM)
    assert _drag_setup(NRLMSISE00()).atmosphere_kind == ATMOSPHERE_NRLMSISE00

    radius = (6378.1363 + 500.0) * 1000.0
    mu = runtime.mu
    v = math.sqrt(mu / radius)
    y = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, radius, 0.0, 0.0, 0.0, 0.0, v])
    dy = derivative(y, 2451545.0, runtime)
    gravity_x = -mu / radius**2
    v_rel = np.array([0.0, -7.2921150e-5 * radius, v])
    speed = np.linalg.norm(v_rel)
    drag = -0.5 * 6.15e-13 * speed * 1.0 * 2.0 * (v_rel[2] / speed) * v_rel
    np.testing.assert_allclose(dy[10:13] - [gravity_x, 0.0, 0.0], drag, rtol=1e-9, atol=1e-18)


def test_runtime_rejects_other_atmospheres_for_drag() -> None:
    class ConstantAtmosphere(AtmosphericModel):
        @staticmethod
        def density(position_inertial_m: np.ndarray, epoch_jd: float) -> float:
            return 1e-12

    with pytest.raises(ValueError, match=r"NRLMSISE00\(\) or SMADAtmosphere\(\)"):
        _drag_setup(ConstantAtmosphere())
