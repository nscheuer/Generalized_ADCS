"""Compiled drag with the tabulated SMAD atmosphere, in every backend.

One coupled RK4 step from an exact table altitude is compared with the same
step without drag. The velocity difference is the drag acceleration times
the step, to first order, and the acceleration is computed here by hand from
the flat-plate formula ``F = -1/2 rho Cd A |v_rel| cos(theta) v_rel`` with the
table density (3.29e-12 kg/m^3 at 400 km), so the run proves the compiled
propagator evaluates SMAD and not NRLMSISE-00.
"""

import math
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

R_E_KM = 6378.1363
OMEGA_EARTH = 7.2921150e-5
MASS = 2.0
AREA = 1.5
CD = 2.2
DT = 0.5


def _run(backend: SimpleNamespace, atmosphere: object, drag: bool) -> np.ndarray:
    dynamics_api = import_module(f"GenADCS.backends.{backend.name}.dynamics")
    env = backend.environment.Environment(atmosphere=atmosphere)
    mu = env.planetary_body.gravitational_parameter
    radius = (R_E_KM + 400.0) * 1000.0
    speed = math.sqrt(mu / radius)
    state = backend.state.State(
        backend.state.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        backend.state.OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, 0.0, speed], 2451545.0
        ),
    )
    panel = backend.hardware.SatellitePanel(
        orientation=(0.0, 0.0, 0.0),
        position=(0.0, 0.0, 0.0),
        dimensions=(AREA, 1.0),
        eta_s=0.0,
        eta_d=0.0,
        eta_a=1.0,
        cd=CD,
    )
    geometry = backend.hardware.SatelliteGeometry(MASS, np.eye(3), panels=[panel])
    forces = [dynamics_api.ProjectedAreaDragForceModel(geometry)] if drag else []
    dynamics = backend.config.DynamicsConfig(forces=forces)
    stepped = backend.propagation.CoupledRK4Propagator(DT).step(
        state, backend.hardware.Satellite(geometry), env, dynamics
    )
    return np.asarray(stepped.orbit.velocity, dtype=np.float64)


def _hand_drag_acceleration(backend: SimpleNamespace, density: float) -> np.ndarray:
    mu = backend.environment.Environment().planetary_body.gravitational_parameter
    radius = (R_E_KM + 400.0) * 1000.0
    v_rel = np.array([0.0, -OMEGA_EARTH * radius, math.sqrt(mu / radius)])
    speed = float(np.linalg.norm(v_rel))
    incidence = v_rel[2] / speed  # panel normal is +Z, attitude is identity
    return -0.5 * density * speed * AREA * CD * incidence * v_rel / MASS


def test_compiled_drag_uses_the_smad_table(propagation_backend: SimpleNamespace) -> None:
    smad = propagation_backend.environment.SMADAtmosphere()
    delta_v = _run(propagation_backend, smad, True) - _run(propagation_backend, smad, False)
    expected = _hand_drag_acceleration(propagation_backend, 3.29e-12) * DT
    np.testing.assert_allclose(delta_v, expected, rtol=0, atol=2e-3 * np.linalg.norm(expected))

    nrlmsise = propagation_backend.environment.NRLMSISE00()
    delta_nrlmsise = _run(propagation_backend, nrlmsise, True) - _run(
        propagation_backend, nrlmsise, False
    )
    assert abs(delta_nrlmsise[2] - delta_v[2]) > 0.05 * abs(delta_v[2])


def test_compiled_drag_uses_a_custom_smad_table(propagation_backend: SimpleNamespace) -> None:
    # ln(rho) linear from 1e-6 at 0 km to 1e-12 at 1000 km: 10**-8.4 at 400 km.
    smad = propagation_backend.environment.SMADAtmosphere(
        altitude_range=[0.0, 1000.0], rho_range=[1e-6, 1e-12]
    )
    delta_v = _run(propagation_backend, smad, True) - _run(propagation_backend, smad, False)
    expected = _hand_drag_acceleration(propagation_backend, 10.0**-8.4) * DT
    np.testing.assert_allclose(delta_v, expected, rtol=0, atol=2e-3 * np.linalg.norm(expected))


def test_compiled_drag_rejects_unsupported_atmospheres(propagation_backend: SimpleNamespace) -> None:
    class ConstantAtmosphere:
        @staticmethod
        def density(position, epoch_jd):
            return 1e-12

    env = SimpleNamespace(
        planetary_body=propagation_backend.environment.Environment().planetary_body,
        atmosphere=ConstantAtmosphere(),
        magnetic_field=None,
        j_gravity=None,
        ephemeris=None,
    )
    with pytest.raises(ValueError, match=r"NRLMSISE00\(\) or SMADAtmosphere\(\)"):
        _step_with(propagation_backend, env)


def _step_with(backend: SimpleNamespace, env: SimpleNamespace) -> None:
    dynamics_api = import_module(f"GenADCS.backends.{backend.name}.dynamics")
    panel = backend.hardware.SatellitePanel(
        orientation=(0.0, 0.0, 0.0),
        position=(0.0, 0.0, 0.0),
        dimensions=(1.0, 1.0),
        eta_s=0.0,
        eta_d=0.0,
        eta_a=1.0,
        cd=CD,
    )
    geometry = backend.hardware.SatelliteGeometry(MASS, np.eye(3), panels=[panel])
    state = backend.state.State(
        backend.state.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        backend.state.OrbitalState.from_cartesian([7.0e6, 0.0, 0.0], [0.0, 7.5e3, 0.0], 2451545.0),
    )
    dynamics = backend.config.DynamicsConfig(
        forces=[dynamics_api.ProjectedAreaDragForceModel(geometry)]
    )
    backend.propagation.CoupledRK4Propagator(DT).step(
        state, backend.hardware.Satellite(geometry), env, dynamics
    )
