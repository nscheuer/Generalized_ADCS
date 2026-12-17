"""Compiled forces must not silently replace custom environment methods."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.dynamics import (
    LunisolarForceModel,
    ProjectedAreaDragForceModel,
    ProjectedAreaSRPForceModel,
)


def _satellite() -> g.Satellite:
    panel = g.SatellitePanel((0, 0, 0), (0, 0, 0), (1, 1))
    return g.Satellite(g.SatelliteGeometry(2.0, np.eye(3), panels=[panel]))


def _prepare(backend: SimpleNamespace):
    return import_module(
        f"GenADCS.backends.{backend.name}.propagation.coupled_propagators._coupled_dynamics"
    )._prepare


@pytest.mark.parametrize("name", ("NRLMSISE00", "SMADAtmosphere"))
def test_drag_requires_builtin_atmosphere(
    propagation_backend: SimpleNamespace, name: str
) -> None:
    prepare = _prepare(propagation_backend)
    satellite = _satellite()
    drag = g.DynamicsConfig(forces=[ProjectedAreaDragForceModel(satellite.geometry)])
    # The diagnostic would see vacuum, but the integrator would use the
    # regular density model if it selected the kernel by class name.
    vacuum = type(name, (getattr(g, name),), {"density": lambda *args: 0.0})
    environment = g.Environment(atmosphere=vacuum())
    prepare(satellite, environment, g.DynamicsConfig())
    with pytest.raises(ValueError, match="environment.atmosphere"):
        prepare(satellite, environment, drag)

    for api in (g, propagation_backend.environment):
        prepare(satellite, g.Environment(atmosphere=getattr(api, name)()), drag)


def test_srp_requires_builtin_ephemeris(propagation_backend: SimpleNamespace) -> None:
    prepare = _prepare(propagation_backend)
    satellite = _satellite()
    srp = g.DynamicsConfig(forces=[ProjectedAreaSRPForceModel(satellite.geometry)])
    shifted = type(
        "DE421", (g.DE421,), {"position": lambda *args: np.array([-1.5e8, 0, 0])}
    )
    environment = g.Environment(ephemeris=shifted())
    prepare(satellite, environment, g.DynamicsConfig())
    with pytest.raises(ValueError, match="environment.ephemeris"):
        prepare(satellite, environment, srp)

    for api in (g, propagation_backend.environment):
        prepare(satellite, g.Environment(ephemeris=api.DE421()), srp)


def test_lunisolar_checks_both_ephemerides(
    propagation_backend: SimpleNamespace,
) -> None:
    prepare = _prepare(propagation_backend)
    satellite = _satellite()
    # Both instances use the same file and cached SPK arrays.
    shifted = type("DE421", (g.DE421,), {"position": lambda *args: np.ones(3)})()
    builtin = g.DE421()
    for source, configured in ((shifted, builtin), (builtin, shifted)):
        force = LunisolarForceModel(satellite.geometry, source)
        with pytest.raises(ValueError, match="ephemeris"):
            prepare(
                satellite,
                g.Environment(ephemeris=configured),
                g.DynamicsConfig(forces=[force]),
            )


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_drag_refuses_negative_density_outside_a_smaller_body(backend: str) -> None:
    # The propagation guard uses the configured spherical radius. The atmosphere
    # uses the WGS 84 ellipsoid and extrapolates to a negative density here.
    body = g.Earth()
    body.reference_radius = 6_300_000.0
    satellite = _satellite()
    state = g.State(
        g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        g.OrbitalState.from_cartesian((6_358_137, 0, 0), (0, 0, 7800), 2_461_000.5),
    )
    with pytest.raises(ValueError, match="NRLMSISE-00.*density"):
        g.simulate(
            satellite,
            g.Environment(planetary_body=body, atmosphere=g.NRLMSISE00()),
            g.DynamicsConfig(forces=[ProjectedAreaDragForceModel(satellite.geometry)], torques=[]),
            state,
            g.CoupledSolver(g.CoupledRK4Propagator(1e-4), tf=1e-4, progress=False),
            backend=backend,
        )
