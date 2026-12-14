"""Atmosphere diagnostics depend on different parts of the environment."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.environment.atmosphere import atmospheric_model


def _run(backend, atmosphere, **fields):
    state = g.State(
        g.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2460000.5),
    )
    result = g.simulate(
        g.Satellite(g.SatelliteGeometry(5.0, np.eye(3))),
        g.Environment(atmosphere=atmosphere),
        g.DynamicsConfig(), state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=1.0, progress=False),
        backend=backend, resultsformat=g.ResultsFormat(
            satellite_position=True, satellite_velocity=True, N=2, **fields
        ),
    )
    return result.satellites["sat_000"].fields


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("density,velocity", [(False, True), (True, False), (True, True)])
def test_only_requested_atmosphere_diagnostics(backend, density, velocity, monkeypatch):
    model = g.NRLMSISE00()
    calls = []

    def sample_density(position, epoch):
        calls.append(epoch)
        return 1.5e-12

    def unexpected_velocity(*args):
        pytest.fail("density-only recording evaluated atmospheric velocity")

    monkeypatch.setattr(model, "density", sample_density)
    if not velocity:
        monkeypatch.setattr(atmospheric_model, "co_rotating_atmosphere_velocity", unexpected_velocity)
    fields = _run(
        backend, model, atmospheric_density=density, relative_atmospheric_velocity=velocity
    )
    assert ("relative_atmospheric_velocity" in fields) == velocity
    assert ("atmospheric_density" in fields) == density
    if density:
        assert calls == [2460000.5 + t / 86400 for t in (0.0, 0.5, 1.0)]
        np.testing.assert_array_equal(fields["atmospheric_density"], np.full((3, 1), 1.5e-12))
    else:
        assert not calls
    if velocity:
        omega = np.array([0.0, 0.0, 7.292115e-5])
        relative = fields["satellite_velocity"] - np.cross(omega, fields["satellite_position"])
        np.testing.assert_allclose(fields["relative_atmospheric_velocity"], relative, rtol=1e-14)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_relative_velocity_still_requires_an_atmosphere(backend):
    with pytest.raises(ValueError, match="atmosphere"):
        _run(backend, None, relative_atmospheric_velocity=True)
