"""Check magnetic models when applying torque or sampling a magnetometer."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _magnetometer() -> Magnetometer:
    return Magnetometer(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-18 * np.eye(3), np.zeros(3)
    )


@pytest.mark.parametrize("hardware", ("magnetorquer", "magnetometer"))
def test_magnetic_hardware_rejects_unsupported_field(
    propagation_backend: SimpleNamespace, hardware: str
) -> None:
    backend = propagation_backend
    prepare = import_module(
        f"GenADCS.backends.{backend.name}.propagation.coupled_propagators._coupled_dynamics"
    )._prepare
    adcs = g.ADCSSubsystem()
    if hardware == "magnetorquer":
        adcs.magnetorquers = [g.Magnetorquer((0, 0, 0), (1, 0, 0), 0.1)]
    else:
        adcs.sensors = [_magnetometer()]
    satellite = g.Satellite(g.SatelliteGeometry(1.0, np.eye(3)), adcs=adcs)
    dynamics = g.DynamicsConfig()

    if hardware == "magnetorquer":
        with pytest.raises(ValueError, match="environment.magnetic_field"):
            prepare(satellite, g.Environment(), dynamics)

    # A same-name subclass can override the field calculation. The kernels
    # only know the bundled coefficients, so accepting it changes the model.
    subclass = type("WMM", (g.WMM,), {})
    for field in (object(), subclass()):
        with pytest.raises(ValueError, match="environment.magnetic_field"):
            prepare(satellite, g.Environment(magnetic_field=field), dynamics)

    for api in (g, backend.environment):
        for name, kind in (("IGRF14", 1), ("CHAOS8", 2), ("WMM", 3)):
            model = getattr(api, name)()
            runtime = prepare(satellite, g.Environment(magnetic_field=model), dynamics)
            assert runtime.magnetic_kind == kind


def _magnetometer_case(api: Any, enabled: bool) -> tuple[g.Satellite, Any]:
    sensor = _magnetometer()
    sensor.enabled = enabled
    satellite = g.Satellite(
        g.SatelliteGeometry(1.0, np.eye(3)), adcs=g.ADCSSubsystem(sensors=[sensor])
    )
    state = api.State(
        api.AttitudeState(IDENTITY, [0.0, 0.0, 0.02]),
        api.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
    )
    return satellite, state


@pytest.mark.parametrize("enabled", (False, True))
def test_standalone_propagation_does_not_sample_magnetometers(
    propagation_backend: SimpleNamespace, enabled: bool
) -> None:
    satellite, state = _magnetometer_case(propagation_backend.state, enabled)
    api = propagation_backend.propagation
    methods = [api.CoupledRK4Propagator, api.CoupledDOP853Propagator]
    # Rust exposes the attitude-only propagator through the split solver.
    if propagation_backend.name != "rust":
        methods.append(api.RK4AttitudePropagator)
    # Torque-free spherical body spinning about +Z at 0.02 rad/s.
    expected = [np.cos(0.01), 0.0, 0.0, -np.sin(0.01)]
    args = (state, satellite, g.Environment(), g.DynamicsConfig())
    for method in methods:
        propagator = method(1.0)
        result = propagator.step(*args)
        np.testing.assert_allclose(
            result.attitude.quaternion_array, expected, rtol=0, atol=1e-11
        )
        times, values = propagator.integrate(*args, tf=1.0)
        assert times[-1] == pytest.approx(1.0)
        np.testing.assert_allclose(values[-1, :4], expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("method", (g.CoupledRK4Propagator, g.CoupledDOP853Propagator))
def test_python_integrator_with_sensor_ticks_requires_field(method: Any) -> None:
    satellite, state = _magnetometer_case(g, True)
    with pytest.raises(ValueError, match="magnetometer.*magnetic"):
        method(1.0).integrate(
            state,
            satellite,
            g.Environment(),
            g.DynamicsConfig(),
            tf=1.0,
            sensor_every=1,
        )


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("kind", ("rk4", "dop853", "split", "constellation"))
def test_magnetometer_sampling_requires_field(backend: str, kind: str) -> None:
    satellite, state = _magnetometer_case(g, True)
    if kind == "split":
        solver = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(1.0)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(1.0)),
            tf=1.0,
            progress=False,
        )
    else:
        method = (
            g.CoupledDOP853Propagator if kind == "dop853" else g.CoupledRK4Propagator
        )
        solver = g.CoupledSolver(method(1.0), tf=1.0, progress=False)
    args = (satellite, g.Environment(), g.DynamicsConfig())
    with pytest.raises(ValueError, match="magnetometer.*magnetic"):
        if kind == "constellation":
            g.simulate_constellation(*args, [state, state], solver, backend=backend)
        else:
            g.simulate(*args, state, solver, backend=backend)
