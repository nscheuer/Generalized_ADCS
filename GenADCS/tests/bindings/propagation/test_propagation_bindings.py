"""Python-facing integration checks for compiled propagation backends."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any
from unittest.mock import call, patch

import numpy as np
import pytest


@pytest.fixture(params=("cpp", "rust"))
def backend(request: pytest.FixtureRequest) -> SimpleNamespace:
    return _backend(request.param)


def _backend(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        config=import_module(f"GenADCS.backends.{name}.config"),
        environment=import_module(f"GenADCS.backends.{name}.environment"),
        hardware=import_module(f"GenADCS.backends.{name}.hardware"),
        propagation=import_module(f"GenADCS.backends.{name}.propagation"),
        state=import_module(f"GenADCS.backends.{name}.state"),
    )


def _make_setup(backend: SimpleNamespace) -> tuple[Any, Any, Any, Any]:
    env = backend.environment.Environment()
    mu = env.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    speed = float(np.sqrt(mu / radius))
    state = backend.state.State(
        backend.state.AttitudeState(
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, 0.1], dtype=np.float32),
        ),
        backend.state.OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, speed, 0.0], 2451545.0
        ),
    )
    sat = backend.hardware.Satellite(
        backend.hardware.SatelliteGeometry(10.0, np.eye(3, dtype=np.float32))
    )
    dyn = backend.config.DynamicsConfig()
    return state, sat, env, dyn


def test_compiled_propagators_marshal_arrays_and_return_float64(
    backend: SimpleNamespace,
) -> None:
    state, sat, env, dyn = _make_setup(backend)

    kep = backend.propagation.KeplerianOrbitalPropagator(0.5)
    kep_times, kep_states = kep.integrate(state, env, dyn, tf=1.0)
    assert kep_times.dtype == np.float64
    assert kep_states.dtype == np.float64
    assert kep_states.shape == (3, 13)

    rk4_att = backend.propagation.RK4AttitudePropagator(0.5)
    assert rk4_att.dt == pytest.approx(0.5)

    coupled_rk4 = backend.propagation.CoupledRK4Propagator(0.5)
    crk4_times, crk4_states = coupled_rk4.integrate(state, sat, env, dyn, tf=1.0)
    assert crk4_times.dtype == np.float64
    assert crk4_states.dtype == np.float64
    assert crk4_states.shape == (3, 13)

    coupled_dop = backend.propagation.CoupledDOP853Propagator(
        0.5, rtol=1e-9, atol=np.full(13, 1e-12, dtype=np.float32)
    )
    dop_times, dop_states = coupled_dop.integrate(state, sat, env, dyn, tf=1.0)
    assert dop_times.dtype == np.float64
    assert dop_states.dtype == np.float64
    assert dop_states.shape[1] == 13


def test_compiled_propagators_map_validation_errors_to_value_error(
    backend: SimpleNamespace,
) -> None:
    state, sat, env, dyn = _make_setup(backend)

    for cls in (
        backend.propagation.KeplerianOrbitalPropagator,
        backend.propagation.RK4AttitudePropagator,
        backend.propagation.CoupledRK4Propagator,
        backend.propagation.CoupledDOP853Propagator,
    ):
        with pytest.raises(ValueError):
            cls(0.0)
        with pytest.raises(ValueError):
            cls(-1.0)

    with pytest.raises(ValueError):
        backend.propagation.ReferenceAttitudePropagator(0.0, "nadir")
    with pytest.raises(ValueError):
        backend.propagation.ReferenceAttitudePropagator(0.5, "invalid")
    with pytest.raises(ValueError):
        backend.propagation.CoupledDOP853Propagator(0.5, atol=np.ones(4))
    with pytest.raises(ValueError):
        backend.propagation.CoupledRK4Propagator(0.5).integrate(
            state, sat, env, dyn, tf=-0.1
        )


@pytest.mark.parametrize("name", ["CoupledRK4Propagator", "CoupledDOP853Propagator"])
def test_cpp_progress_chunk_steps(name: str) -> None:
    """The native bar reports complete chunks and the last partial chunk."""
    backend = _backend("cpp")
    inputs = _make_setup(backend)
    propagator = getattr(backend.propagation, name)(0.25)
    expected = propagator.integrate(*inputs, tf=1.25, record_every=1)
    with patch("tqdm.tqdm") as bar:
        actual = propagator.integrate(
            *inputs, tf=1.25, progress=True, progress_chunk_steps=2, record_every=1
        )
    assert bar.return_value.update.call_args_list == [call(2), call(2), call(1)]
    bar.return_value.close.assert_called_once_with()
    for observed, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(observed, reference)

    for value in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="progress_chunk_steps must be a positive integer"):
            propagator.integrate(*inputs, tf=1.25, progress_chunk_steps=value)


def test_cpp_native_propagator_keywords() -> None:
    """Use the keyword names shown in help() on the actual native calls."""
    from GenADCS.backends.cpp.propagation import _separate
    from GenADCS.backends.cpp.propagation.coupled_propagators import _coupled
    from GenADCS.backends.cpp.propagation.coupled_propagators._coupled_dynamics import (
        _prepare,
    )
    from GenADCS.backends.cpp.propagation.coupled_propagators._state_layout import (
        pack_state,
    )

    state, sat, env, dyn = _make_setup(_backend("cpp"))
    y = pack_state(state, 0)
    runtime = _prepare(sat, env, dyn)
    jd, dt = state.orbit.julian_date, 0.1
    np.testing.assert_array_equal(_coupled.project(runtime=runtime, y=y), y)
    f = _coupled.derivative(runtime=runtime, jd=jd, y=y)
    np.testing.assert_array_equal(f[7:10], y[10:13])
    rk4 = _coupled.rk4_step(runtime=runtime, dt=dt, jd=jd, y=y)
    dop, _, _ = _coupled.dop853_attempt(
        atol=np.full(y.size, 1e-12), rtol=1e-9, runtime=runtime, h=dt, jd=jd, f=f, y=y
    )
    theta = dt * y[11] / y[7]
    for row in (rk4, dop):
        np.testing.assert_allclose(
            row[7:9], y[7] * np.array([np.cos(theta), np.sin(theta)])
        )
    attitude = _separate.rk4_attitude_step(runtime=runtime, dt=dt, jd=jd, state=y)
    # With spherical inertia, angular velocity is constant.
    half_angle = -0.5 * y[6] * dt
    np.testing.assert_allclose(
        attitude[:4], [np.cos(half_angle), 0.0, 0.0, np.sin(half_angle)]
    )
    readings = _coupled.sample_sensors(
        seed=0, adcs=SimpleNamespace(sensors=[]), runtime=runtime, interval=dt,
        jd=jd, states=y[None, :], times=np.zeros(1),
    )
    assert readings["gyroscope_clean"].shape == (1, 0)
