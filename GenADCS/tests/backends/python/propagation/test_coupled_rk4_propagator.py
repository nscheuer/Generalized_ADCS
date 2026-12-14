import numpy as np
import pytest

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.propagation import CoupledRK4Propagator
from GenADCS.backends.python.propagation.coupled_propagators.coupled_rk4_propagator import (
    _rk4_step,
)
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State


def test_coupled_rk4_step_rotates_and_advances_orbit() -> None:
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    speed = np.sqrt(mu / radius)
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian([radius, 0.0, 0.0], [0.0, speed, 0.0], 2451545.0),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    next_state = CoupledRK4Propagator(1.0).step(
        state, satellite, environment, DynamicsConfig()
    )
    np.testing.assert_allclose(
        next_state.attitude.quaternion_array,
        [np.cos(0.05), 0.0, 0.0, -np.sin(0.05)],
        atol=1e-8,
    )
    np.testing.assert_allclose(next_state.attitude.rates, [0.0, 0.0, 0.1], atol=1e-12)
    assert next_state.orbit.position[1] > 0.0
    assert next_state.orbit.julian_date == pytest.approx(2451545.0 + 1.0 / 86400.0)
    if hasattr(_rk4_step, "nopython_signatures"):
        assert _rk4_step.nopython_signatures


def test_coupled_rk4_integrate_short_horizon_and_validation() -> None:
    environment = Environment()
    mu = environment.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.1])),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, np.sqrt(mu / radius), 0.0], 2451545.0
        ),
    )
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    times, states = CoupledRK4Propagator(0.25).integrate(
        state, satellite, environment, DynamicsConfig(), tf=1.1, record_every=3
    )
    np.testing.assert_allclose(times, [0.0, 0.75, 1.1])
    np.testing.assert_allclose(
        states[-1, :4], [np.cos(0.055), 0.0, 0.0, -np.sin(0.055)], atol=1e-9
    )
    assert states[-1, 8] > 0.0

    with pytest.raises(ValueError, match="dt must be finite and positive"):
        CoupledRK4Propagator(0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        CoupledRK4Propagator(0.25).integrate(
            state, satellite, environment, DynamicsConfig(), tf=-0.1
        )


def test_saturated_wheel_conserves_angular_momentum_and_allows_desaturation() -> None:
    from GenADCS.backends.python.propagation.coupled_propagators._coupled_dynamics import (
        _derivative,
        _prepare,
    )

    inertia = np.diag((2.0, 3.0, 4.0))
    wheel_axis = np.array([0.0, 0.0, 1.0])
    wheel_j = 0.1
    max_h = 0.5
    # Test directly with a prepared runtime: wheel at +max_h, command = -0.1
    # (trying to spin wheel further past +max_h).
    geometry = SatelliteGeometry(10.0, inertia)
    satellite = Satellite(geometry=geometry)
    runtime = _prepare(satellite, Environment(), DynamicsConfig())
    runtime = runtime._replace(
        wheel_axes=wheel_axis.reshape(1, 3),
        wheel_inertias=np.array([wheel_j]),
        inverse_bus_inertia=np.linalg.inv(inertia - wheel_j * np.outer(wheel_axis, wheel_axis)),
        wheel_commands=np.array([-0.1]),
        wheel_max_momentum=np.array([max_h]),
    )
    y = np.array(
        [1.0, 0.0, 0.0, 0.0, 0.1, -0.05, 0.2, 7e6, 0.0, 0.0, 0.0, 7500.0, 0.0, max_h]
    )
    dy = _derivative(y, 2460000.5, runtime)
    assert dy[13] == 0.0
    omega = y[4:7]
    h_tot = inertia @ omega + wheel_axis * y[13]
    h_dot = inertia @ dy[4:7] + np.cross(omega, h_tot)
    np.testing.assert_allclose(h_dot, np.zeros(3), atol=1e-14)

    # Reverse command (+0.1) desaturates the wheel while conserving H.
    runtime_desat = runtime._replace(wheel_commands=np.array([0.1]))
    dy_desat = _derivative(y, 2460000.5, runtime_desat)
    assert dy_desat[13] < 0.0
    h_dot_desat = inertia @ dy_desat[4:7] + wheel_axis * dy_desat[13] + np.cross(omega, h_tot)
    np.testing.assert_allclose(h_dot_desat, np.zeros(3), atol=1e-14)


def test_circular_orbit_and_spin_at_every_saved_sample() -> None:
    environment = Environment()
    radius = 7_000_000.0
    n = np.sqrt(environment.planetary_body.gravitational_parameter / radius**3)
    radial = np.array([1.0, 0.0, 0.0])
    tangent = np.array([0.0, 0.8, 0.6])
    spin = np.array([0.0, 0.0, 0.01])
    state = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), spin),
        OrbitalState.from_cartesian(radius * radial, n * radius * tangent, 2451545.0),
    )
    times, rows = CoupledRK4Propagator(2.0).integrate(
        state,
        Satellite(SatelliteGeometry(10.0, np.eye(3))),
        environment,
        DynamicsConfig(),
        tf=600.0,
        record_every=5,
    )
    t = np.arange(0.0, 601.0, 10.0)
    np.testing.assert_array_equal(times, t)
    assert rows.shape == (t.size, 13)
    assert np.isfinite(rows).all()
    c, s = np.cos(n * t)[:, None], np.sin(n * t)[:, None]
    np.testing.assert_allclose(
        rows[:, 7:10], radius * (c * radial + s * tangent), atol=1e-3, rtol=0
    )
    np.testing.assert_allclose(
        rows[:, 10:13], n * radius * (-s * radial + c * tangent), atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        rows[:, 4:7], np.tile(spin, (t.size, 1)), atol=1e-14, rtol=0
    )
    expected = np.zeros((t.size, 4))
    expected[:, 0] = np.cos(0.005 * t)
    expected[:, 3] = -np.sin(0.005 * t)
    signs = np.where((rows[:, :4] * expected).sum(axis=1) < 0, -1, 1)
    np.testing.assert_allclose(
        rows[:, :4] * signs[:, None], expected, atol=1e-9, rtol=0
    )
