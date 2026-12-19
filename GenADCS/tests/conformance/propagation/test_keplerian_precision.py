"""Check Kepler propagation against orbital geometry independent of the stepper."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

_A = 42_164_000.0  # Semimajor axis magnitude in metres.


def _from_periapsis(
    backend: SimpleNamespace, eccentricity: float, step_s: float, duration_s: float
):
    env = backend.environment.Environment()
    mu = float(env.planetary_body.gravitational_parameter)
    radius = _A * abs(1.0 - eccentricity)
    speed = math.sqrt(mu * (1.0 + eccentricity) / radius)
    state = backend.state.State(
        backend.state.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        backend.state.OrbitalState.from_cartesian([radius, 0.0, 0.0], [0.0, speed, 0.0], 2451545.0),
    )
    orbit = backend.propagation.KeplerianOrbitalPropagator(step_s)
    _, states = orbit.integrate(
        state,
        env,
        backend.config.DynamicsConfig(),
        tf=duration_s,
        record_every=math.ceil(duration_s / step_s),
    )
    return states[-1, 7:10], states[-1, 10:13]


def test_fine_steps_return_to_circular_initial_state(propagation_backend: SimpleNamespace) -> None:
    """Rounding the radial corrections near unity lost about 2 mm in one orbit."""
    mu = float(propagation_backend.environment.Environment().planetary_body.gravitational_parameter)
    period = math.tau * math.sqrt(_A**3 / mu)
    r, v = _from_periapsis(propagation_backend, 0.0, 2.0, period)
    np.testing.assert_allclose(r, [_A, 0.0, 0.0], rtol=0.0, atol=1e-4)
    np.testing.assert_allclose(v, [0.0, math.sqrt(mu / _A), 0.0], rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("step_periods", [0.003, 0.32, 1.125])
def test_eccentric_orbit_reaches_apoapsis(
    propagation_backend: SimpleNamespace, step_periods: float
) -> None:
    mu = float(propagation_backend.environment.Environment().planetary_body.gravitational_parameter)
    period = math.tau * math.sqrt(_A**3 / mu)
    e = 0.55
    r, v = _from_periapsis(propagation_backend, e, step_periods * period, 1.5 * period)
    radius = _A * (1.0 + e)
    speed = math.sqrt(mu * (1.0 - e) / radius)
    np.testing.assert_allclose(r, [-radius, 0.0, 0.0], rtol=0.0, atol=1e-4)
    np.testing.assert_allclose(v, [0.0, -speed, 0.0], rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("anomaly", [0.002, 0.65])
def test_hyperbolic_step_matches_analytic_state(
    propagation_backend: SimpleNamespace, anomaly: float
) -> None:
    mu = float(propagation_backend.environment.Environment().planetary_body.gravitational_parameter)
    n = math.sqrt(mu / _A**3)
    e = 1.25
    sh, ch = math.sinh(anomaly), math.cosh(anomaly)
    duration = (e * sh - anomaly) / n
    r, v = _from_periapsis(propagation_backend, e, duration, duration)
    b = _A * math.sqrt(e**2 - 1.0)
    anomaly_rate = n / (e * ch - 1.0)
    np.testing.assert_allclose(r, [_A * (e - ch), b * sh, 0.0], rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(
        v, [-_A * sh * anomaly_rate, b * ch * anomaly_rate, 0.0], rtol=0.0, atol=1e-8
    )
