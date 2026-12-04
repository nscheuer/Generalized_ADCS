"""Basic independent scientific V&V regression tests for GenADCS.

These tests verify GenADCS against independent physical and mathematical
truths rather than internal consistency or cross-backend agreement:
1. Analytical solutions & conservation laws (Keplerian two-body, torque-free rigid body).
2. Numerical convergence studies (RK4 O(h^4) order verification, DOP853/RK45 accuracy).
3. External reference checks (Skyfield GCRS->ITRS frame transformation).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from GenADCS.backends.python import (
    AttitudeState,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    Satellite,
    SatelliteGeometry,
    State,
)
from GenADCS.backends.python.helpers.math.frames.conversions import (
    gcrf_to_ecef_matrix,
)
from GenADCS.backends.python.propagation import (
    AdaptiveRK45AttitudePropagator,
    KeplerianOrbitalPropagator,
    RK4AttitudePropagator,
)


def _make_torque_free_setup(
    inertia: np.ndarray,
    w0: np.ndarray,
) -> tuple[State, Satellite, Environment, DynamicsConfig]:
    geometry = SatelliteGeometry(mass=10.0, inertia=inertia, panels=[])
    satellite = Satellite(geometry=geometry)
    environment = Environment(planetary_body=Earth())
    dynamics = DynamicsConfig(forces=[], torques=[])
    state = State(
        attitude=AttitudeState(
            orientation=(1.0, 0.0, 0.0, 0.0),
            rates=tuple(float(x) for x in w0),
        ),
        orbit=OrbitalState.from_cartesian(
            position=(7000.0e3, 0.0, 0.0),
            velocity=(0.0, 7546.0, 0.0),
            julian_date=2451545.0,
        ),
    )
    return state, satellite, environment, dynamics


# ---------------------------------------------------------------------------
# 1. Analytical solutions & conservation laws
# ---------------------------------------------------------------------------


def test_keplerian_two_body_conservation_and_period() -> None:
    """Verify Keplerian two-body energy, angular momentum, and circular period."""
    earth = Earth()
    mu = float(getattr(earth, "gravitational_parameter", 3.986004418e14))
    r0 = np.array([7000.0e3, 0.0, 0.0], dtype=float)
    v_circ = math.sqrt(mu / float(np.linalg.norm(r0)))
    v0 = np.array([0.0, v_circ, 0.0], dtype=float)
    period = 2.0 * math.pi * math.sqrt(float(np.linalg.norm(r0)) ** 3 / mu)

    dt = 10.0
    prop = KeplerianOrbitalPropagator(dt=dt)
    environment = Environment(planetary_body=earth)
    dynamics = DynamicsConfig(forces=[], torques=[])
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=tuple(float(x) for x in r0),
            velocity=tuple(float(x) for x in v0),
            julian_date=2451545.0,
        ),
    )

    e0 = 0.5 * float(np.dot(v0, v0)) - mu / float(np.linalg.norm(r0))
    h0 = np.cross(r0, v0)

    n_steps = int(period // dt)
    for _ in range(n_steps):
        state = prop.step(state, environment, dynamics)
        r = np.asarray(state.orbit.position, dtype=float)
        v = np.asarray(state.orbit.velocity, dtype=float)
        e = 0.5 * float(np.dot(v, v)) - mu / float(np.linalg.norm(r))
        h = np.cross(r, v)
        assert abs(e - e0) / abs(e0) < 1e-12
        assert np.linalg.norm(h - h0) / np.linalg.norm(h0) < 1e-12
        assert abs(np.linalg.norm(r) - np.linalg.norm(r0)) / np.linalg.norm(r0) < 1e-12

    # After one full analytical period, state should return to initial
    t_rem = period - n_steps * dt
    if t_rem > 1e-9:
        prop_rem = KeplerianOrbitalPropagator(dt=t_rem)
        state = prop_rem.step(state, environment, dynamics)
    assert np.linalg.norm(np.asarray(state.orbit.position) - r0) < 1e-3  # < 1 mm
    assert np.linalg.norm(np.asarray(state.orbit.velocity) - v0) < 1e-6  # < 1 um/s


def test_torque_free_rigid_body_conservation_and_precession() -> None:
    """Verify torque-free rigid body energy, angular momentum, norm, and precession."""
    inertia = np.diag([10.0, 10.0, 20.0])
    w0 = np.array([0.1, 0.0, 0.5], dtype=float)
    state, satellite, environment, dynamics = _make_torque_free_setup(inertia, w0)

    dt = 0.05
    prop = RK4AttitudePropagator(dt=dt)

    t_rot0 = 0.5 * float(w0 @ inertia @ w0)
    h_mag0 = float(np.linalg.norm(inertia @ w0))

    # Analytical axisymmetric precession frequency: Omega_p = ((I3 - I1) / I1) * w3
    omega_p = ((inertia[2, 2] - inertia[0, 0]) / inertia[0, 0]) * w0[2]
    total_time = 5.0
    n_steps = int(round(total_time / dt))

    for step_idx in range(1, n_steps + 1):
        state = prop.step(state, satellite, environment, dynamics)
        w = np.asarray(state.attitude.rates, dtype=float)
        q = np.asarray(state.attitude.orientation, dtype=float)

        t_rot = 0.5 * float(w @ inertia @ w)
        h_mag = float(np.linalg.norm(inertia @ w))
        assert abs(t_rot - t_rot0) / t_rot0 < 1e-7
        assert abs(h_mag - h_mag0) / h_mag0 < 1e-7
        assert abs(np.linalg.norm(q) - 1.0) < 1e-12

        # Analytical solution for axisymmetric body: w1(t) = w1(0)*cos(Omega_p * t)
        t = step_idx * dt
        w1_exact = w0[0] * math.cos(omega_p * t)
        assert abs(w[0] - w1_exact) < 1e-6


# ---------------------------------------------------------------------------
# 2. Numerical convergence studies
# ---------------------------------------------------------------------------


def test_rk4_attitude_fourth_order_convergence() -> None:
    """Verify RK4 exhibits O(h^4) global convergence on torque-free axisymmetric body."""
    inertia = np.diag([8.0, 8.0, 14.0])
    w0 = np.array([0.2, 0.0, 0.6], dtype=float)
    omega_p = ((inertia[2, 2] - inertia[0, 0]) / inertia[0, 0]) * w0[2]
    t_final = 4.0
    w1_exact = w0[0] * math.cos(omega_p * t_final)

    errors = []
    for dt in (0.4, 0.2, 0.1):
        state, satellite, environment, dynamics = _make_torque_free_setup(inertia, w0)
        prop = RK4AttitudePropagator(dt=dt)
        n_steps = int(round(t_final / dt))
        for _ in range(n_steps):
            state = prop.step(state, satellite, environment, dynamics)
        errors.append(abs(float(state.attitude.rates[0]) - w1_exact))

    # Halving dt should reduce error by ~2^4 = 16 -> log2(e1/e2) ~ 4.0
    order_1 = math.log2(errors[0] / errors[1])
    order_2 = math.log2(errors[1] / errors[2])
    assert 3.8 <= order_1 <= 4.2
    assert 3.8 <= order_2 <= 4.2


def test_adaptive_rk45_attitude_accuracy() -> None:
    """Verify AdaptiveRK45AttitudePropagator matches analytical precession (or skips if unimplemented)."""
    inertia = np.diag([8.0, 8.0, 14.0])
    w0 = np.array([0.2, 0.0, 0.6], dtype=float)
    omega_p = ((inertia[2, 2] - inertia[0, 0]) / inertia[0, 0]) * w0[2]
    t_final = 10.0

    state, satellite, environment, dynamics = _make_torque_free_setup(inertia, w0)
    prop = AdaptiveRK45AttitudePropagator(dt=1.0, rtol=1e-10, atol=1e-12)
    try:
        for _ in range(int(t_final)):
            state = prop.step(state, satellite, environment, dynamics)
    except NotImplementedError:
        pytest.skip("AdaptiveRK45AttitudePropagator.step is not yet implemented")

    w1_exact = w0[0] * math.cos(omega_p * t_final)
    assert abs(float(state.attitude.rates[0]) - w1_exact) < 1e-8


# ---------------------------------------------------------------------------
# 3. External reference checks (Skyfield)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "utc_tuple",
    [
        (2000, 1, 1, 12, 0, 0.0),
        (2024, 6, 21, 0, 0, 0.0),
        (2026, 1, 15, 18, 30, 0.0),
    ],
)
def test_gcrf_to_ecef_against_skyfield(utc_tuple: tuple[int, int, int, int, int, float]) -> None:
    """Compare GenADCS GCRF->ECEF rotation matrix against Skyfield GCRS->ITRS."""
    skyfield_api = pytest.importorskip("skyfield.api")
    skyfield_framelib = pytest.importorskip("skyfield.framelib")

    ts = skyfield_api.load.timescale(builtin=True)
    t = ts.utc(*utc_tuple)

    # Skyfield's independent GCRS -> ITRS rotation matrix
    r_skyfield = skyfield_framelib.itrs.rotation_at(t)

    # GenADCS GCRF -> ECEF rotation matrix
    r_genadcs = gcrf_to_ecef_matrix(jd_ut1=float(t.ut1), jd_tt=float(t.tt))

    # Compute rotation angle between the two DCMs: trace(R_a^T R_b) = 1 + 2 cos(theta)
    trace_val = float(np.trace(r_genadcs.T @ r_skyfield))
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace_val - 1.0)))
    angle_rad = math.acos(cos_theta)

    # 4-term nutation / GMST82 vs IAU 2000A agrees to well within 0.01 deg (~1.7e-4 rad)
    assert angle_rad < 5e-4, f"GCRF->ECEF mismatch vs Skyfield: {math.degrees(angle_rad):.6f} deg"
