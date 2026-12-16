"""The attitude sees the SGP4 orbit at every RK4 stage time, in every backend.

A gravity-gradient torque makes the attitude depend on where the orbit is.
The reference integrates the rigid-body equations with SciPy's DOP853
(rtol 1e-12) as a DCM, with the orbit taken from ``sgp4.api.Satrec`` (the
Vallado et al. 2006 C++ code) at the integrator's own times and rotated
from TEME to GCRS with Skyfield 1.55.  Nothing here calls GenADCS for the
reference, so an orbit evaluated at the wrong stage time (for example the
RK4 mid stage at the step start) shows up as an attitude error far above
RK4's own truncation error.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from GenADCS import (
    AttitudeSolver,
    AttitudeState,
    DynamicsConfig,
    Environment,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SGP4OrbitalPropagator,
    Solver,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import StaticGravityGradientModel
from GenADCS.tests.conformance._oracles import import_oracle
from GenADCS.tests.conformance.propagation.sgp4_reference import GCRF_CASES

sgp4_api = import_oracle("sgp4.api")
skyfield_api = import_oracle("skyfield.api")
skyfield_sgp4lib = import_oracle("skyfield.sgp4lib")

LINE1, LINE2, EPOCH, _, _ = GCRF_CASES[4]  # 28057, near-circular LEO
DT, TF = 60.0, 3000.0
MU = 3.986004415e14  # IERS 2010 sec 1.2 TT-compatible Earth mu [m^3/s^2], the package default
INERTIA = np.array([[2.0, 0.1, 0.0], [0.1, 3.0, 0.2], [0.0, 0.2, 4.0]])
Q0 = np.array([0.8, 0.2, -0.4, 0.4]) / np.linalg.norm([0.8, 0.2, -0.4, 0.4])
W0 = np.array([1e-3, -2e-3, 1.5e-3])
# RK4 at 60 s is 3.7e-6 rad and 4.4e-9 rad/s from the reference; evaluating
# the mid stage at the step start instead gives 1.3e-2 rad and 2.7e-5 rad/s.
ANGLE_TOL = 2e-5  # rad
RATE_TOL = 2e-8  # rad/s


def _dcm_b_from_i(q: np.ndarray) -> np.ndarray:
    """Inertial-to-body DCM of a scalar-first Hamilton quaternion q_B<-I."""
    w, x, y, z = q
    return np.array(
        [
            [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ]
    )


def _reference():
    sat = sgp4_api.Satrec.twoline2rv(LINE1, LINE2)
    ts = skyfield_api.load.timescale(builtin=True)
    # GCRS->TEME at mid run; precession-nutation drifts far below 1e-6 rad in 50 min.
    mid = ts.utc(2000, 1, 1.5 + (EPOCH + 0.5 * TF / 86400.0 - 2451545.0))
    gcrs_from_teme = skyfield_sgp4lib.TEME.rotation_at(mid).T

    def position(t: float) -> np.ndarray:
        err, r_km, _ = sat.sgp4_tsince(t / 60.0)
        assert err == 0
        return gcrs_from_teme @ (np.asarray(r_km) * 1e3)

    def rhs(t: float, s: np.ndarray) -> np.ndarray:
        dcm, w = s[:9].reshape(3, 3), s[9:]
        r = position(t)
        radius = np.linalg.norm(r)
        r_b = dcm @ (r / radius)
        torque = 3.0 * MU / radius**3 * np.cross(r_b, INERTIA @ r_b)
        w_cross = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
        return np.concatenate(
            [(-w_cross @ dcm).ravel(),
             np.linalg.solve(INERTIA, torque - np.cross(w, INERTIA @ w))]
        )

    y0 = np.concatenate([_dcm_b_from_i(Q0).ravel(), W0])
    return solve_ivp(rhs, (0.0, TF), y0, method="DOP853", rtol=1e-12, atol=1e-14,
                     dense_output=True)


@pytest.fixture(scope="module")
def reference():
    return _reference()


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_rk4_attitude_matches_reference_on_sgp4_orbit(backend: str, reference) -> None:
    assert Environment().planetary_body.gravitational_parameter == MU
    geometry = SatelliteGeometry(10.0, INERTIA)
    state = State(
        AttitudeState(Q0, W0),
        # Placeholder orbit: SGP4 replaces it at the initial epoch.
        OrbitalState.from_cartesian([7.0e6, 0.0, 0.0], [0.0, 7.5e3, 0.0], EPOCH),
    )
    solver = Solver(
        orbital=OrbitalSolver(SGP4OrbitalPropagator(DT, (LINE1, LINE2))),
        attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
        tf=TF,
    )
    result = simulate(
        Satellite(geometry), Environment(),
        DynamicsConfig(torques=[StaticGravityGradientModel(geometry)]),
        state, solver, backend=backend, resultsformat=ResultsFormat(N=1),
    )
    samples = result.satellites["sat_000"]
    q = samples.fields["satellite_attitude"]
    w = samples.fields["satellite_rate"]
    angle, rate = [], []
    for i, t in enumerate(samples.times_s):
        expected = reference.sol(t)
        dcm = expected[:9].reshape(3, 3)
        cos_angle = (np.trace(dcm.T @ _dcm_b_from_i(q[i])) - 1.0) / 2.0
        angle.append(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
        rate.append(np.linalg.norm(w[i] - expected[9:]))
    assert max(angle) < ANGLE_TOL
    assert max(rate) < RATE_TOL
