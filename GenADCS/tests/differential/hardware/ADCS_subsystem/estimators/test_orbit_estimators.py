"""Differential: the orbit estimators agree across Python, C++ and Rust.

This is a regression check on parity, not an oracle; the expected values of
each backend are tested against independent references elsewhere.
"""

from importlib import import_module

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF, OrbitEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import GNSS, Magnetometer

R0 = np.array([6_878_137.0, 1.0e4, -3.0e4])
V0 = np.array([5.0, 5_383.0, 5_383.0])
P0 = np.diag([1e6] * 3 + [1.0] * 3)
Q = np.diag([1.0] * 3 + [1e-4] * 3)
NOISE = np.array(
    [
        [100.0, 20.0, 0.0, 1.0, 0.0, 0.0],
        [20.0, 64.0, 5.0, 0.0, 0.5, 0.0],
        [0.0, 5.0, 36.0, 0.0, 0.0, 0.2],
        [1.0, 0.0, 0.0, 0.04, 0.001, 0.0],
        [0.0, 0.5, 0.0, 0.001, 0.0225, 0.0],
        [0.0, 0.0, 0.2, 0.0, 0.0, 0.01],
    ]
)
JD0 = 2_461_000.5
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _module(name: str):
    return import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem")


def _sequence(module, frame: str, degree: int):
    rng = np.random.default_rng(5)
    ekf = module.OrbitEKF(R0, V0, P0, Q, gravity_degree=degree, measurement_noise_frame=frame)
    estimate = ekf.prepare()
    x = np.concatenate((R0, V0))
    rows = []
    for k in range(30):
        z = x + rng.normal(size=6) * np.array([10.0] * 3 + [0.1] * 3)
        readings = [z] if k % 7 else [np.full(6, np.nan)]
        if k % 5 == 0:
            readings.append(z + 3.0)
        estimate = ekf.update(
            estimate, readings, [NOISE] * len(readings), 0.0 if k == 0 else 10.0, JD0 + k * 10.0 / 86400.0
        )
        x = x + np.concatenate((x[3:], -3.986004418e14 * x[:3] / np.linalg.norm(x[:3]) ** 3)) * 10.0
        rows.append(np.concatenate((estimate.position, estimate.velocity, np.asarray(estimate.covariance).ravel())))
    return np.array(rows)


@pytest.mark.parametrize("frame", ("sensor", "ecef"))
@pytest.mark.parametrize("degree", (0, 2))
def test_update_sequences_agree(frame: str, degree: int) -> None:
    reference = _sequence(_module("python"), frame, degree)
    for name in ("cpp", "rust"):
        other = _sequence(_module(name), frame, degree)
        # Position and velocity: cross-backend FMA contraction leaves ~1e-12
        # relative differences that compound through the EKF updates.
        np.testing.assert_allclose(other[:, :6], reference[:, :6], rtol=1e-10, atol=1e-6)
        # The covariance compounds the same ulp-level differences through the
        # gradient products, and its smallest entries are ~1e-2.
        np.testing.assert_allclose(other[:, 6:], reference[:, 6:], rtol=1e-8, atol=1e-10)


def _simulate(backend: str, gnss_noise: np.ndarray) -> dict:
    estimator = OrbitEKF(
        R0 + 300.0, V0 + 0.3, P0, Q * 1e-6, gravity_degree=0,
        record=("estimated_position", "estimated_velocity", "estimated_orbit_covariance"),
    )
    adcs = ADCSSubsystem(
        sensors=[
            Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-16, np.zeros(3)),
            GNSS(gnss_noise, np.zeros(6)),
        ],
        estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-3, 1e-12),
        N=10,
        orbit_estimator=estimator,
    )
    result = simulate(
        Satellite(SatelliteGeometry(10.0, np.diag([0.1, 0.1, 0.1]), []), adcs),
        Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        State(AttitudeState(IDENTITY, np.array([0.001, 0.0, 0.0])), OrbitalState.from_cartesian(tuple(R0), tuple(V0), JD0)),
        CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=200.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(N=10, estimated_attitude=True, gnss_reading=True),
        seed=11,
    )
    return next(iter(result.satellites.values())).fields


def test_simulate_orbit_estimates_agree() -> None:
    # Python and Rust draw the same GNSS noise, so their estimates match to
    # rounding. The C++ sensor draws its own noise; with 1 mm / 10 um/s GNSS
    # noise its estimates must agree to well under 1 cm.
    noise = np.diag([1e-6] * 3 + [1e-10] * 3)
    fields = {backend: _simulate(backend, noise) for backend in ("Python", "C", "Rust")}
    for backend, atol_r, atol_v, rtol_p in (("Rust", 1e-6, 1e-9, 1e-9), ("C", 1e-2, 1e-4, 1e-6)):
        np.testing.assert_allclose(
            fields[backend]["estimated_position"], fields["Python"]["estimated_position"], rtol=0, atol=atol_r
        )
        np.testing.assert_allclose(
            fields[backend]["estimated_velocity"], fields["Python"]["estimated_velocity"], rtol=0, atol=atol_v
        )
        np.testing.assert_allclose(
            fields[backend]["estimated_orbit_covariance"],
            fields["Python"]["estimated_orbit_covariance"],
            rtol=rtol_p,
            atol=1e-15,
        )
