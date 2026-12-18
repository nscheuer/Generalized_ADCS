from importlib import import_module
from typing import Any

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS import (
    IGRF14,
    WMM,
    AttitudeSolver,
    AttitudeState,
    AugmentedAttitudeMEKF,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.dynamics import StaticResidualDipoleModel
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

# NOAA WMM2025 test values (WMM2025_TEST_VALUES.txt, published with the
# WMM2025 report): decimal year, height above the WGS84 ellipsoid [km],
# geodetic latitude and longitude [deg], X north, Y east, Z down [nT].
NOAA_TEST_VALUES = (
    (2025.0, 0.0, 80.0, 0.0, 6521.6, 145.9, 54791.5),
    (2025.0, 0.0, 0.0, 120.0, 39677.8, -109.6, -10580.2),
    (2025.0, 0.0, -80.0, 240.0, 6117.5, 15751.9, -52022.5),
    (2025.0, 100.0, 80.0, 0.0, 6216.0, 92.4, 52598.8),
    (2025.0, 100.0, 0.0, 120.0, 37688.6, -96.2, -10152.1),
    (2025.0, 100.0, -80.0, 240.0, 5907.6, 14780.3, -49540.7),
    (2027.5, 0.0, 80.0, 0.0, 6500.8, 294.5, 54869.4),
    (2027.5, 0.0, 0.0, 120.0, 39701.6, -167.4, -10381.8),
    (2027.5, 0.0, -80.0, 240.0, 6200.7, 15730.3, -51783.7),
    (2027.5, 100.0, 80.0, 0.0, 6196.7, 233.8, 52670.5),
    (2027.5, 100.0, 0.0, 120.0, 37711.5, -148.7, -9969.8),
    (2027.5, 100.0, -80.0, 240.0, 5984.0, 14760.1, -49317.7),
)
# UTC Julian dates of 2025.0 and 2027.5 (2027-07-02T12:00, half of 365 days).
UTC_JD = {2025.0: 2460676.5, 2027.5: 2461589.0}
SIM_EPOCH_JD = 2461192.5  # 2026-06-01


@pytest.mark.parametrize("year,height,lat_deg,lon_deg,x,y,z", NOAA_TEST_VALUES)
def test_wmm_matches_noaa_test_values(
    magnetic_api: Any,
    year: float,
    height: float,
    lat_deg: float,
    lon_deg: float,
    x: float,
    y: float,
    z: float,
) -> None:
    backend = magnetic_api.__name__.split(".")[2]
    frames = import_module(f"GenADCS.backends.{backend}.helpers.math.frames")
    a, f = 6378.137, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    ecef = 1000.0 * np.array(
        (
            (n + height) * np.cos(lat) * np.cos(lon),
            (n + height) * np.cos(lat) * np.sin(lon),
            (n * (1.0 - e2) + height) * np.sin(lat),
        )
    )
    jd = UTC_JD[year]
    # The model rotates GCRF to ECEF internally; the backend's own rotation
    # round-trips the test point, so only the field model itself is compared.
    rotation = np.asarray(frames.gcrf_to_ecef_matrix(jd, jd + 69.184 / 86400.0))
    b = rotation @ np.asarray(magnetic_api.WMM().field(rotation.T @ ecef, jd)) * 1e9
    north = np.array((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)))
    east = np.array((-np.sin(lon), np.cos(lon), 0.0))
    down = -np.array((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    # Published values are rounded to 0.1 nT.
    np.testing.assert_allclose(
        (b @ north, b @ east, b @ down), (x, y, z), rtol=0.0, atol=0.06
    )


@pytest.mark.parametrize("jd", (2460676.0, 2462502.5))  # 2024-12-31T12, 2030-01-01
def test_wmm_rejects_dates_outside_2025_through_2029(magnetic_api: Any, jd: float) -> None:
    with pytest.raises(ValueError, match="2025"):
        magnetic_api.WMM().field(np.array((6_778_137.0, 0.0, 0.0)), jd)


def _state() -> State:
    mu = Environment().planetary_body.gravitational_parameter
    radius = 6_878_137.0
    speed = float(np.sqrt(mu / radius))
    return State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        OrbitalState.from_cartesian(
            [-radius * 0.69636424, -radius * 0.69636424, radius * 0.17364818],
            [speed * 0.70710678, -speed * 0.70710678, 0.0],
            SIM_EPOCH_JD,
        ),
    )


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_simulation_uses_wmm_for_magnetometer_and_dipole(backend: str) -> None:
    """Magnetometer and residual-dipole torque come from WMM, not IGRF-14.

    The reference is the same backend's WMM, checked against NOAA above.
    """
    module = {"Python": "python", "C": "cpp", "Rust": "rust"}[backend]
    native = import_module(f"GenADCS.backends.{module}.environment.magnetic_field_model")
    inertia = np.diag([0.12, 0.15, 0.18])
    dipole = np.array([0.6, -0.3, 0.5])
    step = 0.01
    adcs = ADCSSubsystem(
        sensors=[
            Magnetometer(
                np.zeros(3),
                np.array([1.0, 0.0, 0.0, 0.0]),
                np.array([1.0, 0.0, 0.0, 0.0]),
                1e-3,
                np.eye(3) * 1e-18,
                np.zeros(3),
            )
        ]
    )
    result = simulate(
        Satellite(SatelliteGeometry(mass=10.0, inertia=inertia), adcs=adcs),
        Environment(magnetic_field=WMM()),
        DynamicsConfig(torques=[StaticResidualDipoleModel(dipole)]),
        _state(),
        CoupledSolver(propagator=CoupledRK4Propagator(step), tf=step),
        backend=backend,
        resultsformat=ResultsFormat(magnetometer_clean=True, satellite_rate=True),
    ).satellites["sat_000"]
    position = np.asarray(_state().orbit.position)
    wmm = np.asarray(native.WMM().field(position, SIM_EPOCH_JD))
    igrf = np.asarray(IGRF14().field(position, SIM_EPOCH_JD))
    assert np.linalg.norm(wmm - igrf) > 1e-8  # 13.7 nT: IGRF-14 fails both checks
    # Identity attitude and mounting: the clean reading is the inertial field.
    np.testing.assert_allclose(result.magnetometer_clean[0], wmm, rtol=0.0, atol=1e-12)
    # From rest, one short step gives rate = step * I^-1 (m x B); the orbit
    # moves 75 m in the step (3e-6 relative), IGRF-14 differs by 5.5e-4.
    expected_rate = step * np.linalg.solve(inertia, np.cross(dipole, wmm))
    np.testing.assert_allclose(
        result.satellite_rate[-1],
        expected_rate,
        rtol=0.0,
        atol=5e-5 * np.abs(expected_rate).max(),
    )


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("consumer", ("magnetometer", "estimator", "residual", "magnetorquer"))
def test_wmm_evaluated_only_when_needed(backend: str, consumer: str) -> None:
    """Cross the end of WMM coverage between two ADCS ticks.

    With a two-second sampling interval only t=0 needs a field. With a
    one-second interval the second sample is out of range. A configured
    torque needs the field at RK stages even when its current dipole is zero.
    """
    q = np.array([1.0, 0.0, 0.0, 0.0])
    end_jd = 2462502.5  # 2030-01-01, the first day after WMM2025 coverage
    state = State(
        AttitudeState(q, np.zeros(3)),
        OrbitalState.from_cartesian(
            [7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], end_jd - 0.5 / 86400.0
        ),
    )
    adcs = ADCSSubsystem(N=2)
    if consumer == "estimator":
        adcs.estimator = AugmentedAttitudeMEKF(
            q,
            np.zeros(3),
            np.eye(9) * 1e-5,
            1e-10,
            estimate_residual_dipole=True,
            initial_residual_dipole=np.array([0.5, 0.0, 0.0]),
            residual_dipole_psd=1e-14,
        )
    else:
        adcs.sensors = [Magnetometer(np.zeros(3), q, q, 1.0, np.eye(3) * 1e-18, np.zeros(3))]
    if consumer == "magnetorquer":
        adcs.magnetorquers = [Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.1)]
    torques = [StaticResidualDipoleModel(np.zeros(3))] if consumer == "residual" else []

    def run() -> Any:
        return simulate(
            Satellite(SatelliteGeometry(mass=6.0, inertia=np.eye(3)), adcs),
            Environment(magnetic_field=WMM()),
            DynamicsConfig(forces=[], torques=torques),
            state,
            CoupledSolver(CoupledRK4Propagator(1.0), tf=1.0, progress=False),
            backend=backend,
            resultsformat=ResultsFormat(
                magnetometer_clean=consumer != "estimator", estimated_rate=consumer == "estimator"
            ),
            onboard_inputs=OnboardInputs(orbit="ideal"),
        ).satellites["sat_000"]

    if consumer in ("magnetometer", "estimator"):
        result = run()
        rows = result.estimated_rate if consumer == "estimator" else result.magnetometer_clean
        assert np.isfinite(rows[0]).all()
        assert np.isnan(rows[1]).all()
        adcs.N = 1
    with pytest.raises(ValueError, match="2025"):
        run()


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("solver", ("rk4", "dop853", "split", "fleet"))
@pytest.mark.parametrize("consumer", ("magnetometer", "estimator"))
def test_wmm_as_only_field_consumer(backend: str, solver: str, consumer: str) -> None:
    """Check WMM against NOAA when the plant itself needs no field."""
    # Use the 2025.0 equatorial point at 120 E, 100 km above WGS 84. As
    # above, the frame conversion just places and recovers the test point.
    jd = UTC_JD[2025.0]
    module = {"Python": "python", "C": "cpp", "Rust": "rust"}[backend]
    frames = import_module(f"GenADCS.backends.{module}.helpers.math.frames")
    rotation = np.asarray(frames.gcrf_to_ecef_matrix(jd, jd + 69.184 / 86400.0))
    radial = np.array([-0.5, np.sqrt(3) / 2, 0.0])
    north = np.array([0.0, 0.0, 1.0])
    east = np.cross(north, radial)
    field_nt = 37688.6 * north - 96.2 * east + 10152.1 * radial
    q = np.array([1.0, 0.0, 0.0, 0.0])
    state = State(
        AttitudeState(q, np.zeros(3)),
        OrbitalState.from_cartesian(
            rotation.T @ (6_478_137.0 * radial), rotation.T @ (7800.0 * east), jd
        ),
    )
    adcs = ADCSSubsystem(N=1)
    if consumer == "estimator":
        adcs.estimator = AugmentedAttitudeMEKF(
            q,
            np.zeros(3),
            1e-5 * np.eye(9),
            0.0,
            estimate_residual_dipole=True,
            initial_residual_dipole=rotation.T @ north,
        )
    else:
        adcs.sensors = [
            Magnetometer(np.zeros(3), q, q, 1.0, 1e-18 * np.eye(3), np.zeros(3))
        ]
    satellite = Satellite(SatelliteGeometry(6.0, np.eye(3)), adcs)
    dt = 1e-4
    if solver == "split":
        integration = Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt)),
            tf=dt,
            progress=False,
        )
    else:
        method = CoupledDOP853Propagator if solver == "dop853" else CoupledRK4Propagator
        integration = CoupledSolver(method(dt), tf=dt, progress=False)
    fmt = ResultsFormat(
        magnetometer_clean=consumer == "magnetometer",
        estimated_rate=consumer == "estimator",
    )
    args = (
        satellite,
        Environment(magnetic_field=WMM()),
        DynamicsConfig(forces=[], torques=[]),
    )
    if solver == "fleet":
        result = simulate_constellation(
            *args,
            [state, state],
            integration,
            backend=backend,
            resultsformat=fmt,
            onboard_inputs=OnboardInputs(orbit="ideal"),
        ).satellites["sat_001"]
    else:
        result = simulate(
            *args,
            state,
            integration,
            backend=backend,
            resultsformat=fmt,
            onboard_inputs=OnboardInputs(orbit="ideal"),
        ).satellites["sat_000"]
    # NOAA rounds each component to 0.1 nT. The orbit moves under 0.8 m
    # during the step. Substituting IGRF-14 changes both checks by >2 nT.
    if consumer == "magnetometer":
        np.testing.assert_allclose(
            1e9 * (rotation @ result.magnetometer_clean[0]), field_nt, rtol=0, atol=0.1
        )
    else:
        # Unit inertia and unit dipole, starting from rest: rate / dt = m x B.
        np.testing.assert_allclose(result.satellite_rate, 0.0, rtol=0, atol=1e-16)
        np.testing.assert_allclose(
            (1e9 / dt) * (rotation @ result.estimated_rate[1]),
            np.cross(north, field_nt),
            rtol=0,
            atol=0.1,
        )
