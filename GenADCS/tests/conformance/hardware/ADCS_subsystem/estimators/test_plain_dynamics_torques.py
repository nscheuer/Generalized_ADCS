"""Conformance: the dynamics model's magnetorquer and disturbance torques.

The plain filters start at the true state with a negligible covariance and
are left to predict: the sensors either are absent or are so noisy that their
updates move the estimate by less than 1e-12. The reference is the simulated
truth, which integrates the same torques with the simulation's own RK4, not
another backend's estimate. The estimate differs from it only through the
documented approximations of the estimator model: field, position and relative
velocity interpolated linearly over a sensor tick, density, Sun and
illumination held at the tick, and RK4 substeps over the tick.

Measured at a 1 s (magnetorquer) and 2 s (disturbance) tick, on all three
backends: the magnetorquer case stays within 6.4e-5 deg of truth, the
disturbance case within 0.21 deg. The disturbance error is first order in the
step (0.104 deg with the step and tick halved), as a held input gives, while
drag spins the body up to 0.03 rad/s. The tolerances below leave a margin of
about 15 and 2.4. Leaving the torque out of the estimator moves the estimate
by up to 180 deg, which each test also checks.
"""

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    NRLMSISE00,
    OnboardInputs,
    WMM,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    Magnetorquer,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    SMADAtmosphere,
    SpaceWeather,
    State,
    simulate,
    with_model_dipole,
)
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, BCross
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NoGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)

from ._plain_propagation_scenarios import BACKENDS, IDENTITY, estimator

KINDS = ("AttitudeMEKF", "AttitudeSequentialUKF")
DISTURBANCES = ("gravity_gradient", "residual_dipole", "drag", "srp")
MTQ_TOLERANCE_DEG = 1e-3
DISTURBANCE_TOLERANCE_DEG = 0.5


def _attitude_error_deg(run) -> np.ndarray:
    truth = np.asarray(run.satellite_attitude)
    estimate = np.asarray(run.estimated_attitude)
    rows = min(len(truth), len(estimate))
    dot = np.abs(np.sum(truth[:rows] * estimate[:rows], axis=1))
    return np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))


def _magnetorquer_run(backend: str, kind: str, propagation: str) -> np.ndarray:
    """600 s B-cross detumble from 0.11 rad/s; the dipoles saturate at 0.5 A m^2.

    The gyro (0.1 rad/s) and magnetometer (1 uT) noise only drives the
    controller: with a 1e-16 covariance their Kalman gain is below 1e-12.
    """
    rate = np.array([0.08, -0.06, 0.05])
    adcs = ADCSSubsystem(
        magnetorquers=[
            Magnetorquer((0, 0, 0), (1, 0, 0), 0.5),
            Magnetorquer((0, 0, 0), (0, 1, 0), 0.5),
            Magnetorquer((0, 0, 0), (0, 0, 1), 0.5),
        ],
        sensors=[
            Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-12 * np.eye(3), np.zeros(3)),
            Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-2 * np.eye(3), np.zeros(3)),
        ],
        estimator=estimator(kind, IDENTITY, rate, 1e-16, 1e-24, propagation=propagation),
        N=4,
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[ADCSMode("detumble", goal=NoGoal(), controller=BCross(gain=0.05))],
        ),
    )
    result = simulate(
        Satellite(SatelliteGeometry(12.0, np.diag((0.15, 0.12, 0.08)), []), adcs),
        Environment(planetary_body=Earth(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        State(
            AttitudeState(IDENTITY, rate),
            OrbitalState.from_cartesian((6_878_137.0, 0.0, 0.0), (0.0, 5_382.9, 5_382.9), 2_461_000.5),
        ),
        CoupledSolver(CoupledRK4Propagator(dt=0.25), tf=600.0, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        resultsformat=ResultsFormat(N=4, estimated_attitude=True, estimated_rate=True),
        seed=3,
    )
    return _attitude_error_deg(next(iter(result.satellites.values())))


# 3U-like box with one offset solar panel, so drag and SRP have a lever arm.
PANELS = [
    SatellitePanel((0.05, 0, 0), (0, np.pi / 2, 0), (0.1, 0.3)),
    SatellitePanel((-0.05, 0, 0), (0, -np.pi / 2, 0), (0.1, 0.3)),
    SatellitePanel((0, 0.05, 0), (-np.pi / 2, 0, 0), (0.3, 0.1)),
    SatellitePanel((0, -0.05, 0), (np.pi / 2, 0, 0), (0.3, 0.1)),
    SatellitePanel((0, 0, 0.15), (0, 0, 0), (0.1, 0.1)),
    SatellitePanel((0, 0, -0.15), (np.pi, 0, 0), (0.1, 0.1)),
    SatellitePanel((0.2, 0.1, 0.0), (0, np.pi / 2, 0), (0.3, 0.6)),
]


def _disturbance_run(backend: str, kind: str, modelled: tuple[str, ...]) -> np.ndarray:
    """1200 s at 300 km, slow tumble, truth with all four disturbance torques."""
    geometry = SatelliteGeometry(4.0, np.diag((8.3e-3, 6.3e-3, 3.3e-3)), PANELS)
    rate = np.array([0.002, -0.001, 0.003])
    sat = Satellite(
        geometry,
        ADCSSubsystem(
            sensors=[],
            estimator=estimator(kind, IDENTITY, rate, 1e-16, 1e-24, disturbance_torques=modelled),
            N=4,
        ),
    )
    dynamics = DynamicsConfig(
        forces=[],
        torques=[
            StaticGravityGradientModel(geometry),
            StaticResidualDipoleModel(np.array([0.05, -0.03, 0.02])),
            ProjectedAreaDragTorqueModel(geometry),
            ProjectedAreaSRPTorqueModel(geometry),
        ],
    )
    result = simulate(
        sat,
        Environment(
            planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14(), atmosphere=NRLMSISE00()
        ),
        dynamics,
        State(
            AttitudeState(IDENTITY, rate),
            OrbitalState.from_cartesian((6_678_137.0, 0.0, 0.0), (0.0, 7_726.0, 0.0), 2_461_000.5),
        ),
        CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=1200.0, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        resultsformat=ResultsFormat(N=4, estimated_attitude=True, estimated_rate=True),
        model_satellite=with_model_dipole(sat, dynamics),
        seed=2,
    )
    return _attitude_error_deg(next(iter(result.satellites.values())))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_magnetorquer_torque_prediction_follows_truth(backend: str, kind: str) -> None:
    error = _magnetorquer_run(backend, kind, "dynamics")
    assert error.max() < MTQ_TOLERANCE_DEG, error.max()
    assert _magnetorquer_run(backend, kind, "constant_rate").max() > 10.0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_disturbance_torque_prediction_follows_truth(backend: str, kind: str) -> None:
    error = _disturbance_run(backend, kind, DISTURBANCES)
    assert error.max() < DISTURBANCE_TOLERANCE_DEG, error.max()
    assert _disturbance_run(backend, kind, ()).max() > 10.0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_wmm_dipole_prediction_without_magnetometer(backend: str, kind: str) -> None:
    """One millisecond from rest, with no sensor or feedback corrections."""
    # NOAA WMM2025 test row, 2025.0, 100 km, 0° N, 120° E. Rotate the
    # published North/East/Down field (37688.6, -96.2, -10152.1) nT to
    # GCRF using Skyfield's itrs.rotation_at(t).T at t = ut1_jd(2460676.5).
    position = (-4920176.816, -4214020.967, 12098.944)
    field = 1e-9 * np.array([-7681.579, -6529.570, 37707.599])
    dipole = np.array([0.6, -0.3, 0.5])
    inertia = np.diag([0.12, 0.15, 0.18])
    dt = 0.001
    predictor = estimator(
        kind, IDENTITY, np.zeros(3), 1e-16, 1e-24, disturbance_torques=("residual_dipole",)
    )
    sat = Satellite(
        SatelliteGeometry(10.0, inertia), ADCSSubsystem(sensors=[], estimator=predictor, N=1)
    )
    result = simulate(
        sat,
        Environment(magnetic_field=WMM()),
        DynamicsConfig(forces=[], torques=[]),
        State(
            AttitudeState(IDENTITY, np.zeros(3)),
            OrbitalState.from_cartesian(position, (-5200.0, 6100.0, 0.0), 2460676.5),
        ),
        CoupledSolver(CoupledRK4Propagator(dt), tf=dt, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        model_satellite=with_model_dipole(sat, dipole),
        resultsformat=ResultsFormat(estimated_rate=True),
    ).satellites["sat_000"]
    expected = dt * np.linalg.solve(inertia, np.cross(dipole, field))
    # Allow for the rounded NOAA field and 8 m of motion in the time step.
    np.testing.assert_allclose(result.estimated_rate[-1], expected, rtol=0, atol=2e-12)


@pytest.mark.parametrize("model", ("smad", "recorded", "pinned"))
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_estimator_drag_uses_configured_atmosphere(backend: str, model: str) -> None:
    """Only the estimator requests drag. The plant has no drag model."""
    # 2024-05-12 06:00 UTC at lat = lon = 0 and 400 km, from Skyfield
    # wgs84.latlon(0, 0, elevation_m=400000).at(ts.ut1_jd(jd)).position.m.
    jd = 2460442.75
    position = np.array([5206937.894, -4339446.049, -12121.985])
    altitude = np.linalg.norm(position) * 1e-3 - 6378.1363
    if model == "smad":
        density = 1.6e-11
        atmosphere = SMADAtmosphere([altitude - 10, altitude + 10], [2 * density, 0.5 * density])
    else:
        # pymsis 0.13 NRLMSISE-00 reference in the space-weather tests.
        density = 6.797019544424465e-12
        if model == "recorded":
            record = SpaceWeather.from_arrays(2460442.5, [213.7], [178.0], [53.0])
            atmosphere = NRLMSISE00(space_weather=record)
        else:
            atmosphere = NRLMSISE00(f107=213.7, f107a=178.0, ap=53.0)
    # Pick the velocity along +z relative to the atmosphere. One panel
    # normal to +z at x = 0.2 m gives a positive torque about y.
    speed, dt = 7600.0, 0.001
    velocity = np.array([0.0, 0.0, speed]) + np.cross([0, 0, 7.292115e-5], position)
    panel = SatellitePanel((0.2, 0, 0), (0, 0, 0), (0.3, 0.6), cd=2.2)
    geometry = SatelliteGeometry(4.0, np.diag([0.08, 0.06, 0.05]), [panel])
    predictor = estimator(
        "AttitudeMEKF", IDENTITY, np.zeros(3), 1e-16, 1e-24, disturbance_torques=("drag",)
    )
    result = simulate(
        Satellite(geometry, ADCSSubsystem(sensors=[], estimator=predictor, N=1)),
        Environment(atmosphere=atmosphere),
        DynamicsConfig(forces=[], torques=[]),
        State(AttitudeState(IDENTITY, np.zeros(3)), OrbitalState.from_cartesian(position, velocity, jd)),
        CoupledSolver(CoupledRK4Propagator(dt), tf=dt, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        resultsformat=ResultsFormat(estimated_rate=True),
    ).satellites["sat_000"]
    force = 0.5 * density * speed**2 * 0.3 * 0.6 * 2.2
    expected = dt * 0.2 * force / 0.06
    np.testing.assert_allclose(result.estimated_rate[-1, 1], expected, rtol=5e-5, atol=0.0)
