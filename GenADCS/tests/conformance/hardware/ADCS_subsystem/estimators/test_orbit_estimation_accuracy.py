"""Orbit estimation against an independent truth (Python backend).

(a) The truth orbit is the coupled RK4 integration of point mass + J2..J6
    zonal gravity + NRLMSISE-00 drag. The orbit EKF models point mass + J2
    only, as in GenADCS 0.2.2, and must absorb the rest in its process noise.
    Reported: position and velocity RMS error and the time-averaged NEES.
(b) An attitude MEKF (gyro, magnetometer, fine Sun sensor) runs with its
    reference models on the estimated orbit and on the true orbit, at two GNSS
    grades. Once the attitude filter has settled, the attitude difference is
    bounded by the reference error: the dipole field direction moves by at
    most 3 |dr| / r, the Sun direction by |dr| / |r_sun|.

Printed numbers (``pytest -s``) are quoted in the pull request.
"""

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
    NRLMSISE00,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import ProjectedAreaDragForceModel, ZonalForceModel
from GenADCS.backends.python.hardware import SatellitePanel
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF, OrbitEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    GNSS,
    FineSunSensor,
    Gyroscope,
    Magnetometer,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
JD0 = 2_461_000.5
R0 = np.array([6_828_137.0, 0.0, 0.0])
V0 = np.array([0.0, 4_746.0, 5_987.0])  # near-circular, about 51.6 deg inclination
DT, EVERY = 1.0, 10
FIELDS = ("estimated_position", "estimated_velocity", "estimated_orbit_covariance")


def _geometry() -> SatelliteGeometry:
    half = 0.05
    faces = (
        ((0.0, 0.0, 0.15), (0.0, 0.0, 0.0), (0.1, 0.1)),
        ((0.0, 0.0, -0.15), (np.pi, 0.0, 0.0), (0.1, 0.1)),
        ((half, 0.0, 0.0), (0.0, np.pi / 2, 0.0), (0.1, 0.3)),
        ((-half, 0.0, 0.0), (0.0, -np.pi / 2, 0.0), (0.1, 0.3)),
        ((0.0, half, 0.0), (-np.pi / 2, 0.0, 0.0), (0.1, 0.3)),
        ((0.0, -half, 0.0), (np.pi / 2, 0.0, 0.0), (0.1, 0.3)),
    )
    panels = [SatellitePanel(p, o, d) for p, o, d in faces]
    return SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.01]), panels)


def _run(gnss_std, orbit_estimator, use_estimated=True, tf=5_400.0, attitude=False):
    geometry = _geometry()
    environment = Environment(
        planetary_body=Earth(), atmosphere=NRLMSISE00(), ephemeris=DE421(), magnetic_field=IGRF14()
    )
    dynamics = DynamicsConfig(
        forces=[ZonalForceModel(geometry, environment), ProjectedAreaDragForceModel(geometry)],
        torques=[],
    )
    noise = np.diag([gnss_std[0] ** 2] * 3 + [gnss_std[1] ** 2] * 3)
    sensors = [GNSS(noise, np.zeros(6))]
    estimator = None
    if attitude:
        sensors += [
            Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * (1e-6) ** 2, np.zeros(3)),
            Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1e-3, np.eye(3) * (1e-8) ** 2, np.zeros(3)),
            FineSunSensor(
                np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * (1e-4) ** 2, np.zeros(2),
                np.array([1.5, 1.5]),
            ),
        ]
        estimator = AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-4, 1e-12)
    adcs = ADCSSubsystem(
        sensors=sensors,
        estimator=estimator,
        N=EVERY,
        orbit_estimator=orbit_estimator,
    )
    result = simulate(
        Satellite(geometry, adcs),
        environment,
        dynamics,
        State(
            AttitudeState(IDENTITY, np.array([0.0, 0.0, 0.001])),
            OrbitalState.from_cartesian(tuple(R0), tuple(V0), JD0),
        ),
        CoupledSolver(CoupledRK4Propagator(dt=DT), tf=tf, progress=False),
        onboard_inputs=OnboardInputs(orbit="estimated" if use_estimated else "ideal"),
        backend="Python",
        resultsformat=ResultsFormat(
            N=EVERY,
            satellite_position=True,
            satellite_velocity=True,
            satellite_attitude=True,
            estimated_attitude=attitude,
        ),
        seed=21,
    )
    return next(iter(result.satellites.values())).fields


def _ekf(std_r: float, std_v: float) -> OrbitEKF:
    # Q per 10 s tick absorbs J3..J6 and drag (both about 1e-5 m/s^2 here).
    return OrbitEKF(
        R0 + np.array([std_r, -std_r, 0.5 * std_r]),
        V0 + np.array([std_v, 0.5 * std_v, -std_v]),
        np.diag([std_r**2 * 4] * 3 + [std_v**2 * 4] * 3),
        np.diag([1e-2] * 3 + [1e-6] * 3),
        gravity_degree=2,
        record=FIELDS,
    )


def test_j2_ekf_on_a_j2_to_j6_and_drag_truth() -> None:
    fields = _run((10.0, 0.1), _ekf(10.0, 0.1))
    error = np.hstack(
        (
            fields["estimated_position"] - fields["satellite_position"],
            fields["estimated_velocity"] - fields["satellite_velocity"],
        )
    )
    covariance = fields["estimated_orbit_covariance"].reshape(-1, 6, 6)
    nees = np.array([e @ np.linalg.solve(p, e) for e, p in zip(error, covariance)])
    settled = slice(len(nees) // 10, None)
    rms_r = float(np.sqrt(np.mean(np.sum(error[settled, :3] ** 2, axis=1))))
    rms_v = float(np.sqrt(np.mean(np.sum(error[settled, 3:] ** 2, axis=1))))
    mean_nees = float(np.mean(nees[settled]))
    print(f"\n(a) J2 EKF vs J2-J6+drag truth: position RMS {rms_r:.2f} m, "
          f"velocity RMS {rms_v:.4f} m/s, mean NEES {mean_nees:.2f} (6 expected)")
    # Better than the raw 10 m / 0.1 m/s readings (17.3 m / 0.173 m/s RMS norms).
    assert rms_r < 10.0 * np.sqrt(3.0)
    assert rms_v < 0.1 * np.sqrt(3.0)
    # The process noise covers the unmodelled forces: NEES is not inflated.
    assert mean_nees < 2.0 * 6.0


def _angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(q1 * q2, axis=1))
    return 2.0 * np.arccos(np.clip(dot, 0.0, 1.0))


@pytest.mark.parametrize("grade", ((10.0, 0.1), (500.0, 1.0)), ids=("10m", "500m"))
def test_attitude_with_estimated_orbit_stays_within_the_reference_bound(grade) -> None:
    tf = 1_800.0
    estimated = _run(grade, _ekf(*grade), True, tf=tf, attitude=True)
    truth = _run(grade, _ekf(*grade), False, tf=tf, attitude=True)
    np.testing.assert_array_equal(estimated["satellite_position"], truth["satellite_position"])
    attitude_true = estimated["satellite_attitude"]
    error_estimated = _angle(estimated["estimated_attitude"], attitude_true)
    error_truth = _angle(truth["estimated_attitude"], attitude_true)
    difference = _angle(estimated["estimated_attitude"], truth["estimated_attitude"])
    position_error = np.linalg.norm(estimated["estimated_position"] - estimated["satellite_position"], axis=1)
    radius = np.linalg.norm(estimated["satellite_position"], axis=1)
    # While the attitude filter converges (its error is then hundreds of
    # arcseconds) its gain is large and the reference error is not a bound;
    # the bound applies once it has settled, from 300 s on.
    settled = slice(int(300.0 / (DT * EVERY)), None)
    bound = 3.0 * np.max(position_error[settled] / radius[settled]) + np.max(position_error[settled]) / 1.47e11
    rms = lambda a: float(np.sqrt(np.mean(a**2)))  # noqa: E731
    arcsec = lambda a: np.degrees(a) * 3600.0  # noqa: E731
    print(
        f"\n(b) GNSS {grade[0]:g} m / {grade[1]:g} m/s, after 300 s: attitude error RMS "
        f"{arcsec(rms(error_estimated[settled])):.2f} arcsec (estimated orbit) vs "
        f"{arcsec(rms(error_truth[settled])):.2f} arcsec (true orbit); difference RMS "
        f"{arcsec(rms(difference[settled])):.3f}, max {arcsec(difference[settled].max()):.3f} arcsec, "
        f"bound {arcsec(bound):.3f} arcsec, max |dr| {position_error[settled].max():.1f} m; "
        f"first 300 s max difference {arcsec(difference[: settled.start].max()):.2f} arcsec"
    )
    assert difference[settled].max() > 0.0
    assert difference[settled].max() <= bound
