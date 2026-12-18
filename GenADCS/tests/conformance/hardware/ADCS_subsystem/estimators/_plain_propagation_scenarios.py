"""Shared simulate() scenarios for the plain-filter propagation tests.

``regression_run`` is also how ``data/constant_rate_47d3e155.npz`` was
recorded: this module run on a playground checkout, without the
``propagation`` keyword (constant rate was the playground's only model
before the dynamics model existed), on Linux x86_64 (the file's
``recorded_on`` entry). The ``commit/<backend>`` entries all point to
playground 47d3e155, which re-records the earlier 11f37d8dd arrays after
the exact SO(3) reset moved the filter outputs by up to 3.6e-9.
Keep the three backends on the same revision when updating these arrays.
The fixture is a cross-build regression check.
"""

from typing import Any

import numpy as np

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("Python", "C", "Rust")
KIND_NAMES = (
    "AttitudeMEKF",
    "AttitudeEKF",
    "AttitudeSequentialUKF",
    "AttitudeBatchedUKF",
    "AttitudeSequentialSRUKF",
)
REGRESSION_STRIDE = 5


def estimator(kind: str, quaternion, rate, scale: float, psd: float, **kwargs: Any):
    from GenADCS.backends.python.hardware.ADCS_subsystem import estimator as module

    size = 7 if kind == "AttitudeEKF" else 6
    covariance = np.eye(size) * scale
    if size == 7:
        covariance[:4, :4] = np.eye(4) * scale - np.outer(quaternion, quaternion) * scale
    return getattr(module, kind)(quaternion, rate, covariance, psd, **kwargs)


def orbit() -> OrbitalState:
    return OrbitalState.from_cartesian(
        (6_878_137.0, 0.0, 0.0), (0.0, 5_383.0, 5_383.0), 2_461_000.5
    )


def regression_run(backend: str, kind: str, **kwargs: Any) -> dict[str, np.ndarray]:
    """Gyro, magnetometer and tracker on a tumbling 3-axis body, 100 s."""
    rate = np.array([0.01, -0.015, 0.02])
    q0 = np.array([np.cos(0.1), np.sin(0.1), 0.0, 0.0])
    sensors = [
        Gyroscope(
            np.zeros(3), IDENTITY, IDENTITY, 0.2, np.eye(3) * 1e-8,
            np.array([1.2e-5, -0.8e-5, 0.5e-5]),
        ),
        Magnetometer(
            np.zeros(3), IDENTITY, IDENTITY, 8e-4, np.eye(3) * (80e-9) ** 2, np.zeros(3)
        ),
        AutonomousStarTracker(
            np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3),
            fov_half_angle=0.3,
        ),
    ]
    satellite = Satellite(
        SatelliteGeometry(12.0, np.diag([0.13, 0.10, 0.05]), []),
        ADCSSubsystem(
            sensors=sensors,
            estimator=estimator(kind, q0, rate + 1e-3, 1e-2, 1e-8, **kwargs),
            N=2,
        ),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        State(AttitudeState(IDENTITY, rate), orbit()),
        CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=100.0, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        resultsformat=ResultsFormat(N=2, estimated_attitude=True, estimated_rate=True),
        seed=11,
        model_satellite=satellite,  # the stored runs knew the gyro bias
    )
    fields = next(iter(result.satellites.values())).fields
    return {
        "attitude": np.asarray(fields["estimated_attitude"])[::REGRESSION_STRIDE],
        "rate": np.asarray(fields["estimated_rate"])[::REGRESSION_STRIDE],
    }
