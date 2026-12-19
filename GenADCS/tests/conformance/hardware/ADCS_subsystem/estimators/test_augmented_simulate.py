"""Conformance: augmented estimators run through simulate() on every backend.

The satellite and estimator are built from the public Python API and handed to
``simulate(backend=...)``, which is how users select the C++ and Rust backends.
Expected values come from the inputs and from closed-form Kalman algebra, not
from any backend's output. The only per-run value used is the first gyro
reading, which the t0 bias check feeds into that closed form as the
measurement.
"""

from typing import Any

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
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import StaticResidualDipoleModel
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("Python", "C", "Rust")
KINDS = (AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF)

TRUE_RATE = np.array([0.01, -0.005, 0.008])
TRUE_GYRO_BIAS = np.array([2e-4, -1e-4, 5e-5])
TRUE_DIPOLE = np.array([0.02, -0.01, 0.015])

RATE0 = np.array([0.0095, -0.0045, 0.0085])
GYRO_BIAS0 = np.array([-1e-4, 2e-4, 1e-4])
INERTIA0 = np.array([0.11, 0.09, 0.105, 1e-3, -2e-3, 1.5e-3])
DIPOLE0 = np.array([0.01, -0.02, 0.03])
TORQUE0 = np.array([1e-6, -2e-6, 3e-6])

P_ATT, P_RATE, P_BIAS = 1e-4, 1e-6, (5e-4) ** 2
GYRO_NOISE = 1e-8  # gyroscope noise covariance per axis
TF, DT, EVERY = 120.0, 0.1, 10


def _run(cls: Any, backend: str) -> dict[str, np.ndarray]:
    covariance = np.diag(
        [P_ATT] * 3 + [P_RATE] * 3 + [P_BIAS] * 3 + [1e-4] * 6 + [1e-2] * 3 + [1e-10] * 3
    )
    estimator = cls(
        IDENTITY, RATE0, covariance, 1e-12,
        sensor_bias_psd=1e-20,
        initial_sensor_bias=GYRO_BIAS0,
        estimate_inertia=True,
        initial_inertia=INERTIA0,
        inertia_psd=1e-14,
        estimate_residual_dipole=True,
        initial_residual_dipole=DIPOLE0,
        residual_dipole_psd=1e-14,
        estimate_external_torque=True,
        initial_external_torque=TORQUE0,
        external_torque_psd=1e-18,
    )
    sensors = [
        Gyroscope(
            np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * GYRO_NOISE,
            TRUE_GYRO_BIAS.copy(), estimate_bias=True,
        ),
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-14, np.zeros(3)),
        AutonomousStarTracker(
            np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3),
            fov_half_angle=0.3,
        ),
    ]
    satellite = Satellite(
        SatelliteGeometry(10.0, np.diag([0.1, 0.1, 0.1]), []),
        ADCSSubsystem(sensors=sensors, estimator=estimator, N=EVERY),
    )
    state = State(
        AttitudeState(IDENTITY, TRUE_RATE),
        OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 5_383.0, 5_383.0), 2_461_000.5
        ),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[StaticResidualDipoleModel(TRUE_DIPOLE)]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=DT), tf=TF, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        resultsformat=ResultsFormat(
            N=EVERY,
            gyroscope_reading=True,
            estimated_sensor_biases=True,
            estimated_inertia=True,
            estimated_residual_dipole=True,
            estimated_external_torque=True,
        ),
        seed=3,
    )
    return next(iter(result.satellites.values())).fields


@pytest.mark.parametrize("cls", KINDS, ids=[cls.__name__ for cls in KINDS])
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_augmented_estimator_simulate_starts_from_inputs_and_converges(
    backend: str, cls: Any
) -> None:
    fields = _run(cls, backend)
    bias = fields["estimated_sensor_biases"]
    inertia = fields["estimated_inertia"]
    dipole = fields["estimated_residual_dipole"]
    torque = fields["estimated_external_torque"]

    assert bias.shape == (int(TF / (DT * EVERY)) + 1, 3)
    for values in (bias, inertia, dipole, torque):
        assert np.all(np.isfinite(values))

    # Row 0 is the estimate after the t=0 correction (no prediction, dt=0).
    # P is block diagonal and no sensor measures inertia, dipole or torque
    # directly, so their Kalman gain is zero and they keep their inputs.
    np.testing.assert_allclose(inertia[0], INERTIA0, rtol=1e-9, atol=0)
    np.testing.assert_allclose(dipole[0], DIPOLE0, rtol=1e-9, atol=0)
    np.testing.assert_allclose(torque[0], TORQUE0, rtol=1e-9, atol=0)

    # The gyro measures rate + bias (identity mount): z = w + b + noise.
    # With diagonal, uncorrelated rate and bias priors, the scalar Kalman gain
    # on each bias axis is P_b / (P_w + P_b + R). The magnetometer and star
    # tracker only see attitude, which is uncorrelated with the bias at t=0.
    gain = P_BIAS / (P_RATE + P_BIAS + GYRO_NOISE)
    z0 = fields["gyroscope_reading"][0]
    expected_bias0 = GYRO_BIAS0 + gain * (z0 - RATE0 - GYRO_BIAS0)
    np.testing.assert_allclose(bias[0], expected_bias0, rtol=1e-8, atol=1e-12)

    # Toward the planted truth: over seeds 0-19, every backend and kind ended
    # at <= 3.1e-5 rad/s (mean 1.4e-5) after 120 s, from an initial 4.3e-4.
    initial_error = np.linalg.norm(GYRO_BIAS0 - TRUE_GYRO_BIAS)
    final_error = np.linalg.norm(bias[-1] - TRUE_GYRO_BIAS)
    assert final_error < 0.2 * initial_error
