"""Conformance: an augmented MEKF estimates an injected constant external torque.

The truth simulation applies a ConstantTorqueModel and nothing else, so the
torque the filter should find is the injected value itself, not the output of
any backend. The filter only sees gyroscope, magnetometer and star-tracker
readings; it is never given the truth torque.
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
from GenADCS.backends.python.dynamics import ConstantTorqueModel
from GenADCS.backends.python.hardware.ADCS_subsystem import AugmentedAttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
TRUE_TORQUE = np.array([1e-6, -1e-6, 5e-7])  # N m
INERTIA = np.diag([0.05, 0.06, 0.04])  # kg m^2, about a 3U CubeSat
TF, DT, EVERY = 600.0, 0.1, 10


def run_external_torque_estimation(backend: str) -> dict[str, Any]:
    """Run the filter and return the times, errors and 1-sigma bounds."""
    covariance = np.diag([1e-4] * 3 + [1e-6] * 3 + [1e-10] * 3)
    estimator = AugmentedAttitudeMEKF(
        IDENTITY,
        np.array([0.01, -0.005, 0.008]),
        covariance,
        1e-12,
        estimate_external_torque=True,
        initial_external_torque=np.zeros(3),
        external_torque_psd=1e-20,
    )
    sensors = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, np.zeros(3)),
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-14, np.zeros(3)),
        AutonomousStarTracker(
            np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3),
            fov_half_angle=0.3,
        ),
    ]
    satellite = Satellite(
        SatelliteGeometry(4.0, INERTIA, []),
        ADCSSubsystem(sensors=sensors, estimator=estimator, N=EVERY),
    )
    state = State(
        AttitudeState(IDENTITY, np.array([0.01, -0.005, 0.008])),
        OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 5_383.0, 5_383.0), 2_461_000.5
        ),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[ConstantTorqueModel(TRUE_TORQUE)]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=DT), tf=TF, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        resultsformat=ResultsFormat(
            N=EVERY, estimated_external_torque=True, estimated_covariance=True,
            disturbance_torque=True,
        ),
        seed=7,
    )
    sat = next(iter(result.satellites.values()))
    estimate = np.asarray(sat.fields["estimated_external_torque"])
    cov = np.asarray(sat.fields["estimated_covariance"]).reshape(len(sat.times_s), 9, 9)
    sigma = np.sqrt(np.diagonal(cov[:, 6:9, 6:9], axis1=1, axis2=2))
    np.testing.assert_array_equal(sat.fields["disturbance_torque"][-1], TRUE_TORQUE)
    return {"t": sat.times_s, "error": estimate - TRUE_TORQUE, "sigma": sigma}


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_augmented_mekf_finds_the_injected_constant_torque(backend: str) -> None:
    out = run_external_torque_estimation(backend)
    relative = np.linalg.norm(out["error"], axis=1) / np.linalg.norm(TRUE_TORQUE)
    settled = np.flatnonzero(relative > 0.1)
    time_to_10pct = out["t"][settled[-1] + 1] if settled.size else out["t"][0]
    print(f"{backend}: 10% after {time_to_10pct:.0f} s, final error {relative[-1]:.2%}, "
          f"final 1-sigma {out['sigma'][-1]}")
    # The filter starts at zero torque, 100% error, and must settle well
    # inside the run and stay consistent with its own covariance.
    assert relative[0] > 0.9
    assert time_to_10pct < 0.5 * TF
    assert relative[-1] < 0.05
    assert np.all(np.abs(out["error"][-1]) < 3.0 * out["sigma"][-1])
