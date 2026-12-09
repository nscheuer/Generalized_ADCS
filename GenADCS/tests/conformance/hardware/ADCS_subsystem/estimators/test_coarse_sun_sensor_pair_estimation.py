"""Conformance: attitude filters converge with coarse Sun sensor pairs on every backend.

Setup after GenADCS 0.2.2's Clydespace 3U array: three pairs on the body axes
with gain 0.3 and noise std 0.3e-3 (0.2.2's ``sun_eff`` and ``1e-3 * sun_eff``),
plus a gyroscope and a magnetometer. The satellite spins at 3 mrad/s about its
principal z axis in a sunlit LEO, and each filter starts 20 deg off. One pair
carries a 0.03 bias, which the augmented MEKF, UKF and SRUKF estimate.

The reference is the simulated truth: the attitude error and its normalised
estimation error squared (NEES) are worked here with NumPy from the recorded
truth and estimate. A consistent filter keeps the 3-dof attitude NEES inside
the per-sample 95 % chi-square band most of the time.
"""

from typing import Any

import numpy as np
import pytest

import GenADCS
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeMEKF,
    AttitudeSequentialUKF,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensorPair,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.shared.backend_names import BACKENDS

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
JD = 2461000.5
# Approximate GCRF Sun direction at JD (DE421), used only to place the orbit
# on the day side for the whole run.
SUN_DIRECTION_APPROX = np.array([-0.5215, -0.7829, -0.3394])
SUN_DIRECTION_APPROX /= np.linalg.norm(SUN_DIRECTION_APPROX)
RADIUS = 6_878_137.0
RATE = np.array([0.0, 0.0, 3e-3])  # about the principal z axis: constant
TRUE_BIAS = 0.03
TF = 600.0
# Two-sided 95 % band of a chi-square variable with 3 degrees of freedom.
CHI2_3_LOW, CHI2_3_HIGH = 0.2158, 9.3484

_TILT = np.deg2rad(20.0)
_TILT_AXIS = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
_START = np.r_[np.cos(_TILT / 2.0), np.sin(_TILT / 2.0) * _TILT_AXIS]
_P6 = np.diag([_TILT**2] * 3 + [1e-6] * 3)


def _augmented(cls: Any) -> Any:
    """Attitude, rate and one estimated pair bias (0.05 prior std)."""
    return cls(
        _START,
        RATE.copy(),
        np.diag([_TILT**2] * 3 + [1e-6] * 3 + [0.05**2]),
        1e-12,
        sensor_bias_psd=1e-14,
        initial_sensor_bias=np.zeros(1),
    )


FILTERS = {
    "MEKF": lambda: AttitudeMEKF(_START, RATE.copy(), _P6, 1e-12),
    "SequentialUKF": lambda: AttitudeSequentialUKF(_START, RATE.copy(), _P6, 1e-12),
    "AugmentedMEKF": lambda: _augmented(AugmentedAttitudeMEKF),
    "AugmentedUKF": lambda: _augmented(AugmentedAttitudeUKF),
    "AugmentedSRUKF": lambda: _augmented(AugmentedAttitudeSRUKF),
}


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ]
    )


def _error_vector(truth: np.ndarray, estimate: np.ndarray) -> np.ndarray:
    """Rotation vector e with q_true = Exp(e) * q_estimate."""
    d = _qmul(truth, estimate * np.array([1.0, -1.0, -1.0, -1.0]))
    if d[0] < 0.0:
        d = -d
    s = np.linalg.norm(d[1:])
    return np.zeros(3) if s == 0.0 else 2.0 * np.arctan2(s, d[0]) * d[1:] / s


def _run(backend: str, name: str) -> dict[str, Any]:
    env = GenADCS.Environment(
        planetary_body=GenADCS.Earth(), ephemeris=GenADCS.DE421(), magnetic_field=GenADCS.IGRF14()
    )
    speed = float(np.sqrt(env.planetary_body.gravitational_parameter / RADIUS))
    velocity = np.cross(SUN_DIRECTION_APPROX, [0.0, 0.0, 1.0])
    velocity *= speed / np.linalg.norm(velocity)
    sensors: list[Any] = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-9 * np.eye(3), np.zeros(3)),
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1e-3, 1e-14 * np.eye(3), np.zeros(3)),
    ]
    sensors += [
        CoarseSunSensorPair(
            np.zeros(3), IDENTITY, IDENTITY, axis, 0.3, (3e-4) ** 2,
            TRUE_BIAS if k == 0 else 0.0,
            estimate_bias=(k == 0 and name.startswith("Augmented")),
        )
        for k, axis in enumerate(np.eye(3))
    ]
    sat = GenADCS.Satellite(
        GenADCS.SatelliteGeometry(4.0, np.diag([0.0333, 0.0333, 0.00667])),
        adcs=GenADCS.ADCSSubsystem(N=1, sensors=sensors, estimator=FILTERS[name]()),
    )
    state = GenADCS.State(
        GenADCS.AttitudeState(list(IDENTITY), list(RATE)),
        GenADCS.OrbitalState.from_cartesian(list(RADIUS * SUN_DIRECTION_APPROX), list(velocity), JD),
    )
    fmt = GenADCS.ResultsFormat(
        satellite_attitude=True,
        estimated_attitude=True,
        estimated_attitude_covariance=True,
        eclipse_state=True,
        estimated_sensor_biases=name.startswith("Augmented"),
    )
    result = GenADCS.simulate(
        sat,
        env,
        GenADCS.DynamicsConfig(forces=[], torques=[]),
        state,
        GenADCS.CoupledSolver(GenADCS.CoupledRK4Propagator(1.0), tf=TF, progress=False),
        backend=backend,
        resultsformat=fmt,
        seed=7,
    )
    return result.satellites["sat_000"].fields


@pytest.mark.parametrize("name", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_filters_converge_and_stay_consistent(backend: str, name: str) -> None:
    fields = _run(backend, name)
    assert np.all(np.asarray(fields["eclipse_state"]) > 0.0)
    truth = np.asarray(fields["satellite_attitude"])
    estimate = np.asarray(fields["estimated_attitude"])
    covariance = np.asarray(fields["estimated_attitude_covariance"]).reshape(-1, 3, 3)
    errors = np.array([_error_vector(t, e) for t, e in zip(truth, estimate)])
    angle_deg = np.rad2deg(np.linalg.norm(errors, axis=1))
    # The first row is already corrected by the t = 0 readings (from 20 deg).
    half = len(errors) // 2
    nees = np.array([e @ np.linalg.solve(p, e) for e, p in zip(errors[half:], covariance[half:])])
    # From 20 deg to a few hundredths of a degree (the pair noise is 1 mrad).
    assert angle_deg[-1] < 0.06, f"final error {angle_deg[-1]:.4f} deg"
    assert np.sqrt(np.mean(angle_deg[half:] ** 2)) < 0.04
    inside = np.mean((nees > CHI2_3_LOW) & (nees < CHI2_3_HIGH))
    assert inside > 0.85, f"{inside:.2f} of NEES samples inside the 95 % band"
    assert 1.0 < nees.mean() < 5.0, f"mean NEES {nees.mean():.2f} (3 dof)"
    if name.startswith("Augmented"):
        bias = np.asarray(fields["estimated_sensor_biases"])[-1, 0]
        assert bias == pytest.approx(TRUE_BIAS, abs=1e-3)
