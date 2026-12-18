"""Conformance: ``fine_sensor_underweighting`` reaches the filter through simulate().

The satellite and estimator are built from the public Python API and handed to
``simulate(backend=...)``. The check is the attitude covariance after the first
fine Earth sensor update at t = 0. That covariance depends on the prior, the
geometry, the sensor noise and the switch, and only at the 1e-3 level
on the noisy reading, so it is compared with a small numpy unscented update
written here (no GenADCS estimator code).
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
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    FineEarthSensor,
    Gyroscope,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("Python", "C", "Rust")
KINDS = (AttitudeSequentialUKF, AttitudeSequentialSRUKF)

POSITION = (6_878_137.0, 0.0, 0.0)  # nadir is inertial -x
EARTH_MOUNT = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])  # boresight = body -x
SIGMA_ATTITUDE = 0.5  # rad, per axis
SIGMA_EARTH = 2e-3  # rad, per angle


def _exp(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    if angle < 1e-12:
        return np.eye(3) + k
    return np.eye(3) + np.sin(angle) / angle * k + (1.0 - np.cos(angle)) / angle**2 * k @ k


def _expected_attitude_covariance_trace(underweighting: bool) -> float:
    """Trace of the attitude covariance after one fine Earth update from the prior.

    Unscented transform on the three attitude error states (the rate states do
    not enter the angle model and are uncorrelated with the attitude at t = 0):
    this uses the sigma points of the 6-state filter, 12 weights of 1/12 and a
    zero-weight centre, of which only the six attitude points move the target.
    """
    w, x, y, z = EARTH_MOUNT
    mount = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    nadir = np.array([-1.0, 0.0, 0.0])

    def angles(error: np.ndarray) -> np.ndarray:
        s = mount @ (_exp(error) @ nadir)
        return np.array([np.arctan2(s[0], s[2]), np.arctan2(s[1], s[2])])

    p = np.eye(3) * SIGMA_ATTITUDE**2
    offsets = [np.sqrt(6.0) * SIGMA_ATTITUDE * sign * axis for sign in (1, -1) for axis in np.eye(3)]
    z0 = angles(np.zeros(3))
    dz = np.array([angles(o) for o in offsets]) - z0  # the mean stays at z0 by symmetry
    dx = np.array(offsets)
    p_zz = dz.T @ dz / 12.0  # the centre point and the six rate points have dz = 0
    p_xz = dx.T @ dz / 12.0
    r = np.eye(2) * SIGMA_EARTH**2
    if underweighting:
        # Cross terms of (1/2) tr(H_a P H_b P): second differences of the angles
        # half-way between sigma points, for each pair of attitude axes.
        for i in range(3):
            for j in range(i + 1, 3):
                diff = np.zeros(2)
                for si, sj in ((0.5, 0.5), (0.5, -0.5), (-0.5, 0.5), (-0.5, -0.5)):
                    diff += 4.0 * si * sj * (angles(si * offsets[i] + sj * offsets[j]) - z0)
                r = r + np.outer(diff, diff) / 36.0
    s = p_zz + r
    k = np.linalg.solve(s, p_xz.T).T
    return float(np.trace(p - k @ s @ k.T))


def _run(cls: Any, backend: str, underweighting: bool | None) -> dict[str, np.ndarray]:
    # The expected trace is computed for alpha = 1, beta = 2, kappa = 0.
    extra: dict[str, Any] = {"kappa": 0.0}
    if underweighting is not None:
        extra["fine_sensor_underweighting"] = underweighting
    estimator = cls(
        IDENTITY,
        np.zeros(3),
        np.diag([SIGMA_ATTITUDE**2] * 3 + [1e-8] * 3),
        1e-12,
        **extra,
    )
    sensors = [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-10, np.zeros(3)),
        FineEarthSensor(
            np.zeros(3), EARTH_MOUNT, IDENTITY, np.eye(2) * SIGMA_EARTH**2, np.zeros(2),
            np.deg2rad([60.0, 60.0]),
        ),
    ]
    satellite = Satellite(
        SatelliteGeometry(10.0, np.diag([0.1, 0.1, 0.1]), []),
        ADCSSubsystem(sensors=sensors, estimator=estimator),
    )
    state = State(
        AttitudeState(IDENTITY, np.zeros(3)),
        OrbitalState.from_cartesian(POSITION, (0.0, 7_612.6, 0.0), 2_461_000.5),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=1.0, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        resultsformat=ResultsFormat(
            fine_earth_sensor_reading=True,
            estimated_attitude_covariance=True,
        ),
        seed=11,
    )
    return next(iter(result.satellites.values())).fields


@pytest.mark.parametrize("underweighting", (None, True, False), ids=("default", "on", "off"))
@pytest.mark.parametrize("cls", KINDS, ids=[cls.__name__ for cls in KINDS])
@pytest.mark.parametrize("backend", BACKENDS, ids=("python", "cpp", "rust"))
def test_simulate_applies_the_estimator_fine_sensor_underweighting(
    backend: str, cls: Any, underweighting: bool | None
) -> None:
    fields = _run(cls, backend, underweighting)
    # The sensor saw the Earth near its boresight at t = 0.
    assert np.all(np.abs(fields["fine_earth_sensor_reading"][0]) < 0.02)
    trace = float(np.trace(fields["estimated_attitude_covariance"][0].reshape(3, 3)))
    # The default (None) is on.
    expected = _expected_attitude_covariance_trace(underweighting is not False)
    assert trace == pytest.approx(expected, rel=0.02)


def test_expected_traces_tell_the_switch_apart() -> None:
    off, on = (_expected_attitude_covariance_trace(flag) for flag in (False, True))
    assert off < 0.9 * on
