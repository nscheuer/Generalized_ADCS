"""Coarse Sun sensor pair conformance: every backend reads k (a . s), signed.

The pair is GenADCS 0.2.2's ``SunPair``: two opposed photodiodes along one axis
give one reading, ``k_plus (a . s)`` when the +axis side is lit and
``k_minus (a . s)`` otherwise, plus bias and noise, with no clipping. Expected
values are worked by hand or with NumPy from the recorded Sun vector and the
simulated truth attitude, never taken from a backend. Rotations of 180 degrees
have the matrix ``2 a a^T - I`` in either quaternion convention.
"""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import GenADCS
from GenADCS.backends.python.bias import Bias
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensorPair as PythonPair,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.shared.backend_names import BACKENDS
from GenADCS.backends.shared.viewer.fov import sensor_fov
from GenADCS.backends.shared.viewer.from_results import _compute_sensor_active

AU = 1.495978707e11  # IAU 2012 Resolution B2, metres
HALF = np.sqrt(0.5)
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
TURN_Z = np.array([HALF, 0.0, 0.0, HALF])  # maps x to y: sensor x is body -y
TURN_XY = np.array([0.0, HALF, HALF, 0.0])  # 180 deg about (1, 1, 0)
TURN_XY_MATRIX = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
GAINS = (0.3, 0.2)


def _pair(adcs_api: Any, *, bias: Any = 0.0, variance: float = 1e-4, mis=IDENTITY) -> Any:
    return import_module(f"{adcs_api.__name__}.sensors").CoarseSunSensorPair(
        np.zeros(3),
        IDENTITY.copy(),
        np.asarray(mis, dtype=float),
        np.array([1.0, 0.0, 0.0]),
        np.array(GAINS),
        variance,
        bias,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("orientation", np.zeros(4)),
        ("misalignment", np.zeros(4)),
        ("orientation", np.array([np.inf, 0.0, 0.0, 0.0])),
        ("misalignment", np.array([np.nan, 0.0, 0.0, 0.0])),
        ("axis", np.zeros(3)),
        ("axis", np.array([np.nan, 0.0, 0.0])),
        ("axis", np.array([np.inf, 0.0, 0.0])),
        ("sensitivity", (np.inf, 0.2)),
        ("sensitivity", (0.3, np.nan)),
        ("noise_variance", np.nan),
        ("noise_variance", np.inf),
    ],
)
def test_pair_rejects_invalid_configuration(adcs_api: Any, field: str, value: Any) -> None:
    sensors = import_module(f"{adcs_api.__name__}.sensors")
    config = {
        "position": np.zeros(3),
        "orientation": IDENTITY,
        "misalignment": IDENTITY,
        "axis": np.array([1.0, 0.0, 0.0]),
        "sensitivity": GAINS,
        "noise_variance": 1e-4,
        "bias": 0.0,
    }
    config[field] = value
    with pytest.raises(ValueError):
        sensors.CoarseSunSensorPair(**config)


HAND_TABLE = [
    ((1.0, 0.0, 0.0), 0.3),
    ((-1.0, 0.0, 0.0), -0.2),
    ((0.0, 1.0, 0.0), 0.0),
    ((0.5, np.sqrt(0.75), 0.0), 0.15),
    ((-0.5, np.sqrt(0.75), 0.0), -0.1),
]


def test_hand_table(adcs_api: Any) -> None:
    pair = _pair(adcs_api)
    for sun, expected in HAND_TABLE:
        assert pair.noiseless_biasfree_measurement(
            AU * np.array(sun), IDENTITY
        ) == pytest.approx(expected, abs=1e-12)
    # Attitude and misalignment move the axis: inertial -y is body +x under
    # TURN_Z, and a TURN_Z misalignment makes the sensor x axis body -y.
    assert pair.noiseless_biasfree_measurement(
        np.array([0.0, -1.0, 0.0]), TURN_Z
    ) == pytest.approx(0.3, abs=1e-12)
    misaligned = _pair(adcs_api, mis=TURN_Z)
    assert misaligned.noiseless_biasfree_measurement(
        np.array([0.0, 1.0, 0.0]), IDENTITY
    ) == pytest.approx(-0.2, abs=1e-12)
    np.testing.assert_allclose(pair.sensitivity, GAINS)


def test_bias_and_scale_factor_are_not_clipped(adcs_api: Any) -> None:
    pair = _pair(adcs_api, bias=0.01)
    assert pair.noiseless_biased_measurement(
        np.array([-1.0, 0.0, 0.0]), IDENTITY
    ) == pytest.approx(-0.19, abs=1e-12)
    scaled = _pair(adcs_api, bias=Bias([0.01], [0.0], scale_factor_error=[0.1]))
    assert scaled.noiseless_biased_measurement(
        np.array([0.5, np.sqrt(0.75), 0.0]), IDENTITY
    ) == pytest.approx(1.1 * 0.15 + 0.01, abs=1e-12)


def test_jacobian_and_information_closed_form(adcs_api: Any) -> None:
    pair = _pair(adcs_api)
    lit, dark = np.array([0.6, 0.0, 0.8]), np.array([-0.6, 0.0, 0.8])
    # -k a^T [s x] at zero error with a = x: (0, 0.8 k, 0).
    np.testing.assert_allclose(
        pair.jacobian_relative_angle_vector(lit, IDENTITY, np.zeros(3)),
        [0.0, 0.24, 0.0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        pair.jacobian_relative_angle_vector(dark, IDENTITY, np.zeros(3)),
        [0.0, 0.16, 0.0],
        atol=1e-12,
    )
    information = np.asarray(pair.fisher_information_matrix(lit, IDENTITY))
    assert information[1, 1] == pytest.approx(0.09 / 1e-4 * 0.64)
    assert not pair.availability(lit, IDENTITY, sun_visible=False)


def test_noise_statistics_at_the_perpendicular(adcs_api: Any) -> None:
    """Zero-mean noise of std sigma, about half negative: nothing clips it."""
    sigma, n = 0.05, 20000
    pair = _pair(adcs_api, variance=sigma**2)
    if hasattr(pair, "seed"):
        pair.seed = 3
    sun = np.array([0.0, 1.0, 0.0])
    values = np.array([pair.noisy_biased_measurement(sun, IDENTITY) for _ in range(n)])
    assert abs(values.mean()) < 5.0 * sigma / np.sqrt(n)
    assert values.std() == pytest.approx(sigma, rel=0.03)
    assert abs(np.mean(values < 0.0) - 0.5) < 5.0 * 0.5 / np.sqrt(n)


def test_bias_random_walk_variance(adcs_api: Any) -> None:
    """After K steps of dt the random-walk bias has variance sigma_b^2 K dt."""
    sigma_b, dt, steps, runs = 1e-3, 2.0, 5, 3000
    rng = np.random.default_rng(5)
    finals = np.empty(runs)
    for r in range(runs):
        pair = _pair(adcs_api, bias=Bias([0.0], [sigma_b]))
        for _ in range(steps):
            pair.advance_bias(dt, rng.standard_normal(1))
        finals[r] = pair.bias
    expected = sigma_b**2 * steps * dt
    # Sample variance of `runs` normals: relative standard error sqrt(2 / runs).
    assert finals.var() == pytest.approx(expected, rel=5.0 * np.sqrt(2.0 / runs))


# simulate(): readings against the recorded Sun vector, worked with NumPy.
JD = 2461000.5
# Approximate GCRF Sun direction at JD (DE421), used only to place the orbit.
SUN_DIRECTION_APPROX = np.array([-0.5215, -0.7829, -0.3394])
SUN_DIRECTION_APPROX /= np.linalg.norm(SUN_DIRECTION_APPROX)
RADIUS = 6_878_137.0


def _simulate(
    backend: str,
    position: np.ndarray,
    sensors: list[Any],
    attitude: np.ndarray,
    fmt: Any,
    *,
    estimator: Any = None,
    tf: float = 2.0,
) -> Any:
    env = GenADCS.Environment(planetary_body=GenADCS.Earth(), ephemeris=GenADCS.DE421())
    speed = float(np.sqrt(env.planetary_body.gravitational_parameter / RADIUS))
    velocity = np.cross(SUN_DIRECTION_APPROX, [0.0, 0.0, 1.0])
    velocity *= speed / np.linalg.norm(velocity)
    sat = GenADCS.Satellite(
        GenADCS.SatelliteGeometry(4.0, np.diag([0.0333, 0.0333, 0.00667])),
        adcs=GenADCS.ADCSSubsystem(N=1, sensors=sensors, estimator=estimator),
    )
    state = GenADCS.State(
        GenADCS.AttitudeState(list(attitude), [0.0, 0.0, 0.0]),
        GenADCS.OrbitalState.from_cartesian(list(position), list(velocity), JD),
    )
    solver = GenADCS.CoupledSolver(GenADCS.CoupledRK4Propagator(1.0), tf=tf, progress=False)
    result = GenADCS.simulate(
        sat,
        env,
        GenADCS.DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        backend=backend,
        resultsformat=fmt,
        seed=7,
    )
    return result.satellites["sat_000"].fields


def _body_axes_pairs(variance: float = 1e-12) -> list[Any]:
    return [
        PythonPair(np.zeros(3), IDENTITY, IDENTITY, axis, GAINS, variance, 0.0)
        for axis in np.eye(3)
    ]


FORMAT = GenADCS.ResultsFormat(
    relative_sun_vector=True,
    eclipse_state=True,
    coarse_sun_sensor_pair_clean=True,
    coarse_sun_sensor_pair_reading=True,
)


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_readings_are_signed_cosines(backend: str) -> None:
    fields = _simulate(backend, RADIUS * SUN_DIRECTION_APPROX, _body_axes_pairs(), TURN_XY, FORMAT)
    assert np.all(np.asarray(fields["eclipse_state"]) > 0.0)
    sun = np.asarray(fields["relative_sun_vector"])
    projection = (TURN_XY_MATRIX @ (sun / np.linalg.norm(sun, axis=1, keepdims=True)).T).T
    expected = np.where(projection > 0.0, GAINS[0], GAINS[1]) * projection
    # Both hemispheres appear: some axes read negative.
    assert np.any(expected < -0.05) and np.any(expected > 0.05)
    np.testing.assert_allclose(np.asarray(fields["coarse_sun_sensor_pair_clean"]), expected, atol=1e-9)
    np.testing.assert_allclose(np.asarray(fields["coarse_sun_sensor_pair_reading"]), expected, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_readings_are_missing_in_eclipse(backend: str) -> None:
    fields = _simulate(backend, -RADIUS * SUN_DIRECTION_APPROX, _body_axes_pairs(), TURN_XY, FORMAT)
    assert np.all(np.asarray(fields["eclipse_state"]) == 0.0)
    assert np.all(np.isnan(np.asarray(fields["coarse_sun_sensor_pair_clean"])))
    assert np.all(np.isnan(np.asarray(fields["coarse_sun_sensor_pair_reading"])))


@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_noise_at_the_perpendicular_is_unclipped(backend: str) -> None:
    """The sampled noise is signed: a CoarseSunSensor would clip half of it to 0."""
    sigma = 1e-2
    axis = np.cross(SUN_DIRECTION_APPROX, [0.0, 0.0, 1.0])
    axis /= np.linalg.norm(axis)
    sensors = [PythonPair(np.zeros(3), IDENTITY, IDENTITY, axis, GAINS, sigma**2, 0.0)]
    fields = _simulate(backend, RADIUS * SUN_DIRECTION_APPROX, sensors, IDENTITY, FORMAT, tf=400.0)
    clean = np.asarray(fields["coarse_sun_sensor_pair_clean"])[:, 0]
    noise = np.asarray(fields["coarse_sun_sensor_pair_reading"])[:, 0] - clean
    assert np.all(np.abs(clean) < 1e-3)  # the Sun stays perpendicular
    n = noise.size
    assert n >= 400
    assert abs(noise.mean()) < 5.0 * sigma / np.sqrt(n)
    assert noise.std() == pytest.approx(sigma, rel=0.15)
    readings = np.asarray(fields["coarse_sun_sensor_pair_reading"])[:, 0]
    assert abs(np.mean(readings < 0.0) - 0.5) < 5.0 * 0.5 / np.sqrt(n)


# simulate(): each filter must use the pairs to correct its attitude. The truth
# is inertially fixed at identity; the estimate starts 5 deg off about an axis
# perpendicular to the Sun line, which a gyro cannot see but the pairs can.
_START_AXIS = np.cross(SUN_DIRECTION_APPROX, [0.0, 0.0, 1.0])
_START_AXIS /= np.linalg.norm(_START_AXIS)
_START = np.r_[np.cos(np.deg2rad(2.5)), np.sin(np.deg2rad(2.5)) * _START_AXIS]
_P6 = np.diag([np.deg2rad(10.0) ** 2] * 3 + [1e-6] * 3)
_P7 = np.diag([np.deg2rad(5.0) ** 2] * 4 + [1e-6] * 3)
FILTERS = {
    "MEKF": lambda: AttitudeMEKF(_START, np.zeros(3), _P6, 1e-12),
    "EKF": lambda: AttitudeEKF(_START, np.zeros(3), _P7, 1e-12),
    "SequentialUKF": lambda: AttitudeSequentialUKF(_START, np.zeros(3), _P6, 1e-12),
    "BatchedUKF": lambda: AttitudeBatchedUKF(_START, np.zeros(3), _P6, 1e-12),
    "SequentialSRUKF": lambda: AttitudeSequentialSRUKF(_START, np.zeros(3), _P6, 1e-12),
}


def _sun_in_body(q: np.ndarray) -> np.ndarray:
    # R(q)^T s for a scalar-first unit q; the truth stays at identity, so the
    # angle between truth and estimate does not depend on the convention.
    w, v = q[0], q[1:]
    s = SUN_DIRECTION_APPROX
    return s - 2.0 * w * np.cross(v, s) + 2.0 * np.cross(v, np.cross(v, s))


@pytest.mark.parametrize("name", FILTERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_simulate_filters_use_coarse_sun_sensor_pairs(backend: str, name: str) -> None:
    sensors = [Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-10 * np.eye(3), np.zeros(3))]
    sensors += _body_axes_pairs(variance=1e-6)
    fmt = GenADCS.ResultsFormat(satellite_attitude=True, estimated_attitude=True)
    fields = _simulate(
        backend,
        RADIUS * SUN_DIRECTION_APPROX,
        sensors,
        IDENTITY,
        fmt,
        estimator=FILTERS[name](),
        tf=20.0,
    )
    truth = np.asarray(fields["satellite_attitude"])
    estimate = np.asarray(fields["estimated_attitude"])
    errors = [
        np.rad2deg(np.arccos(np.clip(_sun_in_body(t) @ _sun_in_body(e), -1.0, 1.0)))
        for t, e in zip(truth, estimate)
    ]
    assert np.allclose(truth, IDENTITY, atol=1e-6)
    assert errors[-1] < 0.5, f"Sun-direction error {errors[-1]:.3f} deg (start 5 deg)"


def test_viewer_pair_fov_and_activity(adcs_api: Any) -> None:
    """The viewer draws the pair over both hemispheres; it is inactive only in eclipse."""
    sensors = import_module(f"{adcs_api.__name__}.sensors")
    # Sensor frame rotated 90 deg about body z: sensor +x is body +/-y.
    quarter_z = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    pair = sensors.CoarseSunSensorPair(
        np.zeros(3), quarter_z, IDENTITY, np.array([2.0, 0.0, 0.0]), GAINS, 1e-6, 0.0
    )
    fov = sensor_fov(pair)
    assert fov is not None
    assert fov.bidirectional is True
    assert fov.fov_half_rad == pytest.approx(np.pi / 2)
    # Hand reference: a 90 deg turn about z takes sensor +x to body +/-y; the
    # pair's boresight must match the CSS normal mapping for the same mounting.
    css = sensors.CoarseSunSensor(
        np.zeros(3), quarter_z, IDENTITY, np.array([1.0, 0.0, 0.0]), 1.0, 1.0, 1e-6, 0.0, np.pi / 3
    )
    assert np.allclose(np.abs(fov.boresight_body), [0.0, 1.0, 0.0], atol=1e-12)
    assert np.allclose(fov.boresight_body, sensor_fov(css).boresight_body, atol=1e-12)

    sat = SimpleNamespace(adcs=SimpleNamespace(sensors=[pair]))
    # Sun along -body y (the back hemisphere), then the same Sun in eclipse.
    active = _compute_sensor_active(
        sat,
        r_sc_km=np.zeros((2, 3)),
        r_sun_km=np.array([[0.0, -1.5e8, 0.0], [0.0, -1.5e8, 0.0]]),
        q_gcrs_body=np.tile(IDENTITY, (2, 1)),
        shadow=np.array([1.0, 0.0]),
    )
    assert active is not None
    assert active[:, 0].tolist() == [1.0, 0.0]
