"""Physical measurements and independent recording clocks through simulate()."""

from pathlib import Path

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SimulationResult,
    State,
    simulate,
)
from GenADCS.backends.python.dynamics import BodyFixedForceModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Accelerometer,
    AutonomousStarTracker,
    Gyroscope,
)

BACKENDS = ("Python", "C", "Rust")
EPOCH = 2_461_000.5
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
# A +90 degree rotation about Z takes body +X to sensor +Y.
MOUNT = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2.0)
RATE = np.array([0.02, -0.01, 0.03])
SIGMA = np.array([0.001, 0.003, 0.002])
CORRELATION = np.array([[1, 0.6, -0.3], [0.6, 1, 0.1], [-0.3, 0.1, 1]])
COVARIANCE = np.outer(SIGMA, SIGMA) * CORRELATION


def _state() -> State:
    return State(
        AttitudeState(IDENTITY.copy(), RATE.copy()),
        OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], EPOCH),
    )


def _gyro_run(
    backend: str,
    *,
    samples: int,
    adaptive: bool = False,
    stride: int = 1,
    seed: int = 101,
) -> SimulationResult:
    gyro = Gyroscope(np.zeros(3), MOUNT, IDENTITY, 1.0, COVARIANCE, np.zeros(3))
    sat = Satellite(
        SatelliteGeometry(4.0, np.eye(3)), adcs=ADCSSubsystem(N=2, sensors=[gyro])
    )
    propagator = (
        CoupledDOP853Propagator(0.125) if adaptive else CoupledRK4Propagator(0.125)
    )
    return simulate(
        sat,
        Environment(),
        DynamicsConfig(),
        _state(),
        CoupledSolver(propagator, tf=(samples - 1) * 0.25, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(
            N=stride,
            gyroscope_clean=True,
            gyroscope_reading=True,
            satellite_position=True,
        ),
        seed=seed,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_gyro_noise_recovers_full_covariance(backend: str) -> None:
    """Exercise unequal standard deviations and nonzero cross-axis correlations."""
    n = 4096
    sat = _gyro_run(backend, samples=n, stride=2).satellites["sat_000"]
    # A torque-free spherical spacecraft has constant body rate. The sensor
    # frame is rotated +90 degrees, so the clean readings are (-wy, wx, wz).
    truth = np.tile([-RATE[1], RATE[0], RATE[2]], (n, 1))
    np.testing.assert_allclose(sat.gyroscope_clean, truth, rtol=0, atol=1e-12)
    noise = (sat.gyroscope_reading - truth) / SIGMA
    # For joint Gaussian draws with unit marginal variance, the standard
    # error of covariance ij is sqrt((1 + rho_ij^2) / (n - 1)).
    np.testing.assert_allclose(noise.mean(axis=0), 0, atol=5 / np.sqrt(n))
    stderr = np.sqrt((1 + CORRELATION**2) / (n - 1))
    z = (np.cov(noise, rowvar=False) - CORRELATION) / stderr
    np.testing.assert_allclose(z, 0, atol=5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_dop853_output_stride_preserves_draws_and_missing_ticks(backend: str) -> None:
    full = _gyro_run(backend, samples=19, adaptive=True).satellites["sat_000"]
    sparse = _gyro_run(backend, samples=19, adaptive=True, stride=3).satellites[
        "sat_000"
    ]
    changed = _gyro_run(
        backend, samples=19, adaptive=True, stride=3, seed=102
    ).satellites["sat_000"]
    # Odd recorded rows are between ADCS ticks at both strides.
    np.testing.assert_array_equal(sparse.times_s, np.arange(13) * 0.375)
    for rows in (full, sparse, changed):
        assert np.isnan(rows.gyroscope_reading[1::2]).all()
        assert np.isfinite(rows.gyroscope_reading[::2]).all()
    np.testing.assert_allclose(
        full.gyroscope_reading[::3],
        sparse.gyroscope_reading,
        rtol=0,
        atol=1e-13,
        equal_nan=True,
    )
    assert not np.array_equal(
        sparse.gyroscope_reading[::2], changed.gyroscope_reading[::2]
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_accelerometer_sees_body_force_without_gravity(backend: str) -> None:
    sensor = Accelerometer(
        np.zeros(3), MOUNT, IDENTITY, 1.0, 1e-12 * np.eye(3), np.zeros(3)
    )
    sat = Satellite(
        SatelliteGeometry(4.0, np.eye(3)), adcs=ADCSSubsystem(N=1, sensors=[sensor])
    )
    result = simulate(
        sat,
        Environment(),
        DynamicsConfig(forces=[BodyFixedForceModel([0.4, -0.2, 0.1])]),
        _state(),
        CoupledSolver(CoupledRK4Propagator(0.25), tf=2.0, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(accelerometer_clean=True),
    )
    # The spacecraft rotates, but a force fixed in the body gives the same
    # mounted reading at each tick. Divide by 4 kg and rotate +90 degrees.
    np.testing.assert_allclose(
        result.satellites["sat_000"].accelerometer_clean,
        np.tile([0.05, 0.1, 0.025], (9, 1)),
        rtol=0,
        atol=1e-13,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_save_load_preserves_numeric_samples(backend: str, tmp_path: Path) -> None:
    result = _gyro_run(backend, samples=7, stride=3)
    loaded = SimulationResult.load(result.save(tmp_path / "sensors.h5"))
    assert loaded.backend == result.backend
    assert loaded.epoch_jd == EPOCH
    assert loaded.N == 3
    assert set(loaded.satellites) == {"sat_000"}
    sat = loaded.satellites["sat_000"]
    np.testing.assert_array_equal(sat.times_s, np.arange(5) * 0.375)
    np.testing.assert_array_equal(sat.satellite_position[0], [7e6, 0, 0])
    assert np.isnan(sat.gyroscope_reading[1::2]).all()
    assert np.isfinite(sat.gyroscope_reading[::2]).all()
    assert sat.magnetometer_reading is None
    original = result.satellites["sat_000"]
    assert sat.fields.keys() == original.fields.keys()
    for name, values in original.fields.items():
        np.testing.assert_array_equal(sat.fields[name], values, err_msg=name)


@pytest.mark.parametrize("backend", BACKENDS)
def test_tracker_and_accelerometer_keep_separate_widths_and_inputs(backend: str) -> None:
    """Both kinds used the other instrument's numeric ID in the C++ variant."""
    imu = Accelerometer(np.zeros(3), MOUNT, IDENTITY, 1.0, 1e-12 * np.eye(3), np.zeros(3))
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-10 * np.eye(3), np.zeros(3), 0.01
    )
    sat = Satellite(
        SatelliteGeometry(4.0, np.eye(3)), adcs=ADCSSubsystem(N=1, sensors=[imu, tracker])
    )
    result = simulate(
        sat,
        Environment(ephemeris=DE421()),
        DynamicsConfig(forces=[BodyFixedForceModel([0.4, -0.2, 0.1])]),
        _state(),
        CoupledSolver(CoupledRK4Propagator(0.25), tf=0.5, progress=False),
        backend=backend,
        resultsformat=ResultsFormat(accelerometer_clean=True, autonomous_star_tracker_clean=True),
    ).satellites["sat_000"]
    assert result.autonomous_star_tracker_clean is not None
    assert result.accelerometer_clean is not None
    assert result.autonomous_star_tracker_clean.shape == (3, 4)
    np.testing.assert_allclose(
        result.accelerometer_clean, np.tile([0.05, 0.1, 0.025], (3, 1)), atol=1e-13, rtol=0
    )
