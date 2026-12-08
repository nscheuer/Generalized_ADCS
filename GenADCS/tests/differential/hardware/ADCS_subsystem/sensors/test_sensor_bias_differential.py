"""Cross-backend differential tests for sensor bias models."""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from GenADCS import (
    AttitudeState,
    Bias,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    LinearDrift,
    OrbitalState,
    RandomWalkBias,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    ScaleFactorError,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import GNSS, Gyroscope

BACKENDS = ("python", "cpp", "rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)


def _models() -> list[Bias]:
    return [
        LinearDrift(2e-6, 1e-3),
        ScaleFactorError(0.01),
        RandomWalkBias(1e-5, 1e-3),
        Bias(
            [1e-3, 2e-3, 3e-3],
            1e-4,
            (-2.5e-3, 3.5e-3),
            drift_rate=[0.0, 1e-6, -2e-6],
            scale_factor_error=[0.01, 0.0, -0.02],
        ),
    ]


def _readings(backend: str) -> dict[str, np.ndarray]:
    sensors: list[object] = [
        Gyroscope(ZERO, IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-24, model)
        for model in _models()
    ]
    sensors.append(GNSS(np.eye(6) * 1e-24, Bias(5.0, 0.1, drift_rate=1e-2)))
    satellite = Satellite(
        geometry=SatelliteGeometry(
            mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]
        ),
        adcs=ADCSSubsystem(sensors=sensors, N=2),
    )
    state = State(
        attitude=AttitudeState(orientation=tuple(IDENTITY), rates=(0.01, -0.02, 0.03)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    names = ("gyroscope_reading", "gyroscope_clean", "gnss_reading", "gnss_clean")
    run = simulate(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=300.0, progress=False),
        backend=backend,
        seed=11,
        resultsformat=ResultsFormat(**{name: True for name in names}),
    ).satellites["sat_000"]
    return {name: np.asarray(run.fields[name], dtype=float) for name in names}


@pytest.mark.parametrize("backend", ("C", "Rust"))
def test_simulated_bias_histories_agree_with_python(backend: str) -> None:
    reference, other = _readings("Python"), _readings(backend)
    for sensor in ("gyroscope", "gnss"):
        ours = other[f"{sensor}_reading"] - other[f"{sensor}_clean"]
        theirs = reference[f"{sensor}_reading"] - reference[f"{sensor}_clean"]
        ticks = np.isfinite(theirs).all(axis=1)
        assert ticks.sum() == 301
        np.testing.assert_array_equal(np.isfinite(ours).all(axis=1), ticks)
        # Same Philox keys in every backend: the walks agree to rounding. The
        # 1e-12 measurement noise (keyed differently in C++) sets the floor.
        np.testing.assert_allclose(ours[ticks], theirs[ticks], rtol=1e-9, atol=1e-10)
    walk = reference["gyroscope_reading"][:, 6:9] - reference["gyroscope_clean"][:, 6:9]
    assert np.nanstd(walk, axis=0).min() > 1e-5  # the compared walk really moved


def test_sensor_classes_agree_on_biased_readings_and_bias_steps() -> None:
    rate = np.array([0.1, -0.2, 0.3])
    draw = np.array([0.5, -1.5, 3.0])
    results = []
    for backend in BACKENDS:
        sensors = import_module(
            f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors"
        )
        models = import_module(f"GenADCS.backends.{backend}.bias")
        model = models.Bias(
            [0.01, -0.02, 0.03],
            [1e-5, 2e-5, 3e-5],
            (-0.05, 0.030001),
            drift_rate=[1e-6, 0.0, -2e-6],
            scale_factor_error=[0.01, 0.0, -0.02],
        )
        gyro = sensors.Gyroscope(ZERO, IDENTITY, IDENTITY, 0.3, np.eye(3) * 1e-8, model)
        before = np.asarray(gyro.noiseless_biased_measurement(rate))
        gyro.advance_bias(4.0, draw)
        given = np.asarray(gyro.bias).copy()
        for _ in range(3):
            gyro.advance_bias(2.0)  # default stream: Philox (seed 0, own tick)
        results.append(
            (
                before,
                given,
                np.asarray(gyro.bias).copy(),
                np.asarray(gyro.noiseless_biased_measurement(rate)),
            )
        )
    for other in results[1:]:
        for ours, theirs in zip(other, results[0]):
            np.testing.assert_allclose(ours, theirs, rtol=1e-13, atol=1e-16)
    # The upper bound on the third axis is active after the first step.
    assert results[0][1][2] == 0.030001
