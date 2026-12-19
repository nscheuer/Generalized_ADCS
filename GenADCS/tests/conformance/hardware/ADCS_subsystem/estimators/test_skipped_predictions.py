"""Count valid bearings outside the filter's field of view, excluding missing readings."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    DE421,
    ADCSSubsystem,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeState,
    AugmentedAttitudeMEKF,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    FineEarthSensor,
    FineSunSensor,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("cls", (AttitudeEKF, AttitudeMEKF, AugmentedAttitudeMEKF))
@pytest.mark.parametrize("case", ("skipped", "unrecorded", "accepted", "missing"))
def test_fine_sensor_prediction_skips(backend: str, cls: Any, case: str) -> None:
    # Near the March equinox the Sun is close to +X. From +X, Earth lies along -X.
    # A 0.3 rad rotation moves both bearings outside the 0.1 rad half-angles.
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    tilted = np.array([np.cos(0.15), 0.0, np.sin(0.15), 0.0])
    skipped = case in ("skipped", "unrecorded")
    truth = tilted if case == "missing" else identity
    guess = tilted if skipped else identity
    earth = np.array([1.0, 0.0, 1.0, 0.0]) / np.sqrt(2.0)
    sun = np.array([1.0, 0.0, -1.0, 0.0]) / np.sqrt(2.0)
    noise = np.eye(2) * 1e-6
    fov = np.array([0.1, 0.1])
    adcs = ADCSSubsystem(
        sensors=[
            FineEarthSensor(np.zeros(3), earth, identity, noise, np.zeros(2), fov),
            FineSunSensor(np.zeros(3), sun, identity, noise, np.zeros(2), fov),
        ],
        estimator=cls(guess, np.zeros(3), 1e-4 * np.eye(7 if cls is AttitudeEKF else 6), 0.0),
        N=1,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        run = simulate(
            Satellite(SatelliteGeometry(10.0, 0.1 * np.eye(3)), adcs),
            Environment(ephemeris=DE421()),
            DynamicsConfig(forces=[], torques=[]),
            State(
                AttitudeState(truth, np.zeros(3)),
                OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2_460_754.5),
            ),
            CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=4.0, progress=False),
            backend=backend,
            onboard_inputs=OnboardInputs(orbit="ideal"),
            resultsformat=ResultsFormat(
                N=2,
                fine_earth_sensor_reading=True,
                fine_sun_sensor_reading=True,
                measurement_innovation=True,
                skipped_measurements=case != "unrecorded",
            ),
            seed=1,
        ).satellites["sat_000"]

    for field in ("fine_earth_sensor_reading", "fine_sun_sensor_reading"):
        readings = run.fields[field]
        assert np.isnan(readings).all() if case == "missing" else np.isfinite(readings).all()
    innovation = run.fields["measurement_innovation"][:, :2]
    assert np.isfinite(innovation).all() if case == "accepted" else np.isnan(innovation).all()
    messages = [str(w.message) for w in caught if "skipped" in str(w.message)]
    assert len(messages) == int(skipped), messages
    if skipped:
        assert "sensor 0 skipped at t = 0 s" in messages[0]
    if case == "unrecorded":
        assert run.skipped_measurements is None
    else:
        # The rows at 2 and 4 seconds include updates between recorded samples.
        expected = [[1, 1], [3, 3], [5, 5]] if skipped else np.zeros((3, 2))
        np.testing.assert_array_equal(run.skipped_measurements, expected)
