"""Estimator diagnostics requested on the filter must reach each satellite."""

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate_constellation,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import FineEarthSensor


@pytest.mark.parametrize("every", [1, 5])
def test_constellation_records_missing_earth_reading_from_first_tick(every):
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    # The estimated boresight is +x, toward Earth. Only the second member
    # actually faces away from Earth and should lack a predicted reading.
    mount = np.array([np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0])
    sensor = FineEarthSensor(
        np.zeros(3), mount, identity, 1e-8 * np.eye(2), np.zeros(2), np.full(2, 0.5)
    )
    estimator = AttitudeMEKF(
        identity,
        np.zeros(3),
        1e-6 * np.eye(6),
        0.0,
        record=("expected_reading_missing",),
    )
    satellite = Satellite(
        SatelliteGeometry(4.0, np.eye(3) * 0.03),
        adcs=ADCSSubsystem(N=2, sensors=[sensor], estimator=estimator),
    )
    states = [
        State(
            AttitudeState(q, np.zeros(3)),
            OrbitalState.from_cartesian(
                [-7e6, 0.0, 0.0], [0.0, -7500.0, 0.0], 2451545.0
            ),
        )
        for q in (identity, np.array([0.0, 0.0, 0.0, 1.0]))
    ]
    result = simulate_constellation(
        satellite,
        Environment(),
        DynamicsConfig(),
        states,
        CoupledSolver(CoupledRK4Propagator(0.25), tf=5.0, progress=False),
        seed=17,
        resultsformat=ResultsFormat(N=every),
        onboard_inputs=OnboardInputs(orbit="ideal"),
    )
    for index in (0, 1):
        missing = result.satellites[f"sat_{index:03d}"].fields[
            "expected_reading_missing"
        ]
        # Even when rows are discarded, the counter advances at every ADCS tick.
        steps = np.arange(0, 21, every)
        expected = np.where(steps % 2 == 0, index * (1 + steps // 2), np.nan)
        np.testing.assert_array_equal(missing[:, 0], expected)
