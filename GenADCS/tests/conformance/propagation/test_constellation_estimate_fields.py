"""Constellations share the single-satellite contract for missing estimates."""

from typing import cast

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    FineEarthSensor,
    Sensor,
)
from GenADCS.backends.shared.simulationresult.record import record_samples

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _state() -> g.State:
    return g.State(
        g.AttitudeState(IDENTITY, np.zeros(3)),
        g.OrbitalState.from_cartesian((6_778_137, 0, 0), (0, 0, 7600), 2460442.75),
    )


def _run(backend: str, fields: g.ResultsFormat, mixed: bool) -> g.SimulationResult:
    geometry = g.SatelliteGeometry(4.0, np.eye(3))
    estimator = AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6), 1e-6) if mixed else None
    sensor = FineEarthSensor(
        np.zeros(3), IDENTITY, IDENTITY, 1e-8 * np.eye(2), np.zeros(2), np.full(2, 0.5)
    )
    return g.simulate_constellation(
        [
            g.Satellite(
                geometry, g.ADCSSubsystem(sensors=cast(list[Sensor], [sensor]))
            ),
            g.Satellite(geometry, g.ADCSSubsystem(estimator=estimator)),
        ],
        g.Environment(),
        g.DynamicsConfig(),
        [_state(), _state()],
        g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=1.1, progress=False),
        backend=backend,
        resultsformat=fields,
    )


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("mixed", (False, True))
def test_missing_member_estimator_marks_only_requested_samples(
    backend: str, mixed: bool
) -> None:
    fields = g.ResultsFormat(
        N=3,
        estimated_rate=True,
        estimated_covariance=True,
        measurement_innovation=True,
        kalman_gain=True,
        expected_reading_missing=True,
    )
    result = _run(backend, fields, mixed)
    row = result.satellites["sat_000"]
    np.testing.assert_array_equal(row.times_s, [0.0, 0.75])
    assert row.satellite_position is None
    for name, width in (
        ("estimated_rate", 3),
        ("estimated_covariance", 36),
        ("measurement_innovation", 3),
        ("kalman_gain", 18),
        ("expected_reading_missing", 1),
    ):
        assert row.fields[name].shape == (2, width)
        assert np.isnan(row.fields[name]).all()
    if mixed:
        np.testing.assert_array_equal(
            result.satellites["sat_001"].fields["estimated_rate"][0], np.zeros(3)
        )


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("field", ("measurement_innovation", "estimated_inertia"))
def test_missing_member_estimator_rejects_unavailable_diagnostics(
    backend: str, field: str
) -> None:
    with pytest.raises(ValueError, match=f"{field} requires"):
        _run(backend, g.ResultsFormat(**{field: True}), mixed=True)


def test_active_estimator_must_still_supply_its_requested_log() -> None:
    adcs = g.ADCSSubsystem(
        estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6), 1e-6)
    )
    with pytest.raises(ValueError, match="estimated_rate requires"):
        record_samples(
            [0.0],
            np.zeros((1, 13)),
            g.ResultsFormat(estimated_rate=True),
            g.Satellite(g.SatelliteGeometry(4.0, np.eye(3)), adcs),
            g.Environment(),
            g.DynamicsConfig(),
            2460442.75,
            "Rust",
        )
