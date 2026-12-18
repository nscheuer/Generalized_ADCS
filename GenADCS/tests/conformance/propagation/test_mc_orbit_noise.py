"""The onboard GNSS covariance weights the plant's actual readings."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import GenADCS as g

POSITION = np.array([7e6, 0.0, 0.0])
VELOCITY = np.array([0.0, 7500.0, 0.0])
BACKENDS = ("Python", "C", "Rust")


def _satellite(variance: float) -> g.Satellite:
    return g.Satellite(
        g.SatelliteGeometry(4.0, 0.05 * np.eye(3)),
        g.ADCSSubsystem(
            N=1,
            sensors=[g.GNSS(variance * np.eye(6), np.zeros(6))],
            orbit_estimator=g.OrbitEKF(POSITION, VELOCITY, 100.0 * np.eye(6), np.zeros((6, 6))),
        ),
    )


def _draw_receiver(
    _rng: np.random.Generator, sat: g.Satellite, dynamics: g.DynamicsConfig, state: g.State
) -> tuple[g.Satellite, g.DynamicsConfig, g.State]:
    receiver = g.GNSS(25.0 * np.eye(6), np.zeros(6))
    return replace(sat, adcs=replace(sat.adcs, sensors=[receiver])), dynamics, state


def _state() -> g.State:
    return g.State(
        g.AttitudeState(np.array([1.0, 0, 0, 0]), np.zeros(3)),
        g.OrbitalState.from_cartesian(POSITION, VELOCITY, 2461000.5),
    )


def _outputs() -> g.ResultsFormat:
    return g.ResultsFormat(
        N=1, gnss_reading=True, estimated_position=True, estimated_orbit_covariance=True
    )


def _check_update(result: g.SimulationResult, variance: float, name: str = "sat_000") -> None:
    # At t=0 the EKF combines independent, direct observations of all six
    # coordinates. The posterior precision is the sum of the two precisions.
    fields = result.satellites[name].fields
    posterior = 1.0 / (1.0 / 100.0 + 1.0 / variance)
    expected = POSITION + (posterior / variance) * (fields["gnss_reading"][0, :3] - POSITION)
    np.testing.assert_allclose(fields["estimated_position"][0], expected, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(
        fields["estimated_orbit_covariance"][0].reshape(6, 6),
        posterior * np.eye(6),
        rtol=1e-12,
        atol=1e-14,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_drawn_receiver_keeps_design_or_explicit_noise(backend: str, tmp_path: Path) -> None:
    readings = None
    for model, variance in [(None, 1.0), (_satellite(4.0), 4.0), ("as_built", 25.0)]:
        ensemble = g.simulate_mc(
            _satellite(1.0),
            g.Environment(),
            g.DynamicsConfig(forces=[], torques=[]),
            _state(),
            g.CoupledSolver(g.CoupledRK4Propagator(0.1), tf=0.1, progress=False),
            g.MCConfig(custom=_draw_receiver),
            seed=42,
            max_workers=1,
            n_runs=1,
            backend=backend,
            model_satellite=model,
            resultsformat=_outputs(),
        )
        assert not ensemble.failures, ensemble.failures
        result = ensemble[0]
        _check_update(result, variance)
        actual = result.satellites["sat_000"].fields["gnss_reading"]
        if readings is not None:
            np.testing.assert_array_equal(actual, readings)
        readings = actual
        replay = g.SimulationResult.load(result.save(tmp_path / f"receiver-{variance}.h5")).rerun()
        _check_update(replay, variance)
        np.testing.assert_array_equal(replay.satellites["sat_000"].fields["gnss_reading"], actual)


@pytest.mark.parametrize("backend", BACKENDS)
def test_gnss_covariance_is_per_member(backend: str) -> None:
    result = g.simulate_constellation(
        [_satellite(25.0), _satellite(25.0)],
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        [_state(), _state()],
        g.CoupledSolver(g.CoupledRK4Propagator(0.1), tf=0.1, progress=False),
        backend=backend,
        model_satellites=[_satellite(1.0), _satellite(4.0)],
        resultsformat=_outputs(),
    )
    _check_update(result, 1.0, "sat_000")
    _check_update(result, 4.0, "sat_001")
