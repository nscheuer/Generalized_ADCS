"""Recorded space-weather indices reach the compiled drag loop of every backend."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from GenADCS import (
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    NRLMSISE00,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    SpaceWeather,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.dynamics import ProjectedAreaDragForceModel, ProjectedAreaDragTorqueModel

BACKENDS = ("Python", "C", "Rust")
CELESTRAK = Path(__file__).resolve().parents[1] / "fixtures" / "space_weather" / "SW-2024-03_2024-08.csv"
STORM_JD = 2460441.5 + 1.0 / 24.0  # 2024-05-11T01:00 UTC: F10.7 223.4, F10.7A 177.1, Ap 271


def _cube() -> SatelliteGeometry:
    """A 1 m cube (6 m^2 of panels) of 10 kg, so drag is easy to see."""
    h = np.pi / 2.0
    faces = (
        ((0.0, 0.0, 0.5), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, -0.5), (np.pi, 0.0, 0.0)),
        ((0.5, 0.0, 0.0), (0.0, h, 0.0)),
        ((-0.5, 0.0, 0.0), (0.0, -h, 0.0)),
        ((0.0, 0.5, 0.0), (-h, 0.0, 0.0)),
        ((0.0, -0.5, 0.0), (h, 0.0, 0.0)),
    )
    return SatelliteGeometry(
        mass=10.0,
        inertia=np.diag([0.12, 0.15, 0.18]),
        panels=[SatellitePanel(position, orientation, (1.0, 1.0)) for position, orientation in faces],
    )


def _run(atmosphere: NRLMSISE00, backend: str, epoch_jd: float = STORM_JD, tf: float = 600.0):
    geometry = _cube()
    environment = Environment(atmosphere=atmosphere)
    dynamics = DynamicsConfig(
        forces=[ProjectedAreaDragForceModel(geometry)],
        torques=[ProjectedAreaDragTorqueModel(geometry)],
    )
    mu = environment.planetary_body.gravitational_parameter
    radius = 6_778_137.0
    speed = float(np.sqrt(mu / radius))
    state = State(
        AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.001, 0.0]),
        OrbitalState.from_cartesian([radius, 0.0, 0.0], [0.0, speed * 0.8, speed * 0.6], epoch_jd),
    )
    fmt = ResultsFormat(satellite_position=True, satellite_velocity=True, satellite_rate=True)
    result = simulate(
        Satellite(geometry),
        environment,
        dynamics,
        state,
        CoupledSolver(propagator=CoupledRK4Propagator(10.0), tf=tf),
        backend=backend,
        resultsformat=fmt,
    )
    return result.satellites["sat_000"]


@pytest.fixture(scope="module")
def record() -> SpaceWeather:
    return SpaceWeather.from_csv(CELESTRAK)


@pytest.mark.parametrize("backend", BACKENDS)
def test_loop_uses_the_recorded_day(record: SpaceWeather, backend: str) -> None:
    recorded = _run(NRLMSISE00(space_weather=record), backend)
    pinned = _run(NRLMSISE00(f107=223.4, f107a=177.1, ap=271.0), backend)
    quiet = _run(NRLMSISE00(), backend)
    # The whole run lies in 2024-05-11, so the record equals pinning that day.
    np.testing.assert_array_equal(recorded.satellite_position, pinned.satellite_position)
    np.testing.assert_array_equal(recorded.satellite_velocity, pinned.satellite_velocity)
    # The storm-day indices raise drag well above the fixed 150/150/4 case.
    drop_storm = np.linalg.norm(recorded.satellite_velocity[0]) - np.linalg.norm(recorded.satellite_velocity[-1])
    drop_quiet = np.linalg.norm(quiet.satellite_velocity[0]) - np.linalg.norm(quiet.satellite_velocity[-1])
    assert np.max(np.abs(recorded.satellite_position - quiet.satellite_position)) > 1e-4
    assert drop_storm > drop_quiet
    # The default model is the same as pinning the fallback values.
    fallback = _run(NRLMSISE00(f107=150.0, f107a=150.0, ap=4.0), backend)
    np.testing.assert_array_equal(quiet.satellite_position, fallback.satellite_position)


def test_backends_agree_across_a_day_boundary(record: SpaceWeather) -> None:
    start = 2460441.5 - 300.0 / 86400.0  # 2024-05-10T23:55 UTC, crossing midnight
    runs = {b: _run(NRLMSISE00(space_weather=record), b, epoch_jd=start) for b in BACKENDS}
    for backend in ("C", "Rust"):
        np.testing.assert_allclose(
            runs[backend].satellite_position, runs["Python"].satellite_position, rtol=1e-12, atol=1e-6
        )
        np.testing.assert_allclose(
            runs[backend].satellite_rate, runs["Python"].satellite_rate, rtol=1e-9, atol=1e-12
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_warns_once_when_the_run_leaves_the_record(record: SpaceWeather, backend: str) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(NRLMSISE00(space_weather=record), backend, epoch_jd=2460528.5 - 60.0 / 86400.0, tf=120.0)
    messages = [w for w in caught if "space-weather record" in str(w.message)]
    assert len(messages) == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _run(NRLMSISE00(space_weather=record), backend, tf=120.0)
        _run(NRLMSISE00(space_weather=record, f107=1.0, f107a=1.0, ap=1.0), backend, epoch_jd=2470000.5, tf=20.0)
    assert not [w for w in caught if "space-weather record" in str(w.message)]


@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_warns_like_simulate(record: SpaceWeather, backend: str) -> None:
    geometry = _cube()
    environment = Environment(atmosphere=NRLMSISE00(space_weather=record))
    dynamics = DynamicsConfig(forces=[ProjectedAreaDragForceModel(geometry)])
    mu = environment.planetary_body.gravitational_parameter
    speed = float(np.sqrt(mu / 6_778_137.0))

    def run(epoch_jd: float) -> list[str]:
        state = State(
            AttitudeState([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            OrbitalState.from_cartesian([6_778_137.0, 0.0, 0.0], [0.0, speed, 0.0], epoch_jd),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            simulate_constellation(
                [Satellite(geometry), Satellite(geometry)],
                environment,
                dynamics,
                [state, state],
                CoupledSolver(propagator=CoupledRK4Propagator(10.0), tf=20.0),
                backend=backend,
            )
        return [str(w.message) for w in caught if str(w.message).startswith("NRLMSISE00:")]

    assert run(STORM_JD) == []
    (outside,) = run(2460528.5 - 10.0 / 86400.0)  # crosses the record's end
    assert "space-weather record covers" in outside
    (estimated,) = run(2460522.625)  # 2024-07-31: burst-replaced F10.7
    assert "interpolated or predicted" in estimated
