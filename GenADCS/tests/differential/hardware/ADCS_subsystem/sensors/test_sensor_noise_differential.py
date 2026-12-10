"""simulate() draws the same sensor noise on every backend for the same seed.

Each sensor kind is present with real noise; a disabled gyroscope sits in the
list so that the sensors after it must keep their list positions.
"""

from __future__ import annotations

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    GNSS,
    Accelerometer,
    AutonomousStarTracker,
    CoarseSunSensor,
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
    Magnetometer,
)

KINDS = (
    "gyroscope",
    "magnetometer",
    "accelerometer",
    "coarse_sun_sensor",
    "fine_sun_sensor",
    "fine_earth_sensor",
    "gnss",
    "autonomous_star_tracker",
)


def _run(backend: str, seed: int):
    zeros3 = np.zeros(3)
    quat_id = np.array([1.0, 0.0, 0.0, 0.0])
    # Half turn about x: the Sun and the Earth both stay in the fine sensors'
    # fields of view at every sample.
    flipped = np.array([0.0, 1.0, 0.0, 0.0])
    disabled = Gyroscope(zeros3, quat_id, quat_id, 10.0, np.eye(3) * 4e-6, zeros3)
    disabled.enabled = False
    sensors = [
        Gyroscope(zeros3, quat_id, quat_id, 10.0, np.eye(3) * 1e-6, zeros3),
        disabled,
        Magnetometer(zeros3, quat_id, quat_id, 1e-3, np.eye(3) * 1e-14, zeros3),
        Accelerometer(zeros3, quat_id, quat_id, 10.0, np.eye(3) * 1e-8, zeros3),
        CoarseSunSensor(zeros3, quat_id, quat_id, np.array([1.0, 0.0, 0.0]), 1.0, 10.0, 1e-4, 0.0, np.pi / 2),
        FineSunSensor(zeros3, flipped, quat_id, np.eye(2) * 1e-6, np.zeros(2), np.array([1.5, 1.5])),
        FineEarthSensor(zeros3, flipped, quat_id, np.eye(2) * 1e-6, np.zeros(2), np.array([1.5, 1.5])),
        GNSS(np.eye(6) * 4.0, np.zeros(6)),
        AutonomousStarTracker(zeros3, quat_id, quat_id, 10.0, np.eye(3) * 1e-8, zeros3),
        Gyroscope(zeros3, quat_id, quat_id, 10.0, np.eye(3) * 2.5e-7, zeros3),
    ]
    env = Environment(ephemeris=DE421(), magnetic_field=IGRF14())
    radius = 7_000_000.0
    speed = float(np.sqrt(env.planetary_body.gravitational_parameter / radius))
    state = State(
        AttitudeState([0.96, 0.1, -0.2, 0.15], [0.01, -0.02, 0.03]),
        OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, speed * 0.9, speed * 0.4358898943540673], 2451545.0
        ),
    )
    fmt = ResultsFormat(**{f"{kind}_{suffix}": True for kind in KINDS for suffix in ("clean", "reading")})
    satellite = Satellite(
        SatelliteGeometry(mass=10.0, inertia=np.diag([0.12, 0.15, 0.18])),
        adcs=ADCSSubsystem(N=2, sensors=sensors),
    )
    return simulate(
        satellite,
        env,
        DynamicsConfig(),
        state,
        CoupledSolver(propagator=CoupledRK4Propagator(0.25), tf=10.0),
        backend=backend,
        resultsformat=fmt,
        seed=seed,
    ).satellites["sat_000"]


@pytest.fixture(scope="module")
def runs() -> dict[tuple[str, int], object]:
    return {(backend, seed): _run(backend, seed) for backend in ("Python", "C", "Rust") for seed in (3, 4)}


def _noise(run, kind: str, sigma: float) -> np.ndarray:
    return (getattr(run, f"{kind}_reading") - getattr(run, f"{kind}_clean")) / sigma


@pytest.mark.parametrize("seed", [3, 4])
def test_same_seed_gives_same_readings_on_every_backend(runs, seed: int) -> None:
    ref = runs[("Python", seed)]
    for kind in KINDS:
        noise = getattr(ref, f"{kind}_reading") - getattr(ref, f"{kind}_clean")
        # Each kind is sampled and noisy at every sensor tick.
        assert np.isfinite(noise).any(axis=1).sum() == 21, kind
        assert np.nanmax(np.abs(noise)) > 0.0, kind
        for backend in ("C", "Rust"):
            np.testing.assert_allclose(
                getattr(runs[(backend, seed)], f"{kind}_reading"),
                getattr(ref, f"{kind}_reading"),
                rtol=1e-12,
                atol=1e-15,
                err_msg=f"{kind} reading differs on {backend}",
            )
    # The disabled gyroscope records nothing.
    assert np.isnan(ref.gyroscope_reading[:, 3:6]).all()


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_consecutive_seeds_do_not_share_noise(runs, backend: str) -> None:
    # Keying sensor i on seed + i would give the magnetometer (list position
    # 2) at seed 4 the normalised noise of the accelerometer (position 3) at
    # seed 3.
    magnetometer = _noise(runs[(backend, 4)], "magnetometer", 1e-7)
    accelerometer = _noise(runs[(backend, 3)], "accelerometer", 1e-4)
    assert np.nanmax(np.abs(magnetometer - accelerometer)) > 0.1
