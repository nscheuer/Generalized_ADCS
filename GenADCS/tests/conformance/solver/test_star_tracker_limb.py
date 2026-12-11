"""Check the tracker configuration and both recorded channels through simulate()."""

from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS import (
    DE421,
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
)


@pytest.mark.parametrize("split", [False, True], ids=["coupled", "split"])
@pytest.mark.parametrize(
    "altitude_km, separation_deg, margin_deg, valid",
    [
        (500, 45, None, False),  # Default margin: inside the 68 degree disk.
        (35_786, 10, None, True),  # Center inside the 20 degree cone, off the disk.
        (500, 45, 0, False),
        (500, 75, 0, True),
        (500, 75, 10, False),  # Clear of the disk but inside the margin.
        (20_000, 45, 10, True),  # Apparent radius falls to 14 degrees.
    ],
)
def test_tracker_limb_samples(
    solver_backend: SimpleNamespace,
    split,
    altitude_km,
    separation_deg,
    margin_deg,
    valid,
):
    # Tracker +Z is inertially fixed. At J2000 the Sun is behind the tracker.
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    tracker = AutonomousStarTracker(
        np.zeros(3),
        identity,
        identity,
        1.0,
        np.eye(3) * 1e-9,
        np.zeros(3),
        fov_half_angle=np.deg2rad(20),
        **({} if margin_deg is None else {"earth_limb_margin": np.deg2rad(margin_deg)}),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.eye(3)),
        adcs=ADCSSubsystem(sensors=[tracker], N=1),
    )
    env = Environment(ephemeris=DE421())
    radius = 6_378_137.0 + altitude_km * 1000.0
    angle = np.deg2rad(separation_deg)
    state = State(
        attitude=AttitudeState(orientation=identity, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(-radius * np.sin(angle), 0.0, -radius * np.cos(angle)),
            velocity=(
                0.0,
                np.sqrt(env.planetary_body.gravitational_parameter / radius),
                0.0,
            ),
            julian_date=2451545.0,
        ),
    )
    solver = (
        Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(1.0)),
            attitude=AttitudeSolver(RK4AttitudePropagator(1.0)),
            tf=2.0,
        )
        if split
        else CoupledSolver(CoupledRK4Propagator(1.0), tf=2.0, progress=False)
    )
    run = solver_backend.simulate(
        satellite,
        env,
        DynamicsConfig(forces=[], torques=[]),
        state,
        solver,
        resultsformat=solver_backend.ResultsFormat(
            autonomous_star_tracker_clean=True, autonomous_star_tracker_reading=True
        ),
        seed=7,
    ).satellites["sat_000"]
    assert (
        run.to_satellite().adcs.sensors[0].earth_limb_margin
        == tracker.earth_limb_margin
    )
    for field in ("autonomous_star_tracker_clean", "autonomous_star_tracker_reading"):
        samples = run.fields[field]
        assert samples.shape == (3, 4)
        assert np.isfinite(samples).all() if valid else np.isnan(samples).all()
