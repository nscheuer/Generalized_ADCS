"""Star-tracker gates through simulate(): the same NaN pattern in every backend.

Three trackers ride a spinning spacecraft near full Moon (2024-01-25): one
needs three Bright Star Catalogue stars (Vmag <= 4) in an 8 deg field, one has
a 40 deg Moon exclusion cone, and one uses neither gate. The expected pattern
is rebuilt row by row from the recorded truth attitude and position with an
independent reference: the Moon from the DE421 kernel read by ``jplephem``,
star directions from a separate fixed-width reader of the bundled CDS V/50
file, and angles by the haversine formula on RA/Dec.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

import GenADCS
from GenADCS.backends.python.environment import StarCatalogue
from GenADCS.backends.python.environment.star_catalogue import bright_star_path
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
)
from GenADCS.backends.shared.backend_names import BACKENDS
from GenADCS.backends.shared.viewer import VizLog, results_to_vizlog
from GenADCS.tests.conformance._oracles import import_oracle

JD = 2460335.25  # 2024-01-25 18:00 UTC, full Moon at 17:54 UTC
TT_MINUS_UTC = 69.184  # 37 leap seconds + 32.184 s (TDB - TT < 2 ms)
RADIUS = 6_878_137.0
EARTH_RADIUS = 6_378_137.0
MOON_RADIUS = 1_737_400.0
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
CONE = np.deg2rad(30.0)  # Sun exclusion cone for the spinning spacecraft
STAR_FOV = np.deg2rad(8.0)
MOON_CONE = np.deg2rad(40.0)
MAX_VMAG = 4.0
MIN_STARS = 3
SPIN = 0.01  # rad/s about body +X


def _moon_geocentric_m(jd_utc):
    """Geocentric Moon [m] at UTC Julian date(s), straight from the DE421 kernel."""
    spk = import_oracle("jplephem.spk")
    path = Path(GenADCS.__file__).parent / "kernels/environment/ephemeris/de421/de421.bsp"
    kernel = spk.SPK.open(str(path))
    try:
        tdb = np.asarray(jd_utc, dtype=float) + TT_MINUS_UTC / 86400.0
        return 1000.0 * (kernel[3, 301].compute(tdb) - kernel[3, 399].compute(tdb)).T
    finally:
        kernel.close()


def _reference_stars() -> tuple[np.ndarray, np.ndarray]:
    """RA, Dec [rad] of positioned V/50 records with Vmag <= MAX_VMAG."""
    ra, dec = [], []
    with open(bright_star_path(), encoding="ascii") as source:
        for line in source:
            fields = (line[75:77], line[77:79], line[79:83], line[84:86],
                      line[86:88], line[88:90], line[102:107])
            if len(line.rstrip("\n")) < 107 or any(not f.strip() for f in fields):
                continue
            h, m, s, d, dm, ds, v = (float(f) for f in fields)
            if v > MAX_VMAG:
                continue
            ra.append(np.deg2rad(15.0 * (h + m / 60.0 + s / 3600.0)))
            sign = -1.0 if line[83] == "-" else 1.0
            dec.append(sign * np.deg2rad(d + dm / 60.0 + ds / 3600.0))
    return np.array(ra), np.array(dec)


def _haversine(ra1, dec1, ra2, dec2):
    a = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _ra_dec(v: np.ndarray) -> tuple[float, float]:
    v = v / np.linalg.norm(v)
    return float(np.arctan2(v[1], v[0])), float(np.arcsin(v[2]))


def _rotation(q: np.ndarray) -> np.ndarray:
    """Inertial-to-body matrix of a scalar-first quaternion (3.0 convention)."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _in_cone(direction_body: np.ndarray, half_angle: float) -> bool:
    return np.arctan2(np.hypot(*direction_body[:2]), direction_body[2]) < half_angle


def _start_attitude() -> np.ndarray:
    """Attitude whose body +Z points at the Moon, so the +X spin sweeps across it."""
    moon = _moon_geocentric_m(JD) - RADIUS * np.array([1.0, 0.0, 0.0])
    z = moon / np.linalg.norm(moon)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    rows = np.array([x, np.cross(z, x), z])  # inertial-to-body rotation
    w = 0.5 * np.sqrt(1.0 + np.trace(rows))
    return np.array([w, (rows[2, 1] - rows[1, 2]) / (4 * w),
                     (rows[0, 2] - rows[2, 0]) / (4 * w), (rows[1, 0] - rows[0, 1]) / (4 * w)])


def _trackers() -> list[AutonomousStarTracker]:
    def make(**kwargs):
        return AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-10 * np.eye(3),
                                     np.zeros(3), CONE, **kwargs)
    return [
        make(min_stars=MIN_STARS, star_fov_half_angle=STAR_FOV,
             star_catalogue=StarCatalogue.bright_star(MAX_VMAG)),
        make(moon_exclusion_half_angle=MOON_CONE),
        make(),
    ]


def _simulate(backend: str) -> dict:
    return _simulate_with(backend, _trackers())


def _simulate_with(backend: str, trackers: list) -> dict:
    env = GenADCS.Environment(planetary_body=GenADCS.Earth(), ephemeris=GenADCS.DE421())
    speed = float(np.sqrt(env.planetary_body.gravitational_parameter / RADIUS))
    sat = GenADCS.Satellite(
        GenADCS.SatelliteGeometry(4.0, np.diag([0.05, 0.05, 0.05])),
        adcs=GenADCS.ADCSSubsystem(N=1, sensors=trackers),
    )
    state = GenADCS.State(
        GenADCS.AttitudeState(list(_start_attitude()), [SPIN, 0.0, 0.0]),
        GenADCS.OrbitalState.from_cartesian([RADIUS, 0.0, 0.0], [0.0, speed * 0.6, speed * 0.8], JD),
    )
    fmt = GenADCS.ResultsFormat(
        satellite_attitude=True, satellite_position=True, relative_sun_vector=True,
        autonomous_star_tracker_clean=True, autonomous_star_tracker_reading=True,
    )
    result = GenADCS.simulate(
        sat, env, GenADCS.DynamicsConfig(forces=[], torques=[]), state,
        GenADCS.CoupledSolver(GenADCS.CoupledRK4Propagator(2.0), tf=700.0, progress=False),
        backend=backend, resultsformat=fmt, seed=3,
    )
    satellite = result.satellites["sat_000"]
    return {"times_s": np.asarray(satellite.times_s), **{k: np.asarray(v) for k, v in satellite.fields.items()}}


@pytest.fixture(scope="module")
def runs() -> dict[str, dict]:
    return {backend: _simulate(backend) for backend in BACKENDS}


def _expected(run: dict) -> np.ndarray:
    star_ra, star_dec = _reference_stars()
    rows = []
    moons = _moon_geocentric_m(JD + run["times_s"] / 86400.0) - run["satellite_position"]
    for q, pos, sun, moon in zip(run["satellite_attitude"], run["satellite_position"],
                                 run["relative_sun_vector"], moons):
        r = _rotation(q)
        b_ra, b_dec = _ra_dec(r[2])  # body +Z in inertial axes
        n_ra, n_dec = _ra_dec(-pos)
        earth_half_angle = np.arcsin(EARTH_RADIUS / np.linalg.norm(pos))
        # No solution with the Sun in the cone or the boresight on the Earth's
        # disc (limb included).
        on_earth = _haversine(b_ra, b_dec, n_ra, n_dec) <= earth_half_angle
        blind = on_earth or _in_cone(r @ sun, CONE)
        in_fov = _haversine(b_ra, b_dec, star_ra, star_dec) <= STAR_FOV
        behind_earth = _haversine(n_ra, n_dec, star_ra, star_dec) < earth_half_angle
        m_ra, m_dec = _ra_dec(moon)
        behind_moon = _haversine(m_ra, m_dec, star_ra, star_dec) < np.arcsin(MOON_RADIUS / np.linalg.norm(moon))
        stars = int(np.sum(in_fov & ~behind_earth & ~behind_moon))
        rows.append([
            not blind and stars >= MIN_STARS,
            not blind and not _in_cone(r @ moon, MOON_CONE),
            not blind,
        ])
    return np.array(rows)


def test_nan_pattern_matches_independent_geometry(runs: dict[str, dict]) -> None:
    run = runs["Python"]
    expected = _expected(run)
    # The scenario exercises every gate both ways.
    assert expected[:, 0].any() and (~expected[:, 0] & expected[:, 2]).any()
    assert expected[:, 1].any() and (~expected[:, 1] & expected[:, 2]).any()
    for backend in BACKENDS:
        clean = runs[backend]["autonomous_star_tracker_clean"].reshape(-1, 3, 4)
        available = np.all(np.isfinite(clean), axis=2)
        np.testing.assert_array_equal(available, expected, err_msg=backend)


def test_backends_agree_on_readings(runs: dict[str, dict]) -> None:
    reference = runs["Python"]
    for backend in ("C", "Rust"):
        np.testing.assert_allclose(runs[backend]["autonomous_star_tracker_clean"],
                                   reference["autonomous_star_tracker_clean"], rtol=0.0,
                                   atol=1e-9, err_msg=backend)
        # Noise is 1e-5 rad; readings agree to that and are missing together.
        np.testing.assert_allclose(runs[backend]["autonomous_star_tracker_reading"],
                                   reference["autonomous_star_tracker_reading"], rtol=0.0,
                                   atol=1e-4, err_msg=backend)


@pytest.mark.parametrize("module", ("python", "cpp", "rust"))
def test_sun_exclusion_uses_the_requested_angle(module: str) -> None:
    sensors = import_module(f"GenADCS.backends.{module}.hardware.ADCS_subsystem.sensors")
    args = (np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-10, np.zeros(3))

    def sun(degrees: float) -> np.ndarray:
        angle = np.deg2rad(degrees)
        return 1.496e11 * np.array([np.sin(angle), 0.0, np.cos(angle)])

    default = sensors.AutonomousStarTracker(*args)
    assert default.fov_half_angle == np.pi / 6.0
    assert not default.availability(IDENTITY, sun_inertial=sun(29.99))
    assert default.availability(IDENTITY, sun_inertial=sun(30.01))

    wide = sensors.AutonomousStarTracker(*args, np.deg2rad(120.0))
    assert not wide.availability(IDENTITY, sun_inertial=sun(100.0))
    assert not wide.availability(IDENTITY, sun_inertial=sun(119.99))
    assert wide.availability(IDENTITY, sun_inertial=sun(120.01))
    assert wide.availability(IDENTITY, sun_inertial=np.zeros(3))

    # A direction exactly on the cone boundary leaves the tracker available.
    side = np.array([1.0, 0.0, 0.0])
    hemisphere = sensors.AutonomousStarTracker(*args, np.pi / 2.0)
    assert hemisphere.availability(IDENTITY, sun_inertial=side)
    assert not wide.availability(IDENTITY, sun_inertial=side)
    full = sensors.AutonomousStarTracker(*args, np.pi)
    assert not full.availability(IDENTITY, sun_inertial=sun(179.99))
    assert full.availability(IDENTITY, sun_inertial=np.array([0.0, 0.0, -1.0]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_limb_and_wide_sun_and_moon_exclusions(backend: str, tmp_path: Path) -> None:
    """A smaller eclipse sphere must not expose a star behind the tracker limb."""
    def direction(degrees):
        angle = np.deg2rad(degrees)
        return np.array([np.sin(angle), 0.0, np.cos(angle)])

    args = (np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-10 * np.eye(3), np.zeros(3))

    # At 6,878,137 m the two spheres subtend 67.86 and 68.02 degrees.
    # The boresight is clear at 70 degrees from nadir. The two stars are
    # 67.95 and 69 degrees from nadir, both well inside the field of view.
    env = GenADCS.Environment(planetary_body=GenADCS.Earth(), ephemeris=GenADCS.DE421())
    env.planetary_body.reference_radius = 6_371_000.0
    position = -RADIUS * direction(70.0)
    hidden = StarCatalogue([direction(2.05)], [1.0])
    clear = StarCatalogue([direction(1.0)], [1.0])
    # DE421 via jplephem at this UTC epoch gives 115.66 degrees from +Z
    # to the Moon as seen from this position. The Sun is 111.85 degrees away.
    epoch = 2460321.25
    trackers = [
        AutonomousStarTracker(*args, min_stars=1, star_catalogue=hidden),
        AutonomousStarTracker(*args, min_stars=1, star_catalogue=clear),
        AutonomousStarTracker(*args, moon_exclusion_half_angle=np.deg2rad(120.0)),
        AutonomousStarTracker(*args, moon_exclusion_half_angle=np.deg2rad(110.0)),
        AutonomousStarTracker(*args, fov_half_angle=np.deg2rad(120.0)),
        AutonomousStarTracker(*args, fov_half_angle=np.deg2rad(110.0)),
    ]
    satellite = GenADCS.Satellite(
        GenADCS.SatelliteGeometry(4.0, np.diag([0.05, 0.05, 0.05])),
        adcs=GenADCS.ADCSSubsystem(N=1, sensors=trackers),
    )
    state = GenADCS.State(
        GenADCS.AttitudeState(IDENTITY, np.zeros(3)),
        GenADCS.OrbitalState.from_cartesian(position, [0.0, 7600.0, 0.0], epoch),
    )
    result = GenADCS.simulate(
        satellite, env, GenADCS.DynamicsConfig(), state,
        GenADCS.CoupledSolver(GenADCS.CoupledRK4Propagator(0.1), tf=0.1, progress=False),
        backend=backend, resultsformat=GenADCS.ResultsFormat(
            satellite_position=True,
            satellite_attitude=True,
            autonomous_star_tracker_clean=True,
            autonomous_star_tracker_reading=True,
        ),
    )
    for field in ("autonomous_star_tracker_clean", "autonomous_star_tracker_reading"):
        first = result.satellites["sat_000"].fields[field][0].reshape(-1, 4)
        assert np.isnan(first[[0, 2, 4]]).all()
        assert np.isfinite(first[[1, 3, 5]]).all()
    log = VizLog.open(results_to_vizlog(result, tmp_path / "log"), mmap=False)
    np.testing.assert_array_equal(log.read("sat_000", "user_sensor_active")[0], [0, 1, 0, 1, 0, 1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_default_gates_leave_runs_unchanged(backend: str) -> None:
    """Explicit default gates give the same run, bit for bit, as no gates."""
    def plain():
        return [AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-10 * np.eye(3),
                                      np.zeros(3), CONE)]

    def defaults():
        return [AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 10.0, 1e-10 * np.eye(3),
                                      np.zeros(3), CONE, min_stars=0,
                                      star_fov_half_angle=np.deg2rad(10.0), star_catalogue=None,
                                      moon_exclusion_half_angle=0.0)]

    first = _simulate_with(backend, plain())
    second = _simulate_with(backend, defaults())
    for field in ("autonomous_star_tracker_clean", "autonomous_star_tracker_reading"):
        np.testing.assert_array_equal(first[field], second[field])
    assert np.isfinite(first["autonomous_star_tracker_clean"]).any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_environment_catalogue_and_tracker_overrides(backend: str, tmp_path: Path) -> None:
    """At this epoch +Z clears the Earth, Sun and Moon. Only the catalogue changes."""
    def tracker(**kwargs):
        return AutonomousStarTracker(
            np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-10 * np.eye(3), np.zeros(3), CONE,
            star_fov_half_angle=np.deg2rad(0.1), **kwargs,
        )

    # No star in the built-in catalogue is within 0.1 deg of the north pole.
    north = StarCatalogue([[0, 0, 1]], [1.0], [42])
    south = StarCatalogue([[0, 0, -1]], [1.0], [43])
    inherited = tracker(min_stars=1)
    trackers = [
        inherited,
        tracker(min_stars=1, star_catalogue=north),
        tracker(min_stars=1, star_catalogue=StarCatalogue.default()),
        tracker(),
    ]
    sat = GenADCS.Satellite(
        GenADCS.SatelliteGeometry(4.0, np.diag([0.05, 0.05, 0.05])),
        adcs=GenADCS.ADCSSubsystem(N=1, sensors=trackers),
    )
    state = GenADCS.State(
        GenADCS.AttitudeState(IDENTITY, np.zeros(3)),
        GenADCS.OrbitalState.from_cartesian([RADIUS, 0, 0], [0, 7600, 0], 2460321.25),
    )
    env = GenADCS.Environment(ephemeris=GenADCS.DE421(), star_catalogue=north)
    solver = GenADCS.CoupledSolver(GenADCS.CoupledRK4Propagator(0.1), tf=0.1, progress=False)
    fmt = GenADCS.ResultsFormat(
        satellite_position=True, satellite_attitude=True, autonomous_star_tracker_clean=True,
    )
    for i, (stars, expected) in enumerate((
        (north, [1, 1, 0, 1]),
        (south, [0, 1, 0, 1]),
        (None, [0, 1, 0, 1]),
    )):
        env.star_catalogue = stars
        result = GenADCS.simulate(
            sat, env, GenADCS.DynamicsConfig(), state, solver, backend=backend, resultsformat=fmt,
        )
        clean = result.satellites["sat_000"].fields["autonomous_star_tracker_clean"]
        np.testing.assert_array_equal(np.isfinite(clean[0, ::4]), expected)
        saved = GenADCS.SimulationResult.load(result.save(tmp_path / f"run-{i}.h5"))
        log = VizLog.open(results_to_vizlog(saved, tmp_path / f"log-{i}"), mmap=False)
        np.testing.assert_array_equal(log.read("sat_000", "user_sensor_active")[0], expected)
        assert len(inherited.star_catalogue) == 30

    env.star_catalogue = north
    for other in (
        GenADCS.CoupledSolver(GenADCS.CoupledDOP853Propagator(0.1), tf=0.1, progress=False),
        GenADCS.Solver(
            orbital=GenADCS.OrbitalSolver(GenADCS.KeplerianOrbitalPropagator(0.1)),
            attitude=GenADCS.AttitudeSolver(GenADCS.RK4AttitudePropagator(0.1)),
            tf=0.1,
        ),
    ):
        result = GenADCS.simulate(
            sat, env, GenADCS.DynamicsConfig(), state, other, backend=backend, resultsformat=fmt,
        )
        clean = result.satellites["sat_000"].fields["autonomous_star_tracker_clean"]
        np.testing.assert_array_equal(np.isfinite(clean[0, ::4]), [1, 1, 0, 1])

    constellation = GenADCS.simulate_constellation(
        sat, env, GenADCS.DynamicsConfig(), [state, state], solver, backend=backend, resultsformat=fmt,
    )
    assert len(constellation.satellites) == 2
    for member in constellation.satellites.values():
        clean = member.fields["autonomous_star_tracker_clean"]
        np.testing.assert_array_equal(np.isfinite(clean[0, ::4]), [1, 1, 0, 1])
