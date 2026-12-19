"""``CoordinateFMCGoal`` is forward-motion compensation on every backend.

Level ``n`` means the boresight footprint follows the ground track at ``1/n``
of the ground speed and crosses the target at closest approach. Every expected
value comes from ``_fmc_geometry`` (a closed-form circular orbit, a uniformly
rotating WGS84 Earth, ray and ellipsoid geometry), never from a goal or from
another backend.

The default orbit is circular at 500 km, 51.6 deg inclination. Unless stated, the
target is the ground point under the satellite at ``t = 0``, so closest
approach is at ``t = 0``.
"""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.shared.plotting.plot import _extract_sm_metadata
from GenADCS.backends.shared.simulationresult import SatelliteResult
from GenADCS.backends.shared.simulationresult.satellite_configuration import from_satellite
from GenADCS.tests.conformance._numerical_rate import time_derivative

from . import _fmc_geometry as geo

RUNTIME = SimpleNamespace(mu=geo.MU)
LEVELS = (1.0, 2.0, 5.0, 20.0)
# Earth turns 0.26 arcsec in the 40 microseconds a float64 Julian date resolves.
EPOCH_NOISE_RAD = 5e-9


def _reference(goal, t, orbit=geo.circular_orbit):
    position, velocity = orbit(t)
    q, rate = goal.reference(
        geo.spacecraft_state(position, velocity), geo.EPOCH_JD + t / 86400.0, RUNTIME
    )
    return geo.dcm_of_quaternion(np.asarray(q, dtype=float)), np.asarray(rate, dtype=float)


def _on_track_target(e0, t_closest=0.0):
    point = geo.sub_point(t_closest, e0)
    lat, lon = geo.geodetic_of_surface_point(point)
    return lat, lon, point


def _nadir_dcm(t):
    position, velocity = geo.circular_orbit(t)
    return geo.pointing_dcm(position, velocity, -geo.unit(position))


def _footprint(dcm, t, e0):
    position, _ = geo.circular_orbit(t)
    to_fixed = geo.earth_fixed_to_inertial(t, e0).T
    return geo.ground_intersection(to_fixed @ position, to_fixed @ dcm[2])


def _in_pass(dcm, t):
    """The goal is in its pass when it does not return nadir pointing.

    Only meaningful away from closest approach to an on-track target, where
    forward-motion compensation itself looks at nadir.
    """
    return geo.rotation_angle(dcm, _nadir_dcm(t)) > 1e-6


def _window_edges(goal: Any) -> list[float]:
    """Times [s] at which the goal enters and leaves its pass, to 1 ms."""
    edges = []
    for sign in (-1.0, 1.0):
        inside, outside = sign * 5.0, sign * 600.0
        assert _in_pass(_reference(goal, inside)[0], inside)
        assert not _in_pass(_reference(goal, outside)[0], outside)
        while abs(outside - inside) > 1e-3:
            mid = 0.5 * (inside + outside)
            if _in_pass(_reference(goal, mid)[0], mid):
                inside = mid
            else:
                outside = mid
        edges.append(inside)
    return edges


def test_constructor_arguments(goals_api) -> None:
    goal = goals_api.CoordinateFMCGoal(10.0, 20.0)
    assert goal.fmc_level == 1.0
    assert goal.max_off_nadir_deg == 45.0
    goal = goals_api.CoordinateFMCGoal(10.0, 20.0, 0.3, 20)
    assert (goal.lat_deg, goal.lon_deg, goal.alt_km) == (10.0, 20.0, 0.3)
    assert goal.fmc_level == 20.0
    goal = goals_api.CoordinateFMCGoal(
        lat=10.0, lon=20.0, alt_km=0.0, fmc_level=2.5, max_off_nadir_deg=30.0
    )
    assert goal.fmc_level == 2.5
    assert goal.max_off_nadir_deg == 30.0

    for level in (0.0, 0.99, -2.0, float("nan"), float("inf"), True, np.bool_(True), None, "2"):
        with pytest.raises((ValueError, TypeError)):
            goals_api.CoordinateFMCGoal(10.0, 20.0, 0.0, level)
    for angle in (0.0, -5.0, 90.0, 120.0, float("nan"), True, np.bool_(True), None, "30"):
        with pytest.raises((ValueError, TypeError)):
            goals_api.CoordinateFMCGoal(10.0, 20.0, 0.0, 2.0, angle)


def test_saved_mode_preserves_fmc_parameters(goals_api) -> None:
    """Read the recorded goal just as the mode timeline does."""
    goal = goals_api.CoordinateFMCGoal(10.0, 20.0, 0.3, 2.5, 30.0)
    hw = import_module(goals_api.__name__.split(".ADCS_subsystem")[0])
    adcs = hw.ADCSSubsystem()
    adcs.state_machine = hw.ADCSStateMachine(
        initial="point",
        modes=[hw.ADCSMode("point", goal=goal, controller=hw.NoController())],
    )
    satellite = hw.Satellite(hw.SatelliteGeometry(12.0, np.eye(3)), adcs)
    result = SatelliteResult(np.array([0.0]), {}, from_satellite(satellite))
    _, state_machine, *_ = _extract_sm_metadata(result)
    rebuilt = state_machine.modes[0].goal
    assert type(rebuilt).__name__ == "CoordinateFMCGoal"
    assert (rebuilt.lat_deg, rebuilt.lon_deg, rebuilt.alt_km) == (10.0, 20.0, 0.3)
    assert (rebuilt.fmc_level, rebuilt.max_off_nadir_deg) == (2.5, 30.0)


@pytest.mark.parametrize("level", LEVELS)
def test_boresight_points_at_the_slowed_ground_point(
    goals_api, earth_orientation, level
) -> None:
    """The line of sight matches the definition to 1e-6 rad (0.5 m on the ground)."""
    lat, lon, target = _on_track_target(earth_orientation)
    goal = goals_api.CoordinateFMCGoal(lat, lon, 0.0, level, constrain_roll=True)
    start, end = _window_edges(goal) if level > 1.0 else (-300.0, 300.0)
    assert end - start > 100.0
    for t in np.linspace(start + 0.5, end - 0.5, 41):
        dcm, _ = _reference(goal, t)
        expected = geo.line_of_sight(t, level, target, 0.0, earth_orientation)
        assert np.linalg.norm(np.cross(dcm[2], expected)) < 1e-6
        # Roll: +X along the velocity projected normal to the line of sight.
        position, velocity = geo.circular_orbit(t)
        assert (
            geo.rotation_angle(dcm, geo.pointing_dcm(position, velocity, expected))
            < 1e-6
        )
    # At closest approach the footprint is on the target.
    footprint = _footprint(_reference(goal, 0.0)[0], 0.0, earth_orientation)
    assert np.linalg.norm(footprint - target) < 0.05


@pytest.mark.parametrize("level", LEVELS)
def test_footprint_moves_at_ground_speed_over_level(
    goals_api, earth_orientation, level
) -> None:
    """Footprint speed is the ground speed over ``n``.

    Speeds are one-second chords on the ellipsoid in the Earth-fixed frame. The
    footprint speed equals the sub-point speed at the slowed time over ``n`` to
    1e-4, and the current sub-point speed over ``n`` to 0.05 %: the ground speed
    differs by up to 0.01 % between the two places on the rotating ellipsoid.
    """
    lat, lon, _ = _on_track_target(earth_orientation)
    goal = goals_api.CoordinateFMCGoal(lat, lon, 0.0, level, constrain_roll=True)
    start, end = _window_edges(goal) if level > 1.0 else (-300.0, 300.0)
    half = 0.5
    for t in np.linspace(start + 1.0, end - 1.0, 31):
        ahead = _footprint(_reference(goal, t + half)[0], t + half, earth_orientation)
        behind = _footprint(_reference(goal, t - half)[0], t - half, earth_orientation)
        footprint_speed = np.linalg.norm(ahead - behind) / (2.0 * half)

        def ground_speed(time):
            return np.linalg.norm(
                geo.sub_point(time + half, earth_orientation)
                - geo.sub_point(time - half, earth_orientation)
            ) / (2.0 * half)

        assert 6000.0 < ground_speed(t) < 7500.0
        assert footprint_speed == pytest.approx(ground_speed(t) / level, rel=5e-4)
        assert footprint_speed == pytest.approx(
            ground_speed(t / level) / level, rel=1e-4
        )


def test_footprint_crosses_an_off_track_target_at_closest_approach(
    goals_api, earth_orientation
) -> None:
    """A target 1.5 deg of longitude off the track: the footprint path goes through it."""
    lat, lon, _ = _on_track_target(earth_orientation)
    lon += 1.5
    target = geo.geodetic_to_earth_fixed(lat, lon)
    t_closest = geo.closest_approach_time(target, earth_orientation)
    assert abs(t_closest) > 1.0
    level = 5.0
    goal = goals_api.CoordinateFMCGoal(lat, lon, 0.0, level, constrain_roll=True)
    footprint = _footprint(_reference(goal, t_closest)[0], t_closest, earth_orientation)
    assert np.linalg.norm(footprint - target) < 0.05
    for t in t_closest + np.array([-60.0, -20.0, 30.0, 70.0]):
        dcm, _ = _reference(goal, t)
        assert _in_pass(dcm, t)
        expected = geo.line_of_sight(t, level, target, t_closest, earth_orientation)
        assert np.linalg.norm(np.cross(dcm[2], expected)) < 1e-6
        ahead = _footprint(_reference(goal, t + 0.5)[0], t + 0.5, earth_orientation)
        behind = _footprint(_reference(goal, t - 0.5)[0], t - 0.5, earth_orientation)
        ground_speed = np.linalg.norm(
            geo.sub_point(t + 0.5, earth_orientation)
            - geo.sub_point(t - 0.5, earth_orientation)
        )
        assert np.linalg.norm(ahead - behind) == pytest.approx(
            ground_speed / level, rel=5e-3
        )


def test_level_one_is_nadir_pointing(goals_api, earth_orientation) -> None:
    lat, lon, _ = _on_track_target(earth_orientation)
    goal = goals_api.CoordinateFMCGoal(lat, lon, 0.0, 1.0, constrain_roll=True)
    for t in (-2000.0, -400.0, -150.0, -3.0, 0.0, 40.0, 250.0, 900.0):
        dcm, rate = _reference(goal, t)
        assert geo.rotation_angle(dcm, _nadir_dcm(t)) < 1e-7
        # Body +Y is opposite the orbit normal, so nadir pointing turns at -n about it.
        np.testing.assert_allclose(rate, [0.0, -geo.MEAN_MOTION, 0.0], atol=1e-9)


@pytest.mark.parametrize("radial_fraction", (0.01, -0.001))
@pytest.mark.parametrize("level", (1.0, 5.0))
def test_eccentric_overflight_is_centred_on_ground_track(
    goals_api, earth_orientation, radial_fraction, level
) -> None:
    """A climbing or descending satellite is overhead at t=0 despite range rate."""
    from scipy.integrate import solve_ivp

    radius = geo.ORBIT_RADIUS
    initial = np.concatenate((
        earth_orientation @ [radius, 0.0, 0.0],
        np.sqrt(geo.MU / radius) * (earth_orientation @ [radial_fraction, 1.0, 0.0]),
    ))

    def rhs(_, y):
        return np.concatenate((y[3:], -geo.MU * y[:3] / np.linalg.norm(y[:3])**3))

    arc = solve_ivp(rhs, (0.0, 60.0), initial, method="DOP853", dense_output=True,
                    rtol=1e-12, atol=1e-9)
    assert arc.success

    def orbit(t):
        y = arc.sol(t)
        return y[:3], y[3:]

    goal = goals_api.CoordinateFMCGoal(0.0, 0.0, fmc_level=level, constrain_roll=True)
    for t in (0.0, 20.0, 60.0):
        dcm, _ = _reference(goal, t, orbit)
        to_fixed = geo.earth_fixed_to_inertial(t, earth_orientation).T
        footprint = geo.ground_intersection(to_fixed @ orbit(t)[0], to_fixed @ dcm[2])
        expected = geo.sub_point(t / level, earth_orientation, orbit)
        assert np.linalg.norm(footprint - expected) < 0.1


@pytest.mark.parametrize("phi_deg, visible", [(22.680492828, False), (67.11466074, True)])
def test_target_horizon_uses_wgs84_local_vertical(
    goals_api, earth_orientation, phi_deg, visible
) -> None:
    """On opposite sides of a polar pass the radial test errs in opposite ways."""
    phi = np.deg2rad(phi_deg)
    position = geo.ORBIT_RADIUS * np.array([np.cos(phi), 0.0, np.sin(phi)])
    velocity = np.sqrt(geo.MU / geo.ORBIT_RADIUS) * np.array([-np.sin(phi), 0.0, np.cos(phi)])
    target = geo.geodetic_to_earth_fixed(45.0, 0.0)
    up = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    assert ((position - target) @ up > 0.0) == visible
    assert ((position - target) @ target > 0.0) != visible

    def orbit(_):
        return earth_orientation @ position, earth_orientation @ velocity

    goal = goals_api.CoordinateFMCGoal(45.0, 0.0, fmc_level=1.2, constrain_roll=True)
    dcm, _ = _reference(goal, 0.0, orbit)
    off_nadir = geo.off_nadir_deg(orbit(0.0)[0], dcm[2])
    if visible:
        assert 30.0 < off_nadir < 45.0
    else:
        assert off_nadir < 1e-7


def test_elevated_target_follows_local_vertical(goals_api, earth_orientation) -> None:
    """Add geodetic altitude at the slowed sub-point in an inclined pass."""
    lat, lon, _ = _on_track_target(earth_orientation)
    height_km, level, t = 3.0, 2.0, 90.0
    goal = goals_api.CoordinateFMCGoal(lat, lon, height_km, level, constrain_roll=True)
    dcm, _ = _reference(goal, t)
    surface = geo.sub_point(t / level, earth_orientation)
    phi, lam = np.deg2rad(geo.geodetic_of_surface_point(surface))
    up = np.array([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)])
    aim = surface + 1000.0 * height_km * up
    position, _ = geo.circular_orbit(t)
    expected = geo.unit(geo.earth_fixed_to_inertial(t, earth_orientation) @ aim - position)
    assert np.linalg.norm(dcm[2] - expected) < 1e-7


def test_large_level_approaches_staring_at_the_target(
    goals_api, earth_orientation
) -> None:
    lat, lon, target = _on_track_target(earth_orientation)
    level = 1.0e6
    goal = goals_api.CoordinateFMCGoal(lat, lon, 0.0, level, constrain_roll=True)
    stare = goals_api.CoordinateGoal(lat, lon, 0.0, constrain_roll=True)
    start, end = _window_edges(goal)
    for t in np.linspace(start + 0.5, end - 0.5, 21):
        dcm, rate = _reference(goal, t)
        position, velocity = geo.circular_orbit(t)
        to_target = geo.unit(
            geo.earth_fixed_to_inertial(t, earth_orientation) @ target - position
        )
        # The footprint is within |t| * 7 km/s / n < 1 m of the target.
        assert geo.rotation_angle(dcm, geo.pointing_dcm(position, velocity, to_target)) < 5e-6
        stare_dcm, stare_rate = _reference(stare, t)
        assert geo.rotation_angle(dcm, stare_dcm) < 5e-6
        # The footprint still moves at v_ground / n, which turns the line of
        # sight at about 7 km/s / 1e6 / 500 km = 1.4e-8 rad/s.
        rate_gap: np.ndarray = rate - stare_rate
        assert np.abs(rate_gap).max() < 5e-8


def _check_rate_against_differences(goal: Any, t: float) -> None:
    """Compare the goal rate with differences of its attitude along the orbit."""
    geometry: Any = geo  # the closed-form geometry module is not annotated

    def attitude(offset: float, epoch_jd: float) -> np.ndarray:
        position, velocity = geometry.circular_orbit(t + offset)
        state = geometry.spacecraft_state(position, velocity)
        q = np.asarray(goal.reference(state, epoch_jd, RUNTIME)[0], dtype=float)
        return np.asarray(geometry.dcm_of_quaternion(q), dtype=float)

    def at(offset: float) -> np.ndarray:
        return attitude(offset, geo.EPOCH_JD + (t + offset) / 86400.0)

    epoch_jd = geo.EPOCH_JD + t / 86400.0
    position, velocity = geometry.circular_orbit(t)
    state = geometry.spacecraft_state(position, velocity)
    rate = np.asarray(goal.reference(state, epoch_jd, RUNTIME)[1], dtype=float)
    dcm = at(0.0)
    # Steps from 2**-17 day (0.66 s, inside the 1 s margin to the window edges)
    # keep every sampled Julian date exact.
    dcm_dot, _ = time_derivative(attitude, epoch_jd, log2_base_step_days=-17, num_steps=6)
    richardson = geometry.body_rate_from_dcms(dcm - dcm_dot, dcm, dcm + dcm_dot, 1.0)
    # Rates reach 0.014 rad/s. The reference is limited by the rounding of the
    # Earth-rotation angle (about 6e-12 rad, magnified about 13 times by the
    # line-of-sight geometry) over steps below a second: about 1e-8 rad/s by
    # its own error estimate, 6.5e-9 rad/s seen.
    np.testing.assert_allclose(rate, richardson, rtol=0.0, atol=2e-8)
    # The +-0.25 s difference the goal used before issue #882 is off by its
    # truncation error, up to 1e-7 rad/s at level 20.
    step = 0.25
    finite_difference = geometry.body_rate_from_dcms(at(-step), dcm, at(step), step)
    np.testing.assert_allclose(rate, finite_difference, atol=2e-7 + EPOCH_NOISE_RAD / step)


@pytest.mark.parametrize("level", (2.0, 5.0, 20.0))
def test_rate_is_the_derivative_of_the_attitude(
    goals_api, earth_orientation, level
) -> None:
    lat, lon, _ = _on_track_target(earth_orientation)
    goal = goals_api.CoordinateFMCGoal(lat, lon, 0.0, level, constrain_roll=True)
    start, end = _window_edges(goal)
    for t in list(np.linspace(start + 1.0, end - 1.0, 15)) + [start - 30.0, end + 30.0]:
        _check_rate_against_differences(goal, float(t))

    # Near nadir the footprint lags the sub-point at v_ground (1 - 1/n), seen
    # from height h: the pitch rate exceeds the nadir rate by v_ground (1 - 1/n) / h.
    _, rate = _reference(goal, 0.0)
    height = geo.ORBIT_RADIUS - np.linalg.norm(geo.sub_point(0.0, earth_orientation))
    ground_speed = np.linalg.norm(
        geo.sub_point(0.5, earth_orientation) - geo.sub_point(-0.5, earth_orientation)
    )
    expected = ground_speed / height * (1.0 - 1.0 / level)
    assert abs(rate[1]) - geo.MEAN_MOTION == pytest.approx(expected, rel=5e-3)
    assert rate[1] < 0.0


@pytest.mark.parametrize("max_off_nadir", (20.0, 45.0))
def test_window_closes_at_the_maximum_off_nadir_angle(
    goals_api, earth_orientation, max_off_nadir
) -> None:
    lat, lon, target = _on_track_target(earth_orientation)
    level = 5.0
    goal = goals_api.CoordinateFMCGoal(lat, lon, 0.0, level, max_off_nadir, constrain_roll=True)
    edges = _window_edges(goal)

    def expected_off_nadir(t):
        position, _ = geo.circular_orbit(t)
        return geo.off_nadir_deg(
            position, geo.line_of_sight(t, level, target, 0.0, earth_orientation)
        )

    for edge, outward in zip(edges, (-1.0, 1.0)):
        # The off-nadir angle grows at about 0.6 deg/s here; the edge is where
        # the expected angle reaches the maximum, to the 1 ms of the search.
        assert expected_off_nadir(edge) == pytest.approx(max_off_nadir, abs=2e-3)
        assert expected_off_nadir(edge + 0.01 * outward) > max_off_nadir
        position, _ = geo.circular_orbit(edge)
        dcm, _ = _reference(goal, edge)
        assert geo.off_nadir_deg(position, dcm[2]) == pytest.approx(
            max_off_nadir, abs=2e-3
        )
        # Outside the window the goal is nadir pointing with the nadir rate.
        for t in (edge + 0.01 * outward, edge + 5.0 * outward, edge + 400.0 * outward):
            dcm, rate = _reference(goal, t)
            assert geo.rotation_angle(dcm, _nadir_dcm(t)) < 1e-7
            np.testing.assert_allclose(rate, [0.0, -geo.MEAN_MOTION, 0.0], atol=1e-9)
    for t in np.linspace(edges[0], edges[1], 61):
        position, _ = geo.circular_orbit(t)
        dcm, _ = _reference(goal, t)
        assert geo.off_nadir_deg(position, dcm[2]) <= max_off_nadir + 1e-6


@pytest.mark.parametrize("level", (1.2, 5.0))
def test_line_of_sight_never_leaves_the_earth(
    goals_api, earth_orientation, level
) -> None:
    """With the angle limit out of the way (89.9 deg) the limb rules bound the pass.

    The goal is in its pass exactly when the target is above the satellite's
    horizon and the satellite is at least 1 deg above the horizon at the aim
    point. Every in-pass boresight meets the ground at the aim point.
    """
    lat, lon, target = _on_track_target(earth_orientation)
    goal = goals_api.CoordinateFMCGoal(lat, lon, 0.0, level, 89.9, constrain_roll=True)
    limb_deg = np.rad2deg(np.arcsin(geo.WGS84_A / geo.ORBIT_RADIUS))
    in_pass_count = 0
    largest = 0.0
    for t in np.arange(-450.0, 450.5, 2.5):
        position, _ = geo.circular_orbit(t)
        rotation = geo.earth_fixed_to_inertial(t, earth_orientation)
        dcm, _ = _reference(goal, t)
        target_elevation = geo.elevation_deg(rotation.T @ position, target)
        aim = geo.aim_point(t, level, target, 0.0, earth_orientation)
        elevation = geo.elevation_deg(rotation.T @ position, aim)
        expected_in_pass = target_elevation >= 0.0 and elevation >= 1.0
        clear_of_edges = abs(elevation - 1.0) > 0.05 and abs(target_elevation) > 0.05
        if clear_of_edges and abs(t) > 1.0:
            assert _in_pass(dcm, t) == expected_in_pass
        footprint = _footprint(dcm, t, earth_orientation)
        assert footprint is not None
        if _in_pass(dcm, t):
            in_pass_count += 1
            assert np.linalg.norm(footprint - aim) < 1.0
            angle = geo.off_nadir_deg(position, dcm[2])
            assert angle < limb_deg
            largest = max(largest, angle)
    assert in_pass_count > 100
    # Level 5 reaches the 1 deg elevation limit, about half a degree inside the limb.
    if level == 5.0:
        assert limb_deg - 0.6 < largest < limb_deg - 0.4


@pytest.mark.parametrize("fixed_roll", [True, False])
@pytest.mark.parametrize(
    ("radius", "phase_deg", "limit_deg", "tracking"),
    [
        (26_560_000.0, 65.0, 45.0, True),
        (26_560_000.0, -72.0, 45.0, True),
        (26_560_000.0, 72.0, 45.0, True),
        (26_560_000.0, 75.9, 45.0, True),
        (26_560_000.0, 72.0, 10.0, False),
        (26_560_000.0, 80.0, 45.0, False),
        (41_000_000.0, 72.0, 45.0, True),
        (42_200_000.0, 11.0, 45.0, True),
        (42_200_000.0, -75.0, 45.0, True),
        ((geo.MU / geo.EARTH_RATE**2) ** (1.0 / 3.0), 11.0, 45.0, False),
        (43_000_000.0, 72.0, 45.0, True),
    ],
)
def test_long_equatorial_pass(
    goals_api: Any,
    earth_orientation: np.ndarray,
    fixed_roll: bool,
    radius: float,
    phase_deg: float,
    limit_deg: float,
    tracking: bool,
) -> None:
    """Check the analytic boresight and its rate on both sides of synchronous altitude."""
    motion = np.sqrt(geo.MU / radius**3)
    phase = np.deg2rad(phase_deg)
    pole = earth_orientation[:, 2]
    position = earth_orientation @ (radius * np.array([np.cos(phase), np.sin(phase), 0.0]))
    velocity = motion * np.cross(pole, position)
    goal = goals_api.CoordinateFMCGoal(
        0.0, 0.0, fmc_level=5.0, max_off_nadir_deg=limit_deg, constrain_roll=fixed_roll
    )
    geometry: Any = geo  # the closed-form geometry module is not annotated
    q, rate = goal.reference(geometry.spacecraft_state(position, velocity), geo.EPOCH_JD, RUNTIME)
    frame = np.asarray(geometry.dcm_of_quaternion(q), dtype=float)

    # The target is at longitude zero. During tracking the footprint's
    # longitude and Earth-relative angular speed are both divided by five.
    divisor = 5.0 if tracking else 1.0
    angle = phase / divisor
    aim = earth_orientation @ (geo.WGS84_A * np.array([np.cos(angle), np.sin(angle), 0.0]))
    aim_rate = geo.EARTH_RATE + (motion - geo.EARTH_RATE) / divisor
    ray = aim - position
    ray_rate = aim_rate * np.cross(pole, aim) - velocity
    omega = np.cross(ray, ray_rate) / (ray @ ray)
    np.testing.assert_allclose(frame[2], ray / np.linalg.norm(ray), rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(rate, frame @ omega, rtol=0.0, atol=1e-12)


def test_target_on_the_far_side_gives_nadir_pointing(
    goals_api, earth_orientation
) -> None:
    lat, lon, _ = _on_track_target(earth_orientation)
    far_lon = lon + 180.0 if lon < 0.0 else lon - 180.0
    goal = goals_api.CoordinateFMCGoal(-lat, far_lon, 0.0, 5.0, constrain_roll=True)
    for t in (-300.0, 0.0, 300.0):
        dcm, rate = _reference(goal, t)
        assert geo.rotation_angle(dcm, _nadir_dcm(t)) < 1e-7
        np.testing.assert_allclose(rate, [0.0, -geo.MEAN_MOTION, 0.0], atol=1e-9)
