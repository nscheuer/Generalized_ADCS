import math
from importlib import import_module
from typing import Any

import numpy as np
import pytest

JD = 2451545.0
# Earth-centered geometric DE421 positions [m] at UTC epochs, from skyfield 1.55
# (``(planets[body] - planets["earth"]).at(ts.utc(...))``), which agrees with a
# direct jplephem 2.24 evaluation at the same TDB to 3e-5 m.
# Columns: UTC Julian date, Sun position, Moon position.
REFERENCE_BODY_POSITIONS = (
    (  # 2000-01-01 12:00:00 UTC
        2451545.0,
        (26500945939.68152, -132757095281.54182, -57556578789.70814),
        (-291567077.19938827, -266759581.68177307, -76121826.45191997),
    ),
    (  # 2015-06-30 18:00:00 UTC
        2457204.25,
        (-22285898657.654213, 138029481012.1382, 59838149107.21806),
        (-58343186.8047826, -356029118.214339, -119190499.97474998),
    ),
    # The following UTC labels bracket a leap second, two SI seconds apart.
    (  # 2016-12-31 23:59:59 UTC
        2457754.5 - 1.0 / 86400.0,
        (26871820508.664608, -132697694463.87416, -57525509704.57415),
        (259678299.60221955, -273641047.965989, -103931785.1779669),
    ),
    (  # 2017-01-01 00:00:00 UTC
        2457754.5,
        (26871880071.952557, -132697684259.5686, -57525505283.458565),
        (259679752.401597, -273639709.2591075, -103931387.81262797),
    ),
    (  # 2020-03-20 03:45:00 UTC
        2458928.65625,
        (148985362475.2461, -656327978.8272297, -285229385.91299105),
        (273436922.1352041, -258089786.05053458, -135914068.99482548),
    ),
    (  # 2024-10-02 18:45:00 UTC
        2460586.28125,
        (-147556178069.057, -23193103374.585884, -10053007870.017498),
        (-400717181.7148328, -61853935.99290773, -29230344.619490206),
    ),
    (  # 2030-12-21 06:00:00 UTC
        2462856.75,
        (-2651219005.301361, -135010952420.00002, -58523358776.15565),
        (-278614822.4926819, -211377848.77574444, -107956429.93348092),
    ),
)
# One float64 step of a TDB Julian date is 40 microseconds: 1.2 m of Sun motion
# and 0.04 m of Moon motion. Evaluating at UTC instead of TDB moves the Sun by
# about 2000 km and the Moon by about 70 km.
SUN_TOLERANCE_M = 10.0
MOON_TOLERANCE_M = 1.0
# TDB - UTC at JD 2451545.0 UTC (skyfield): 32 leap seconds + 32.184 s - 0.1 ms.
TDB_JD = JD + 64.18390426 / 86400.0


class Ephemeris:
    def __init__(self) -> None:
        self.calls: list[tuple[int, float]] = []

    def position(self, body: int, date: float) -> np.ndarray:
        self.calls.append((body, date))
        return np.array([body, date, 0.0])


def test_cartesian_values_and_date(state_backend: Any) -> None:
    orbit = state_backend.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], JD)
    np.testing.assert_array_equal(orbit.position, [7e6, 0, 0])
    np.testing.assert_array_equal(orbit.velocity, [0, 7500, 0])
    assert orbit.julian_date == JD


@pytest.mark.parametrize("date", (np.inf, -np.inf, np.nan))
def test_nonfinite_date_rejected(state_backend: Any, date: float) -> None:
    with pytest.raises(ValueError):
        state_backend.OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], date)


@pytest.mark.parametrize("vector", ([1, 2], [np.nan, 0, 0], [[1, 2, 3]]))
def test_invalid_vectors_rejected(state_backend: Any, vector: Any) -> None:
    with pytest.raises(ValueError):
        state_backend.OrbitalState.from_cartesian(vector, [0, 0, 0], JD)
    with pytest.raises(ValueError):
        state_backend.OrbitalState.from_cartesian([0, 0, 0], vector, JD)


MU = 3.986004415e14
TWO_PI = 2.0 * math.pi


def _angle_error(actual: float, expected: float) -> float:
    return abs(math.remainder(actual - expected, TWO_PI))


@pytest.mark.parametrize("angle", (-5e-10, -1e-17, 0.0, 5e-10))
def test_circular_longitude_at_wrap(state_backend: Any, angle: float) -> None:
    # For a prograde circular equatorial orbit the true longitude is atan2(y, x).
    radius = 7.0e6
    speed = math.sqrt(MU / radius)
    c, s = math.cos(angle), math.sin(angle)
    position = [radius * c, radius * s, 0.0]
    velocity = [-speed * s, speed * c, 0.0]
    orbit = state_backend.OrbitalState.from_cartesian(position, velocity, JD)
    elements = orbit.to_keplerian()
    assert 0.0 <= elements[5] < TWO_PI
    assert _angle_error(elements[5], angle) < 1e-14
    restored = state_backend.OrbitalState.from_keplerian(*elements, JD)
    np.testing.assert_allclose(restored.position, position, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(restored.velocity, velocity, rtol=0.0, atol=1e-9)


def test_keplerian_state_converts_to_cartesian(state_backend: Any) -> None:
    a, e, inc = 7.0e6, 0.01, 0.2
    orbit = state_backend.OrbitalState.from_keplerian(a, e, inc, 0.3, 0.4, 0.5, JD)
    r, v = np.asarray(orbit.position), np.asarray(orbit.velocity)
    assert r.shape == v.shape == (3,)
    # Vis-viva and |h| = sqrt(mu p) as independent references.
    assert np.dot(v, v) == pytest.approx(MU * (2 / np.linalg.norm(r) - 1 / a), rel=1e-13)
    h = np.cross(r, v)
    assert np.linalg.norm(h) == pytest.approx(math.sqrt(MU * a * (1 - e * e)), rel=1e-13)
    assert math.acos(h[2] / np.linalg.norm(h)) == pytest.approx(inc, abs=1e-12)


@pytest.mark.parametrize(
    "elements,message",
    [
        ((7e6, -0.1, 0, 0, 0, 0), "eccentricity must be non-negative"),
        ((7e6, 1.0, 0, 0, 0, 0), "positive semi-latus rectum"),
        ((-7e6, 2.0, 0, 0, 0, math.pi), "true_anomaly is out of bounds for orbit"),
    ],
)
def test_invalid_elements_report_the_same_error(
    state_backend: Any, elements: tuple[float, ...], message: str
) -> None:
    orbit = state_backend.OrbitalState.from_keplerian(*elements, JD)
    for field in ("position", "velocity"):
        with pytest.raises(ValueError, match=message):
            getattr(orbit, field)


REGULAR = [
    (a, e, i, node, argp, nu)
    for a in (7.0e6, 4.2e7)
    for e in (0.01, 0.5, 0.9, 0.99)
    for i in (0.3, math.pi / 2, 2.5)
    for node in (0.0, 2.0, 5.0)
    for argp in (0.5, 3.5)
    for nu in (0.0, 1.0, 3.0, 4.5)
]


@pytest.mark.parametrize("a,e,i,node,argp,nu", REGULAR[::7])
def test_regular_orbit_elements_round_trip(
    state_backend: Any, a: float, e: float, i: float, node: float, argp: float, nu: float
) -> None:
    out = state_backend.OrbitalState.from_keplerian(a, e, i, node, argp, nu, JD).to_keplerian()
    assert isinstance(out, tuple) and len(out) == 6
    assert out[0] == pytest.approx(a, rel=1e-12)
    assert out[1] == pytest.approx(e, rel=1e-12)
    for actual, expected in zip(out[2:], (i, node, argp, nu)):
        assert _angle_error(actual, expected) < 1e-10
    assert all(0.0 <= angle < TWO_PI for angle in out[3:])


def _expected_singular(
    e: float, i: float, node: float, argp: float, nu: float
) -> tuple[float, float, float] | None:
    """Closed-form (node, argp, nu) of the documented singular-orbit convention.

    ``None`` for near-singular inputs (e = 1e-10, i within 1e-10 of 0 or pi):
    there the split between the angles is ill-conditioned and only the state
    round trip is meaningful.
    """
    if e == 1e-10 or i in (1e-10, math.pi - 1e-10):
        return None
    circular, prograde, retrograde = e == 0.0, i == 0.0, i == math.pi
    if circular and prograde:
        return 0.0, 0.0, node + argp + nu  # true longitude
    if circular and retrograde:
        return 0.0, 0.0, argp + nu - node  # true longitude, clockwise
    if prograde:
        return 0.0, node + argp, nu  # longitude of periapsis
    if retrograde:
        return 0.0, argp - node, nu  # longitude of periapsis, clockwise
    if circular:
        return node, 0.0, argp + nu  # argument of latitude
    return None


SINGULAR = [
    (e, i, node, argp, nu)
    for e in (0.0, 1e-10, 1e-6)
    for i in (0.0, 1e-10, 0.3, math.pi - 1e-10, math.pi)
    for node in (0.0, 1.3)
    for argp in (0.0, 4.0)
    for nu in (0.2, 5.0)
    if e == 0.0 or i in (0.0, 1e-10, math.pi - 1e-10, math.pi)
]


@pytest.mark.parametrize("e,i,node,argp,nu", SINGULAR)
def test_singular_and_near_singular_orbits_round_trip_the_state(
    state_backend: Any, e: float, i: float, node: float, argp: float, nu: float
) -> None:
    a = 7.0e6
    start = state_backend.OrbitalState.from_keplerian(a, e, i, node, argp, nu, JD)
    elements = start.to_keplerian()
    again = state_backend.OrbitalState.from_keplerian(*elements, JD)
    np.testing.assert_allclose(again.position, start.position, rtol=0, atol=1e-6)
    np.testing.assert_allclose(again.velocity, start.velocity, rtol=0, atol=1e-9)
    assert elements[0] == pytest.approx(a, rel=1e-12)
    assert _angle_error(elements[2], i) < 1e-9
    expected = _expected_singular(e, i, node, argp, nu)
    if expected is not None:
        # e = 1e-6 is regular but the periapsis direction carries ~1e-10 rad of rounding.
        tolerance = 1e-9 if e == 0.0 else 1e-7
        for actual, reference in zip(elements[3:], expected):
            assert _angle_error(actual, reference) < tolerance


@pytest.mark.parametrize(
    "position,velocity,mu,message",
    [
        ([7e6, 0, 0], [3e3, 0, 0], MU, "Keplerian elements are undefined for a radial state"),
        ([7e6, 0, 0], [0, math.sqrt(2 * MU / 7e6), 0], MU, "classical elliptic elements require a bound orbit"),
        # At this radius escape speed rounds to a slightly negative energy.
        ([6778137, 0, 0], [0, math.sqrt(2 * MU / 6778137), 0], MU,
         "classical elliptic elements require a bound orbit"),
        ([7e6, 0, 0], [0, 1.2e4, 0], MU, "classical elliptic elements require a bound orbit"),
        ([0, 0, 0], [0, 7.5e3, 0], MU, "position must be nonzero"),
        ([7e6, 0, 0], [0, 7.5e3, 0], 0.0, "gravitational parameter must be positive and finite"),
        ([7e6, 0, 0], [0, 7.5e3, 0], math.inf, "gravitational parameter must be positive and finite"),
    ],
)
def test_to_keplerian_rejections_match(
    state_backend: Any, position: list[float], velocity: list[float], mu: float, message: str
) -> None:
    orbit = state_backend.OrbitalState.from_cartesian(position, velocity, JD)
    with pytest.raises(ValueError, match=message):
        orbit.to_keplerian(mu=mu)


def test_to_keplerian_resolves_a_weakly_bound_ellipse(state_backend: Any) -> None:
    # For mu = 1 and r = 2, escape speed is exactly 1. At periapsis with
    # speed 1 - d, 1 - e = 4d - 2d^2 and a = r / (1 - e).
    d = 2.0**-44
    orbit = state_backend.OrbitalState.from_cartesian([2, 0, 0], [0, 1 - d, 0], JD)
    a, e, *_ = orbit.to_keplerian(mu=1.0)
    gap = 4 * d - 2 * d**2
    assert a == pytest.approx(2 / gap, rel=1e-13)
    assert 1 - e == pytest.approx(gap, rel=1e-13, abs=0.0)


def test_to_keplerian_mu_is_keyword_only(state_backend: Any) -> None:
    orbit = state_backend.OrbitalState.from_cartesian(
        [7e6, 0, 0], [0, math.sqrt(MU / 7e6), 0], JD
    )
    assert orbit.to_keplerian()[0] == pytest.approx(7e6, rel=1e-13)
    assert orbit.to_keplerian(mu=4 * MU)[0] == pytest.approx(7e6 / 1.75, rel=1e-13)
    with pytest.raises(TypeError):
        orbit.to_keplerian(MU)


def test_ephemeris_body_properties_and_cache(state_backend: Any) -> None:
    ephemeris = Ephemeris()
    orbit = state_backend.OrbitalState.from_cartesian(
        [0, 0, 0], [0, 0, 0], JD, ephemeris
    )
    first = orbit.sun_position
    # The ephemeris is queried at TDB and returns km; the state returns meters.
    np.testing.assert_allclose(first, [0, 1000 * TDB_JD, 0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        orbit.earth_position, [1000, 1000 * TDB_JD, 0], rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        orbit.moon_position, [2000, 1000 * TDB_JD, 0], rtol=0, atol=1e-6
    )
    assert orbit.body_position("sun") is first
    assert [body for body, _ in ephemeris.calls] == [0, 1, 2]
    for _, date in ephemeris.calls:
        assert date == pytest.approx(TDB_JD, rel=0, abs=1e-9)


def test_body_position_cache_follows_epoch_and_ephemeris(state_backend: Any) -> None:
    first, second = Ephemeris(), Ephemeris()
    orbit = state_backend.OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD, first)
    cached = orbit.sun_position
    assert orbit.sun_position is cached
    orbit.julian_date = JD + 10
    moved = orbit.sun_position
    assert moved is not cached
    assert moved[1] - cached[1] == pytest.approx(10 * 1000, rel=0, abs=1e-5)
    assert orbit.sun_position is moved
    assert len(first.calls) == 2
    orbit.ephemeris = second
    assert orbit.sun_position is not moved
    assert len(first.calls) == 2 and len(second.calls) == 1


@pytest.mark.parametrize("julian_date,sun,moon", REFERENCE_BODY_POSITIONS)
def test_de421_body_positions_match_skyfield_in_meters(
    state_backend: Any,
    julian_date: float,
    sun: tuple[float, ...],
    moon: tuple[float, ...],
) -> None:
    environment = import_module(
        state_backend.__name__.rsplit(".", 1)[0] + ".environment"
    )
    orbit = state_backend.OrbitalState.from_cartesian(
        [7e6, 0, 0], [0, 7.5e3, 0], julian_date, environment.DE421()
    )
    assert np.linalg.norm(orbit.sun_position - sun) < SUN_TOLERANCE_M
    assert np.linalg.norm(orbit.body_position("sun") - sun) < SUN_TOLERANCE_M
    assert np.linalg.norm(orbit.moon_position - moon) < MOON_TOLERANCE_M
    np.testing.assert_array_equal(orbit.earth_position, np.zeros(3))


def test_missing_ephemeris_and_unknown_body(state_backend: Any) -> None:
    orbit = state_backend.OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD)
    with pytest.raises(ValueError):
        _ = orbit.sun_position
    orbit.ephemeris = Ephemeris()
    with pytest.raises(KeyError):
        orbit.body_position("pluto")
