import math
from typing import Any

import numpy as np
import pytest

JD = 2451545.0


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


MU = 3.986004418e14
TWO_PI = 2.0 * math.pi


def _angle_error(actual: float, expected: float) -> float:
    return abs(math.remainder(actual - expected, TWO_PI))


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
    np.testing.assert_array_equal(first, [0, JD, 0])
    np.testing.assert_array_equal(orbit.earth_position, [1, JD, 0])
    np.testing.assert_array_equal(orbit.moon_position, [2, JD, 0])
    assert orbit.body_position("sun") is first
    assert len(ephemeris.calls) == 3


def test_missing_ephemeris_and_unknown_body(state_backend: Any) -> None:
    orbit = state_backend.OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD)
    with pytest.raises(ValueError):
        _ = orbit.sun_position
    orbit.ephemeris = Ephemeris()
    with pytest.raises(KeyError):
        orbit.body_position("pluto")
