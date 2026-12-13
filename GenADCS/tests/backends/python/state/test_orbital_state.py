import math
from collections import Counter
from typing import cast

import numpy as np
import pytest
from numpy.typing import ArrayLike

from GenADCS.backends.python.environment.ephemeris import DE421, EphemerisModel
from GenADCS.backends.python.state.orbital_state import (
    OrbitalState,
    keplerian_to_cartesian,
)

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


class CountingEphemeris(EphemerisModel):
    def __init__(self) -> None:
        self.calls: Counter[int] = Counter()

    def position(self, body_id: int, epoch_jd: float) -> np.ndarray:
        self.calls[body_id] += 1
        return np.array([float(body_id), epoch_jd, 0.0])


def test_cartesian_values_are_validated_converted_and_detached() -> None:
    source = np.array([1, 2, 3], dtype=np.float32)
    orbit = OrbitalState.from_cartesian(source, [4, 5, 6], JD)
    assert orbit.julian_date == JD
    assert orbit.position.dtype == np.float64
    assert orbit.position.flags.c_contiguous
    source[0] = 99
    np.testing.assert_array_equal(orbit.position, [1, 2, 3])
    np.testing.assert_array_equal(orbit.velocity, [4, 5, 6])


@pytest.mark.parametrize("date", [np.nan, np.inf, -np.inf])
def test_rejects_nonfinite_date(date: float) -> None:
    with pytest.raises(ValueError, match="julian_date must be finite"):
        OrbitalState([0, 0, 0], [0, 0, 0], date)


@pytest.mark.parametrize("bad", [[1, 2], [[1, 2, 3]], [1, np.nan, 3]])
def test_rejects_invalid_position_and_velocity(bad: ArrayLike) -> None:
    for position, velocity, name in (
        (bad, [0, 0, 0], "position"),
        ([0, 0, 0], bad, "velocity"),
    ):
        with pytest.raises(ValueError, match=f"{name} must be a finite 3-vector"):
            OrbitalState(position, velocity, JD)


MU = 3.986004415e14


def _angle_error(actual: float, expected: float) -> float:
    return abs(math.remainder(actual - expected, 2.0 * math.pi))


def test_keplerian_fields_are_stored_and_converted_to_cartesian() -> None:
    a, e, inc = 7.0e6, 0.01, 0.2
    orbit = OrbitalState.from_keplerian(a, e, inc, 0.3, 0.4, 0.5, JD)
    elements_attribute = "_keplerian_elements"
    elements = cast(tuple[float, ...] | None, getattr(orbit, elements_attribute))
    assert elements == (a, e, inc, 0.3, 0.4, 0.5)
    position_attribute, velocity_attribute = "_position", "_velocity"
    assert getattr(orbit, position_attribute) is None
    assert getattr(orbit, velocity_attribute) is None
    r, v = orbit.position, orbit.velocity
    # Vis-viva, angular momentum and inclination as independent references.
    assert np.dot(v, v) == pytest.approx(MU * (2.0 / np.linalg.norm(r) - 1.0 / a), rel=1e-13)
    h = np.cross(r, v)
    assert np.linalg.norm(h) == pytest.approx(math.sqrt(MU * a * (1.0 - e * e)), rel=1e-13)
    assert math.acos(h[2] / np.linalg.norm(h)) == pytest.approx(inc, abs=1e-12)
    # Radius from the conic equation r = p / (1 + e cos nu).
    assert np.linalg.norm(r) == pytest.approx(a * (1 - e * e) / (1 + e * math.cos(0.5)), rel=1e-14)


def test_keplerian_to_cartesian_closed_form_circular_orbits() -> None:
    a = 7.0e6
    vc = math.sqrt(MU / a)
    equatorial = OrbitalState.from_keplerian(a, 0.0, 0.0, 0.0, 0.0, 0.0, JD)
    np.testing.assert_allclose(equatorial.position, [a, 0, 0], atol=1e-6)
    np.testing.assert_allclose(equatorial.velocity, [0, vc, 0], atol=1e-9)
    polar = OrbitalState.from_keplerian(a, 0.0, math.pi / 2, math.pi / 2, 0.0, 0.0, JD)
    np.testing.assert_allclose(polar.position, [0, a, 0], atol=1e-6)
    np.testing.assert_allclose(polar.velocity, [0, 0, vc], atol=1e-9)


@pytest.mark.parametrize(
    "elements,message",
    [
        ((7e6, -0.1, 0, 0, 0, 0), "eccentricity must be non-negative"),
        ((7e6, 1.0, 0, 0, 0, 0), "positive semi-latus rectum"),
        ((-7e6, 2.0, 0, 0, 0, math.pi), "true_anomaly is out of bounds"),
    ],
)
def test_invalid_elements_raise_on_cartesian_access(
    elements: tuple[float, ...], message: str
) -> None:
    orbit = OrbitalState.from_keplerian(*elements, JD)
    for name in ("position", "velocity"):
        with pytest.raises(ValueError, match=message):
            getattr(orbit, name)


def test_state_without_vectors_or_elements_reports_it() -> None:
    with pytest.raises(ValueError, match="neither Cartesian vectors nor Keplerian"):
        _ = OrbitalState(None, None, JD).position


def _circular(radius: float, angle: float, direction: float) -> OrbitalState:
    """Equatorial circular state at polar angle ``angle``, moving with sign ``direction``."""
    vc = math.sqrt(MU / radius)
    return OrbitalState.from_cartesian(
        [radius * math.cos(angle), radius * math.sin(angle), 0.0],
        [-direction * vc * math.sin(angle), direction * vc * math.cos(angle), 0.0],
        JD,
    )


@pytest.mark.parametrize("theta", [0.0, 0.7, 2.5, 4.0, 6.0])
def test_to_keplerian_circular_equatorial_uses_true_longitude(theta: float) -> None:
    a = 7.0e6
    prograde = _circular(a, theta, 1.0).to_keplerian()
    assert prograde[0] == pytest.approx(a, rel=1e-13)
    assert prograde[1] < 1e-12
    assert prograde[2:5] == (0.0, 0.0, 0.0)
    assert _angle_error(prograde[5], theta) < 1e-12
    # Retrograde: true longitude measured in the direction of motion (clockwise).
    retrograde = _circular(a, -theta, -1.0).to_keplerian()
    assert retrograde[2] == pytest.approx(math.pi, abs=1e-15)
    assert retrograde[3:5] == (0.0, 0.0)
    assert _angle_error(retrograde[5], theta) < 1e-12


@pytest.mark.parametrize("u", [0.0, 0.4, 2.0, 5.5])
def test_to_keplerian_inclined_circular_uses_argument_of_latitude(u: float) -> None:
    a = 7.0e6
    vc = math.sqrt(MU / a)
    # Polar orbit with its ascending node on +x: h points along -y.
    orbit = OrbitalState.from_cartesian(
        [a * math.cos(u), 0.0, a * math.sin(u)],
        [-vc * math.sin(u), 0.0, vc * math.cos(u)],
        JD,
    )
    sma, ecc, inc, node, argp, nu = orbit.to_keplerian()
    assert sma == pytest.approx(a, rel=1e-13)
    assert ecc < 1e-12
    assert inc == pytest.approx(math.pi / 2, abs=1e-15)
    assert node == 0.0 and argp == 0.0
    assert _angle_error(nu, u) < 1e-12


@pytest.mark.parametrize("varpi", [0.0, 1.0, 3.5])
def test_to_keplerian_elliptic_equatorial_uses_longitude_of_periapsis(varpi: float) -> None:
    a, e = 8.0e6, 0.2
    rp = a * (1.0 - e)
    vp = math.sqrt(MU / (a * (1.0 - e * e))) * (1.0 + e)
    # State at periapsis, periapsis direction at polar angle varpi (prograde).
    prograde = OrbitalState.from_cartesian(
        [rp * math.cos(varpi), rp * math.sin(varpi), 0.0],
        [-vp * math.sin(varpi), vp * math.cos(varpi), 0.0],
        JD,
    ).to_keplerian()
    assert prograde[0] == pytest.approx(a, rel=1e-13)
    assert prograde[1] == pytest.approx(e, rel=1e-13)
    assert prograde[2] == 0.0 and prograde[3] == 0.0
    assert _angle_error(prograde[4], varpi) < 1e-12
    assert _angle_error(prograde[5], 0.0) < 1e-12
    # Retrograde: periapsis at polar angle -varpi, longitude measured clockwise.
    retrograde = OrbitalState.from_cartesian(
        [rp * math.cos(varpi), -rp * math.sin(varpi), 0.0],
        [-vp * math.sin(varpi), -vp * math.cos(varpi), 0.0],
        JD,
    ).to_keplerian()
    assert retrograde[2] == pytest.approx(math.pi, abs=1e-15)
    assert retrograde[3] == 0.0
    assert _angle_error(retrograde[4], varpi) < 1e-12
    assert _angle_error(retrograde[5], 0.0) < 1e-12


def test_to_keplerian_general_orbit_matches_conserved_quantities() -> None:
    r = np.array([6.8e6, 1.2e6, -0.9e6])
    v = np.array([-1.1e3, 6.9e3, 2.3e3])
    sma, ecc, inc, _, _, nu = OrbitalState.from_cartesian(r, v, JD).to_keplerian()
    h = np.cross(r, v)
    rn = float(np.linalg.norm(r))
    assert sma == pytest.approx(1.0 / (2.0 / rn - np.dot(v, v) / MU), rel=1e-13)
    assert ecc == pytest.approx(math.sqrt(1.0 - np.dot(h, h) / (MU * sma)), rel=1e-12)
    assert inc == pytest.approx(math.acos(h[2] / np.linalg.norm(h)), abs=1e-14)
    p = np.dot(h, h) / MU
    assert rn == pytest.approx(p / (1.0 + ecc * math.cos(nu)), rel=1e-12)
    # Radial velocity sign picks the half-orbit: r.v > 0 after periapsis.
    assert (np.dot(r, v) > 0) == (0.0 < nu < math.pi)


def test_to_keplerian_custom_mu_and_keyword_only() -> None:
    orbit = _circular(7.0e6, 0.0, 1.0)
    # The same state about a body with 4 mu is bound with a = r / (2 - 1/4).
    assert orbit.to_keplerian(mu=4 * MU)[0] == pytest.approx(7.0e6 / 1.75, rel=1e-13)
    with pytest.raises(TypeError):
        orbit.to_keplerian(MU)  # pyright: ignore[reportCallIssue] -- mu is keyword-only.


@pytest.mark.parametrize(
    "position,velocity,mu,message",
    [
        ([7e6, 0, 0], [3e3, 0, 0], MU, "radial state"),
        ([7e6, 0, 0], [0, math.sqrt(2 * MU / 7e6), 0], MU, "bound orbit"),
        ([7e6, 0, 0], [0, 1.2e4, 0], MU, "bound orbit"),
        ([0, 0, 0], [0, 7.5e3, 0], MU, "position must be nonzero"),
        ([7e6, 0, 0], [0, 7.5e3, 0], 0.0, "gravitational parameter"),
        ([7e6, 0, 0], [0, 7.5e3, 0], -MU, "gravitational parameter"),
        ([7e6, 0, 0], [0, 7.5e3, 0], math.nan, "gravitational parameter"),
    ],
)
def test_to_keplerian_rejects_unbound_and_degenerate_states(
    position: list[float], velocity: list[float], mu: float, message: str
) -> None:
    orbit = OrbitalState.from_cartesian(position, velocity, JD)
    with pytest.raises(ValueError, match=message):
        orbit.to_keplerian(mu=mu)


def test_body_positions_are_cached_per_input_and_ephemeris_is_called_once_per_key() -> None:
    ephemeris = CountingEphemeris()
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD, ephemeris)
    first = orbit.sun_position
    assert orbit.body_position("sun") is first
    assert orbit.body_position("SUN") is not first
    assert ephemeris.calls[0] == 2
    assert orbit.earth_position[0] == 1000
    assert orbit.moon_position[0] == 2000
    assert orbit.body_position(1)[0] == 1000
    assert ephemeris.calls[1] == 2
    cache_attribute = "_body_positions"
    cached_positions = cast(dict[object, np.ndarray], getattr(orbit, cache_attribute))
    assert len(cached_positions) == 5


def test_missing_ephemeris_and_unknown_body() -> None:
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD)
    with pytest.raises(ValueError, match="ephemeris must be configured"):
        _ = orbit.sun_position
    orbit.ephemeris = CountingEphemeris()
    with pytest.raises(KeyError):
        orbit.body_position("pluto")


@pytest.mark.parametrize(
    "body,body_id",
    [("sun", 0), ("SUN", 0), ("earth", 1), ("moon", 2), (0, 0), (1, 1), (2, 2)],
)
def test_body_identifier_forms(body: str | int, body_id: int) -> None:
    ephemeris = CountingEphemeris()
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD, ephemeris)
    np.testing.assert_array_equal(orbit.body_position(body)[0], 1000 * body_id)


def test_cache_key_tracks_original_input_and_reuses_same_key() -> None:
    ephemeris = CountingEphemeris()
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD, ephemeris)
    a = orbit.body_position("earth")
    assert orbit.body_position("earth") is a
    b = orbit.body_position(1)
    assert b is not a
    assert sum(ephemeris.calls.values()) == 2


def test_cache_is_invalidated_when_time_or_ephemeris_changes() -> None:
    first, second = CountingEphemeris(), CountingEphemeris()
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD, first)
    cached = orbit.sun_position
    assert orbit.sun_position is cached
    orbit.julian_date += 10
    moved = orbit.sun_position
    assert moved is not cached
    assert moved[1] - cached[1] == pytest.approx(10 * 1000, abs=1e-5)
    assert orbit.sun_position is moved
    assert first.calls[0] == 2
    orbit.ephemeris = second
    assert orbit.sun_position is not moved
    assert first.calls[0] == 2 and second.calls[0] == 1


def test_ephemeris_is_queried_at_tdb_and_result_is_converted_to_meters() -> None:
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD, CountingEphemeris())
    np.testing.assert_allclose(
        orbit.moon_position, [2000.0, 1000.0 * TDB_JD, 0.0], rtol=0, atol=1e-6
    )


@pytest.mark.parametrize("julian_date,sun,moon", REFERENCE_BODY_POSITIONS)
def test_de421_body_positions_match_skyfield_in_meters(
    julian_date: float, sun: tuple[float, ...], moon: tuple[float, ...]
) -> None:
    orbit = OrbitalState.from_cartesian([7e6, 0, 0], [0, 7.5e3, 0], julian_date, DE421())
    assert np.linalg.norm(orbit.sun_position - sun) < SUN_TOLERANCE_M
    assert np.linalg.norm(orbit.body_position("sun") - sun) < SUN_TOLERANCE_M
    assert np.linalg.norm(orbit.moon_position - moon) < MOON_TOLERANCE_M
    np.testing.assert_array_equal(orbit.earth_position, np.zeros(3))


def test_position_and_velocity_assignments_are_not_revalidated() -> None:
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD)
    position_attribute, velocity_attribute = "_position", "_velocity"
    setattr(orbit, position_attribute, [1, 2])
    setattr(orbit, velocity_attribute, [np.nan])
    position = cast(list[int], getattr(orbit, position_attribute))
    velocity = cast(list[float], getattr(orbit, velocity_attribute))
    assert position == [1, 2]
    assert np.isnan(velocity[0])


def test_body_ids_accept_int_coercible_values_and_key_errors_are_preserved() -> None:
    ephemeris = CountingEphemeris()
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD, ephemeris)
    assert orbit.body_position(1.9)[0] == 1000  # pyright: ignore[reportArgumentType] -- verifies runtime integer coercion beyond the declared API type.
    with pytest.raises(KeyError):
        orbit.body_position("pluto")


def test_slots_and_constructor_defaults() -> None:
    orbit = OrbitalState(None, None, JD)
    elements_attribute = "_keplerian_elements"
    assert orbit.ephemeris is None and getattr(orbit, elements_attribute) is None
    with pytest.raises(AttributeError):
        orbit.extra = True  # pyright: ignore[reportAttributeAccessIssue]


# Skyfield 1.55 EarthSatellite.at GCRS position [m] of SGP4-VER case 00005 at
# its epoch (see tests/conformance/propagation/generate_sgp4_reference.py).
_TLE_00005 = (
    "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
    "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
)
_SKYFIELD_00005_M = np.array([7022312.4694, -1400849.3105, -110.8066])


def test_from_tle_samples_sgp4_at_the_epoch_in_gcrf() -> None:
    orbit = OrbitalState.from_tle(*_TLE_00005)
    assert orbit.julian_date == pytest.approx(2451723.28495062, abs=1e-9)
    tolerance = 0.17 * np.pi / 648000.0 * np.linalg.norm(_SKYFIELD_00005_M) + 1.0
    assert np.linalg.norm(orbit.position - _SKYFIELD_00005_M) < tolerance
    later = OrbitalState.from_tle(*_TLE_00005, julian_date=orbit.julian_date + 0.5)
    assert later.julian_date == orbit.julian_date + 0.5
    with pytest.raises(ValueError, match="checksum"):
        OrbitalState.from_tle(_TLE_00005[0][:68] + "4", _TLE_00005[1])


def test_to_tle_formats_osculating_elements_like_022() -> None:
    line1, line2 = OrbitalState.from_tle(*_TLE_00005).to_tle(satellite_number=5)
    assert line1.startswith(
        "1 00005U 00000A   00179.78495062  .00000000  00000-0  00000-0 0  999"
    )
    assert line2.startswith("2 00005 ")
    assert len(line1) == len(line2) == 69
    with pytest.raises(ValueError, match="classification"):
        OrbitalState.from_tle(*_TLE_00005).to_tle(classification="X")
