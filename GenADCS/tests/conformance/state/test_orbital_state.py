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


def test_keplerian_cartesian_access_reports_missing_conversion(state_backend: Any) -> None:
    orbit = state_backend.OrbitalState.from_keplerian(
        7000, 0.01, 0.2, 0.3, 0.4, 0.5, JD
    )
    if state_backend.__name__.endswith(".rust.state"):
        for field in ("position", "velocity"):
            vec = getattr(orbit, field)
            assert vec.shape == (3,)
            assert np.all(np.isfinite(vec))
    else:
        for field in ("position", "velocity"):
            with pytest.raises(
                Exception, match="Keplerian to Cartesian conversion is not implemented"
            ):
                getattr(orbit, field)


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
