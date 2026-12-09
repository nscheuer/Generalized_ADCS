from collections import Counter
from typing import cast

import numpy as np
import pytest
from numpy.typing import ArrayLike

from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.state.orbital_state import OrbitalState

JD = 2451545.0


class CountingEphemeris(EphemerisModel):
    def __init__(self) -> None:
        self.calls: Counter[tuple[int, float]] = Counter()

    def position(self, body_id: int, epoch_jd: float) -> np.ndarray:
        self.calls[(body_id, epoch_jd)] += 1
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


def test_keplerian_fields_and_unimplemented_cartesian_conversion() -> None:
    orbit = OrbitalState.from_keplerian(7000, 0.01, 0.2, 0.3, 0.4, 0.5, JD)
    elements_attribute = "_keplerian_elements"
    elements = cast(tuple[float, ...] | None, getattr(orbit, elements_attribute))
    assert elements == (7000, 0.01, 0.2, 0.3, 0.4, 0.5)
    position_attribute, velocity_attribute = "_position", "_velocity"
    assert getattr(orbit, position_attribute) is None
    assert getattr(orbit, velocity_attribute) is None
    for name in ("position", "velocity"):
        with pytest.raises(
            NotImplementedError, match="Keplerian to Cartesian conversion"
        ):
            getattr(orbit, name)


def test_body_positions_are_cached_per_input_and_ephemeris_is_called_once_per_key() -> None:
    ephemeris = CountingEphemeris()
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD, ephemeris)
    first = orbit.sun_position
    assert orbit.body_position("sun") is first
    assert orbit.body_position("SUN") is not first
    assert ephemeris.calls[(0, JD)] == 2
    assert orbit.earth_position[0] == 1
    assert orbit.moon_position[0] == 2
    assert orbit.body_position(1)[0] == 1
    assert ephemeris.calls[(1, JD)] == 2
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
    np.testing.assert_array_equal(orbit.body_position(body)[0], body_id)


def test_cache_key_tracks_original_input_and_reuses_same_key() -> None:
    ephemeris = CountingEphemeris()
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD, ephemeris)
    a = orbit.body_position("earth")
    assert orbit.body_position("earth") is a
    b = orbit.body_position(1)
    assert b is not a
    assert sum(ephemeris.calls.values()) == 2


def test_cache_is_not_invalidated_when_time_or_ephemeris_changes() -> None:
    first, second = CountingEphemeris(), CountingEphemeris()
    orbit = OrbitalState.from_cartesian([0, 0, 0], [0, 0, 0], JD, first)
    cached = orbit.sun_position
    orbit.julian_date += 10
    orbit.ephemeris = second
    assert orbit.sun_position is cached
    assert sum(first.calls.values()) == 1 and not second.calls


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
    assert orbit.body_position(1.9)[0] == 1  # pyright: ignore[reportArgumentType] -- verifies runtime integer coercion beyond the declared API type.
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
