"""Python star catalogue against hand geometry and published catalogue entries."""

import numpy as np
import pytest

from GenADCS.backends.python.environment import StarCatalogue
from GenADCS.backends.python.environment.star_catalogue import MOON_RADIUS_M

DEG = np.pi / 180.0


def direction(ra_deg, dec_deg):
    ra, dec = ra_deg * DEG, dec_deg * DEG
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def rotated(degrees):
    """+X rotated by ``degrees`` about +Y toward -Z (explicit hand rotation)."""
    a = degrees * DEG
    return np.array([np.cos(a), 0.0, -np.sin(a)])


def test_sorted_brightest_first_and_normalised():
    c = StarCatalogue([[2, 0, 0], [0, 3, 0], [0, 0, 4]], [1.0, -1.0, 1.0], [7, 5, 3], ["a", "b", "c"])
    assert c.ids.tolist() == [5, 3, 7]
    assert c.names == ["b", "c", "a"]
    np.testing.assert_array_equal(c.directions[0], [0.0, 1.0, 0.0])
    assert c.source is None
    with pytest.raises(ValueError):
        StarCatalogue([[0, 0, 0]], [1.0])
    with pytest.raises(ValueError):
        StarCatalogue([[1, 0, 0]], [1.0, 2.0])


def test_default_catalogue_is_the_022_table():
    c = StarCatalogue.default()
    assert len(c) == 30 and c.source == {"kind": "default"}
    assert (c.ids[0], c.names[0], c.ids[-1]) == (32349, "Sirius", 746)
    np.testing.assert_allclose(c.directions[0], direction(101.287, -16.716), atol=1e-15)


def test_bright_star_catalogue_counts_and_published_entries():
    c = StarCatalogue.bright_star()
    assert len(c) == 8404
    assert c.source == {"kind": "bright_star", "max_vmag": 6.5}
    assert len(StarCatalogue.bright_star(None)) == 9096
    # HR 2491 Sirius 06h45m08.9s -16d42m58s, Vmag -1.46; HR 2326 Canopus next.
    assert (c.ids[0], c.vmag[0], c.ids[1]) == (2491, -1.46, 2326)
    np.testing.assert_allclose(
        c.directions[0],
        direction(15 * (6 + 45 / 60 + 8.9 / 3600), -(16 + 42 / 60 + 58 / 3600)),
        atol=1e-15,
    )
    assert c.vmag[list(c.ids).index(7001)] == 0.03  # Vega
    np.testing.assert_allclose(c.ra[0], 15 * (6 + 45 / 60 + 8.9 / 3600) * DEG, atol=1e-14)
    with pytest.raises(FileNotFoundError):
        StarCatalogue.bright_star(path="missing.dat")


def test_field_of_view_and_earth_and_moon_discs():
    c = StarCatalogue([rotated(0.0), rotated(4.9), rotated(5.1)], [1.0, 2.0, 3.0])
    b = [1.0, 0.0, 0.0]
    assert c.visible_stars(b, 5 * DEG).tolist() == [0, 1]
    # At 7000 km on -X the Earth (angular radius 65.67 deg) covers +X.
    assert c.visible_stars(b, 5 * DEG, position=[-7.0e6, 0, 0]).size == 0
    assert c.count_visible_stars(b, 5 * DEG, position=[7.0e6, 0, 0]) == 2
    # Moon at 384,400 km: angular radius asin(1737.4/384400) = 0.259 deg.
    near = StarCatalogue([rotated(0.2), rotated(0.3)], [1.0, 2.0])
    assert near.visible_stars(b, 5 * DEG, moon=[3.844e8, 0, 0]).tolist() == [1]
    assert np.rad2deg(np.arcsin(MOON_RADIUS_M / 3.844e8)) == pytest.approx(0.25896, abs=1e-5)


def test_sky_queries_wrap_right_ascension():
    c = StarCatalogue([direction(359, 0), direction(1, 10), direction(180, -30)], [1.0, 2.0, 3.0])
    assert c.stars_in_region(358 * DEG, 2 * DEG, -5 * DEG, 15 * DEG).tolist() == [0, 1]
    assert c.load_sky_swath(358 * DEG, 2 * DEG, -5 * DEG, 5 * DEG).tolist() == [0]
    assert c.stars_in_cone([1, 0, 0], 11 * DEG).tolist() == [0, 1]
    assert c.stars_in_cone([1, 0, 0], 11 * DEG, max_vmag=1.5).tolist() == [0]
    with pytest.raises(ValueError):
        c.stars_in_region(0.0, 1.0, 0.5, 0.1)
