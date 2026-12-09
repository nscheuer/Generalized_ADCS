"""Star catalogues of every backend against an independent reading of CDS V/50.

The reference parses the bundled fixed-width file with its own column reader,
keeps RA/Dec in degrees, and measures angles with the haversine formula. It
never calls GenADCS code beyond locating the file.
"""

from __future__ import annotations

from importlib import import_module

import numpy as np
import pytest

from GenADCS.backends.python.environment.star_catalogue import bright_star_path

BACKENDS = ("python", "cpp", "rust")
EARTH_RADIUS = 6_378_137.0
MOON_RADIUS = 1_737_400.0


def _reference(max_vmag: float = 6.5) -> dict[str, np.ndarray]:
    hr, ra, dec, vmag = [], [], [], []
    with open(bright_star_path(), encoding="ascii") as source:
        for line in source:
            cols = (line[75:77], line[77:79], line[79:83], line[84:86], line[86:88],
                    line[88:90], line[102:107])
            if any(not c.strip() for c in cols):
                continue  # removed entries carry no position or magnitude
            h, m, s, d, dm, ds, v = (float(c) for c in cols)
            if v > max_vmag:
                continue
            hr.append(int(line[0:4]))
            ra.append(15.0 * (h + m / 60.0 + s / 3600.0))
            dec.append((-1.0 if line[83] == "-" else 1.0) * (d + dm / 60.0 + ds / 3600.0))
            vmag.append(v)
    return {"hr": np.array(hr), "ra": np.array(ra), "dec": np.array(dec), "vmag": np.array(vmag)}


def _separation_deg(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = (np.deg2rad(x) for x in (ra1, dec1, ra2, dec2))
    a = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.rad2deg(2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def _ra_dec_deg(v):
    v = np.asarray(v, dtype=float) / np.linalg.norm(v)
    return np.rad2deg(np.arctan2(v[1], v[0])), np.rad2deg(np.arcsin(v[2]))


@pytest.fixture(scope="module")
def reference() -> dict[str, np.ndarray]:
    return _reference()


@pytest.fixture(params=BACKENDS, scope="module")
def catalogue(request):
    environment = import_module(f"GenADCS.backends.{request.param}.environment")
    return environment.StarCatalogue.bright_star(6.5)


def test_catalogue_matches_reference_records(catalogue, reference) -> None:
    assert len(reference["hr"]) == 8404
    assert len(catalogue) == 8404
    order = np.lexsort((reference["hr"], reference["vmag"]))
    np.testing.assert_array_equal(catalogue.ids, reference["hr"][order])
    np.testing.assert_array_equal(catalogue.vmag, reference["vmag"][order])
    ra, dec = np.rad2deg(np.asarray(catalogue.ra)), np.rad2deg(np.asarray(catalogue.dec))
    sep = _separation_deg(ra, dec, reference["ra"][order], reference["dec"][order])
    assert sep.max() < 1e-9


def test_published_bright_stars(catalogue) -> None:
    # HR 2491 Sirius, 2326 Canopus, 7001 Vega: J2000 RA/Dec and V from V/50.
    published = {2491: (6, 45, 8.9, -16, 42, 58, -1.46), 2326: (6, 23, 57.1, -52, 41, 45, -0.72),
                 7001: (18, 36, 56.3, 38, 47, 1, 0.03)}
    ids = list(np.asarray(catalogue.ids))
    for hr, (h, m, s, d, dm, ds, v) in published.items():
        k = ids.index(hr)
        ra = 15 * (h + m / 60 + s / 3600)
        dec = np.sign(d) * (abs(d) + dm / 60 + ds / 3600)
        assert _separation_deg(*_ra_dec_deg(np.asarray(catalogue.directions)[k]), ra, dec) < 1e-9
        assert catalogue.vmag[k] == v


@pytest.mark.parametrize("backend", BACKENDS)
def test_default_table_stars_are_in_the_bright_star_catalogue(backend, reference) -> None:
    """Each of the 30 curated 0.2.2 stars lies within 0.01 deg of a V/50 star.

    Magnitudes agree to 0.15 with either the brightest V/50 record within
    0.1 deg or the combined magnitude of those records,
    m = -2.5 log10(sum 10^(-0.4 m_i)): the table gives the pair total for
    Alpha Centauri (-0.27) but the primary alone for Acrux (1.33), and the
    variables Betelgeuse and Antares differ by up to 0.13.
    """
    defaults = import_module(f"GenADCS.backends.{backend}.environment").StarCatalogue.default()
    assert len(defaults) == 30
    for direction, vmag in zip(np.asarray(defaults.directions), np.asarray(defaults.vmag)):
        sep = _separation_deg(*_ra_dec_deg(direction), reference["ra"], reference["dec"])
        assert sep.min() < 0.01
        near = reference["vmag"][sep < 0.1]
        combined = -2.5 * np.log10(np.sum(10.0 ** (-0.4 * near)))
        assert min(abs(combined - vmag), abs(near.min() - vmag)) < 0.15


def test_visible_counts_match_brute_force(catalogue, reference) -> None:
    rng = np.random.default_rng(20261208)
    worst = 0
    for _ in range(200):
        boresight = rng.normal(size=3)
        radius = rng.uniform(6.6e6, 4.2e7)
        position = rng.normal(size=3)
        position *= radius / np.linalg.norm(position)
        moon = rng.normal(size=3)
        moon *= rng.uniform(3.6e8, 4.1e8) / np.linalg.norm(moon)
        fov = np.deg2rad(rng.uniform(1.0, 20.0))
        b_ra, b_dec = _ra_dec_deg(boresight)
        n_ra, n_dec = _ra_dec_deg(-position)
        m_ra, m_dec = _ra_dec_deg(moon)
        in_fov = _separation_deg(b_ra, b_dec, reference["ra"], reference["dec"]) <= np.rad2deg(fov)
        earth = _separation_deg(n_ra, n_dec, reference["ra"], reference["dec"]) < np.rad2deg(
            np.arcsin(EARTH_RADIUS / radius))
        hidden = _separation_deg(m_ra, m_dec, reference["ra"], reference["dec"]) < np.rad2deg(
            np.arcsin(MOON_RADIUS / np.linalg.norm(moon)))
        expected = int(np.sum(in_fov & ~earth & ~hidden))
        assert catalogue.count_visible_stars(boresight, fov, position, moon) == expected
        assert len(catalogue.visible_stars(boresight, fov, position, moon)) == expected
        worst = max(worst, expected)
    assert worst > 50  # the draws include rich fields, not just empty sky
