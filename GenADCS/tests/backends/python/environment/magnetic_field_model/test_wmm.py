"""WMM2025 against NOAA's published test values and an independent ppigrf sum."""

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from GenADCS.backends.python.environment.magnetic_field_model.wmm import WMM
from GenADCS.backends.python.environment.magnetic_field_model.wmm.wmm import (
    decimal_year,
)
from GenADCS.backends.python.helpers.math.frames.conversions import (
    gcrf_to_ecef_matrix,
)
from GenADCS.backends.python.helpers.math.time.conversions import calendar_to_jd

# NOAA WMM2025 test values (WMM2025_TEST_VALUES.txt, published with the
# WMM2025 report): decimal year, height above the WGS84 ellipsoid [km],
# geodetic latitude and longitude [deg], X north, Y east, Z down [nT].
NOAA_TEST_VALUES = (
    (2025.0, 0.0, 80.0, 0.0, 6521.6, 145.9, 54791.5),
    (2025.0, 0.0, 0.0, 120.0, 39677.8, -109.6, -10580.2),
    (2025.0, 0.0, -80.0, 240.0, 6117.5, 15751.9, -52022.5),
    (2025.0, 100.0, 80.0, 0.0, 6216.0, 92.4, 52598.8),
    (2025.0, 100.0, 0.0, 120.0, 37688.6, -96.2, -10152.1),
    (2025.0, 100.0, -80.0, 240.0, 5907.6, 14780.3, -49540.7),
    (2027.5, 0.0, 80.0, 0.0, 6500.8, 294.5, 54869.4),
    (2027.5, 0.0, 0.0, 120.0, 39701.6, -167.4, -10381.8),
    (2027.5, 0.0, -80.0, 240.0, 6200.7, 15730.3, -51783.7),
    (2027.5, 100.0, 80.0, 0.0, 6196.7, 233.8, 52670.5),
    (2027.5, 100.0, 0.0, 120.0, 37711.5, -148.7, -9969.8),
    (2027.5, 100.0, -80.0, 240.0, 5984.0, 14760.1, -49317.7),
)
# UTC Julian dates of 2025.0 and 2027.5 (2027-07-02T12:00, half of 365 days).
UTC_JD = {2025.0: 2460676.5, 2027.5: 2461589.0}
COF = (
    Path(__file__).resolve().parents[5]
    / "kernels/environment/magnetic_field_model/wmm/WMM2025.COF"
)


def _geodetic_field_nt(
    height_km: float, lat_deg: float, lon_deg: float, jd: float
) -> np.ndarray:
    """WMM field at a WGS84 geodetic point as north, east, down [nT]."""
    a, f = 6378.137, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    ecef = 1000.0 * np.array(
        (
            (n + height_km) * np.cos(lat) * np.cos(lon),
            (n + height_km) * np.cos(lat) * np.sin(lon),
            (n * (1.0 - e2) + height_km) * np.sin(lat),
        )
    )
    # The model rotates GCRF to ECEF internally; the same rotation round-trips
    # the test point, so only the field model itself is compared.
    rotation = gcrf_to_ecef_matrix(jd, jd + 69.184 / 86400.0)
    b = rotation @ WMM().field(rotation.T @ ecef, jd) * 1e9
    north = np.array((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)))
    east = np.array((-np.sin(lon), np.cos(lon), 0.0))
    down = -np.array((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    return np.array((b @ north, b @ east, b @ down))


@pytest.mark.parametrize("year,height,lat,lon,x,y,z", NOAA_TEST_VALUES)
def test_wmm_matches_noaa_test_values(
    year: float, height: float, lat: float, lon: float, x: float, y: float, z: float
) -> None:
    got = _geodetic_field_nt(height, lat, lon, UTC_JD[year])
    # Published values are rounded to 0.1 nT.
    np.testing.assert_allclose(got, (x, y, z), rtol=0.0, atol=0.06)


def test_wmm_matches_independent_ppigrf_sum_in_leo(tmp_path: Path) -> None:
    """ppigrf sums the same NOAA coefficients with its own Legendre recursion,
    WGS84 conversion and time interpolation; yearly epochs make its linear
    interpolation equal WMM's secular variation."""
    pytest.importorskip("pandas")
    ppigrf = pytest.importorskip("ppigrf")
    rows = []
    for line in COF.read_text(encoding="ascii").splitlines()[1:]:
        values = line.split()
        if not values or values[0].startswith("999"):
            break
        n, m = int(values[0]), int(values[1])
        g, h, gd, hd = map(float, values[2:6])
        rows.append((n, m, [g + k * gd for k in range(6)]))
        if m > 0:
            rows.append((n, -m, [h + k * hd for k in range(6)]))
    shc = tmp_path / "wmm2025_yearly.shc"
    shc.write_text(
        "1 12 6 1 1\n"
        + " ".join(f"{2025.0 + k:.1f}" for k in range(6))
        + "\n"
        + "".join(
            f"{n} {m} " + " ".join(f"{v:.6f}" for v in values) + "\n"
            for n, m, values in rows
        ),
        encoding="ascii",
    )
    rng = np.random.default_rng(7)
    for _ in range(12):
        lat, lon = rng.uniform(-89.0, 89.0), rng.uniform(-180.0, 180.0)
        height = rng.uniform(300.0, 900.0)
        date = datetime(2025, 1, 1) + timedelta(days=float(rng.uniform(0.0, 1825.0)))
        jd = calendar_to_jd(
            date.year, date.month, date.day, date.hour, date.minute,
            date.second + date.microsecond * 1e-6,
        )
        be, bn, bu = ppigrf.igrf(lon, lat, height, date, coeff_fn=str(shc), max_degree=12)
        expected = (float(bn.ravel()[0]), float(be.ravel()[0]), -float(bu.ravel()[0]))
        np.testing.assert_allclose(
            _geodetic_field_nt(height, lat, lon, jd), expected, rtol=0.0, atol=1e-3
        )


@pytest.mark.parametrize(
    "jd,expected",
    (
        (calendar_to_jd(2024, 12, 31, 12), 2024.0 + 365.5 / 366.0),
        (calendar_to_jd(2025, 1, 1), 2025.0),
        (calendar_to_jd(2025, 7, 2, 12), 2025.5),
        (calendar_to_jd(2028, 12, 31, 23), 2028.0 + (365.0 + 23.0 / 24.0) / 366.0),
    ),
)
def test_decimal_year_uses_each_years_actual_length(jd: float, expected: float) -> None:
    assert decimal_year(jd) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    "jd", (calendar_to_jd(2024, 12, 31, 12), calendar_to_jd(2030, 1, 1))
)
def test_wmm_rejects_dates_outside_2025_through_2029(jd: float) -> None:
    with pytest.raises(ValueError, match="2025"):
        WMM().field(np.array((6_778_137.0, 0.0, 0.0)), jd)
