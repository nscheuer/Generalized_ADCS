"""V&V: WMM2025 on every backend against NOAA's complete published test table.

Reference (independent of GenADCS): Table 6, "WMM2025 test values", of
A. Chulliat, W. Brown, M. Nair, N. Gomez Perez, L.-Y. Young, C. Watson,
N. Boneh, C. Beggan, B. Meyer and M. Paniccia, "The US/UK World Magnetic Model
for 2025-2030: Technical Report", NOAA National Centers for Environmental
Information (2025), https://doi.org/10.25923/prbc-s316. NOAA publishes the
same numbers as WMM2025_TEST_VALUES.txt on
https://www.ncei.noaa.gov/products/world-magnetic-model
(https://www.ncei.noaa.gov/sites/default/files/2025-02/WMM2025_TEST_VALUES.txt).

The native and conformance WMM tests check X, Y and Z. This file checks every
column of the table: X, Y, Z, H, F, I, D, grid variation, and the secular
variation of all seven elements. H, F, I, D and their rates are formed from
the backend's X, Y, Z with the formulas of Section 1.2 of the report, so a
wrong field or a wrong time dependence shows up in the published numbers.

Tolerances: the table is rounded to 0.1 nT, 0.1 nT/yr, 0.01 deg and
0.01 deg/yr. A correct model is within half a unit of the last digit
(0.05 nT, 0.005 deg); the tolerances add 20 % for floating-point and frame
round-trip error (0.06 nT, 0.006 deg).
"""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

NAN = float("nan")
# Table 6 of the technical report / WMM2025_TEST_VALUES.txt, one row per point:
# decimal year, height above the WGS84 ellipsoid [km], geodetic latitude and
# longitude [deg]; X, Y, Z, H, F [nT]; I, D, GV [deg] (GV is only defined
# poleward of 55 deg); Xdot, Ydot, Zdot, Hdot, Fdot [nT/yr]; Idot, Ddot [deg/yr].
# fmt: off
NOAA_TABLE = (
    (2025.0, 0.0, 80.0, 0.0, 6521.6, 145.9, 54791.5, 6523.2, 55178.5, 83.21, 1.28, 1.28, -8.3, 59.5, 31.1, -7.0, 30.1, 0.01, 0.52),
    (2025.0, 0.0, 0.0, 120.0, 39677.8, -109.6, -10580.2, 39677.9, 41064.3, -14.93, -0.16, NAN, 9.5, -23.1, 79.4, 9.6, -11.2, 0.11, -0.03),
    (2025.0, 0.0, -80.0, 240.0, 6117.5, 15751.9, -52022.5, 16898.1, 54698.2, -72.00, 68.78, -51.22, 33.3, -8.6, 95.5, 4.0, -89.6, 0.03, -0.12),
    (2025.0, 100.0, 80.0, 0.0, 6216.0, 92.4, 52598.8, 6216.7, 52964.9, 83.26, 0.85, 0.85, -7.7, 56.5, 28.7, -6.9, 27.6, 0.01, 0.52),
    (2025.0, 100.0, 0.0, 120.0, 37688.6, -96.2, -10152.1, 37688.7, 39032.1, -15.08, -0.15, NAN, 9.2, -21.0, 72.9, 9.2, -10.0, 0.11, -0.03),
    (2025.0, 100.0, -80.0, 240.0, 5907.6, 14780.3, -49540.7, 15917.1, 52035.0, -72.19, 68.21, -51.79, 30.6, -8.0, 89.2, 3.9, -83.8, 0.03, -0.11),
    (2027.5, 0.0, 80.0, 0.0, 6500.8, 294.5, 54869.4, 6507.5, 55253.9, 83.24, 2.59, 2.59, -8.3, 59.5, 31.1, -5.6, 30.3, 0.01, 0.53),
    (2027.5, 0.0, 0.0, 120.0, 39701.6, -167.4, -10381.8, 39702.0, 41036.9, -14.65, -0.24, NAN, 9.5, -23.1, 79.4, 9.6, -10.7, 0.11, -0.03),
    (2027.5, 0.0, -80.0, 240.0, 6200.7, 15730.3, -51783.7, 16908.3, 54474.2, -71.92, 68.49, -51.51, 33.3, -8.6, 95.5, 4.2, -89.5, 0.04, -0.12),
    (2027.5, 100.0, 80.0, 0.0, 6196.7, 233.8, 52670.5, 6201.1, 53034.3, 83.29, 2.16, 2.16, -7.7, 56.5, 28.7, -5.6, 27.8, 0.01, 0.52),
    (2027.5, 100.0, 0.0, 120.0, 37711.5, -148.7, -9969.8, 37711.8, 39007.4, -14.81, -0.23, NAN, 9.2, -21.0, 72.9, 9.3, -9.7, 0.11, -0.03),
    (2027.5, 100.0, -80.0, 240.0, 5984.0, 14760.1, -49317.7, 15927.0, 51825.7, -72.10, 67.93, -52.07, 30.6, -8.0, 89.2, 4.0, -83.7, 0.03, -0.11),
)
# fmt: on
# UTC Julian dates of 2025.0 and 2027.5 (2027-07-02T12:00, half of 365 days).
UTC_JD = {2025.0: 2460676.5, 2027.5: 2461589.0}
# Both test years have 365 days, so 36.5 days is 0.1 decimal year. WMM is
# linear in decimal year, so the forward difference is the exact rate.
SV_STEP_DAYS = 36.5
SV_STEP_YEARS = 0.1
NT_TOL = 0.06  # nT and nT/yr: table rounded to 0.1
DEG_TOL = 0.006  # deg and deg/yr: table rounded to 0.01


def _north_east_down_nt(
    api: Any, frames: Any, height_km: float, lat_deg: float, lon_deg: float, jd: float
) -> np.ndarray:
    """X, Y, Z [nT] of the backend's WMM at a WGS84 geodetic point."""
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
    # The model rotates GCRF to ECEF internally; the backend's own rotation
    # round-trips the test point, so only the field model itself is compared.
    rotation = np.asarray(frames.gcrf_to_ecef_matrix(jd, jd + 69.184 / 86400.0))
    b = rotation @ np.asarray(api.WMM().field(rotation.T @ ecef, jd)) * 1e9
    north = np.array((-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)))
    east = np.array((-np.sin(lon), np.cos(lon), 0.0))
    down = -np.array((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    return np.array((b @ north, b @ east, b @ down))


def _elements(xyz: np.ndarray, rate: np.ndarray, lat_deg: float, lon_deg: float) -> dict[str, float]:
    """Magnetic elements and their rates (technical report, Section 1.2)."""
    x, y, z = xyz
    xd, yd, zd = rate
    h = np.hypot(x, y)
    f = np.hypot(h, z)
    d = np.degrees(np.arctan2(y, x))
    hd = (x * xd + y * yd) / h
    # Grid variation: GVN = D - lon north of 55 deg, GVS = D + lon south of
    # -55 deg, wrapped to [-180, 180) deg; undefined in between.
    if lat_deg > 55.0:
        gv = (d - lon_deg + 180.0) % 360.0 - 180.0
    elif lat_deg < -55.0:
        gv = (d + lon_deg + 180.0) % 360.0 - 180.0
    else:
        gv = NAN
    return {
        "X": x, "Y": y, "Z": z, "H": h, "F": f,
        "I": np.degrees(np.arctan2(z, h)),
        "D": d,
        "GV": gv,
        "Xdot": xd, "Ydot": yd, "Zdot": zd, "Hdot": hd,
        "Fdot": (x * xd + y * yd + z * zd) / f,
        "Idot": np.degrees((h * zd - z * hd) / f**2),
        "Ddot": np.degrees((x * yd - y * xd) / h**2),
    }


COLUMNS = ("X", "Y", "Z", "H", "F", "I", "D", "GV", "Xdot", "Ydot", "Zdot", "Hdot", "Fdot", "Idot", "Ddot")
DEGREE_COLUMNS = {"I", "D", "GV", "Idot", "Ddot"}


@pytest.mark.parametrize(
    "row", NOAA_TABLE, ids=[f"{r[0]}-{r[1]:g}km-{r[2]:g}N-{r[3]:g}E" for r in NOAA_TABLE]
)
def test_wmm2025_matches_every_column_of_the_noaa_test_table(
    magnetic_api: Any, row: tuple[float, ...]
) -> None:
    year, height, lat_deg, lon_deg = row[:4]
    expected = dict(zip(COLUMNS, row[4:]))
    backend = magnetic_api.__name__.split(".")[2]
    frames = import_module(f"GenADCS.backends.{backend}.helpers.math.frames")
    jd = UTC_JD[year]
    xyz = _north_east_down_nt(magnetic_api, frames, height, lat_deg, lon_deg, jd)
    later = _north_east_down_nt(
        magnetic_api, frames, height, lat_deg, lon_deg, jd + SV_STEP_DAYS
    )
    got = _elements(xyz, (later - xyz) / SV_STEP_YEARS, lat_deg, lon_deg)
    misses = []
    for name in COLUMNS:
        want = expected[name]
        if np.isnan(want):
            assert np.isnan(got[name]), f"{name} should be undefined at latitude {lat_deg}"
            continue
        tol = DEG_TOL if name in DEGREE_COLUMNS else NT_TOL
        if not abs(got[name] - want) <= tol:
            misses.append(f"{name}: {got[name]:.4f} vs NOAA {want} (tol {tol})")
    assert not misses, f"{backend} {row[:4]}: " + "; ".join(misses)
