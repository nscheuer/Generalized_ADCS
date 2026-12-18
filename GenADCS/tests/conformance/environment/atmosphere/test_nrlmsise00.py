"""NRLMSISE-00 density on every backend against the NRL Fortran model.

Reference values were computed offline with pymsis 0.13.0
(``pymsis.calculate(..., version=0)``), which wraps the Fortran NRLMSISE-00
released by the U.S. Naval Research Laboratory. Like the GenADCS entry points
it derives the local solar time from the UT seconds and the longitude
(``lst = sec / 3600 + lon / 15``). The official 17-case test table uses local
times that do not follow from its UT and longitude, so it cannot be fed
through these entry points; it is checked on the Python core in
``tests/backends/python/environment/atmosphere/test_nrlmsise00_reference.py``.

Two densities per case:

* effective (drag) density, which includes anomalous oxygen: pymsis
  ``MASS_DENSITY``;
* ordinary mass density: ``1.66e-27 kg * (4 He + 16 O + 28 N2 + 32 O2 + 40 Ar
  + H + 14 N)`` from the pymsis number densities, the model's own mass sum
  without anomalous oxygen. Below 72.5 km the two are the same.

The Fortran model is single precision, so agreement is limited to about six
digits.
"""

from typing import Any

import numpy as np
import pytest

# Single-precision Fortran against double precision: worst seen 3.0e-6. The
# inertial entry adds the GCRF-to-geodetic conversion (skyfield against the
# GenADCS frames, under a metre of height): worst seen 6.4e-6.
GEODETIC_RTOL = 2e-5
INERTIAL_RTOL = 5e-5

# ((day of year, UT seconds, altitude [km], geodetic latitude [deg],
#   longitude [deg], F10.7, F10.7A, Ap), effective density, ordinary density)
# Densities in kg/m^3. The first nine follow the inputs of the official test
# table, with the local time implied by UT and longitude.
GEODETIC_REFERENCE = (
    ((172, 29000.0, 400.0, 60.0, -70.0, 150.0, 150.0, 4.0), 2.4001914e-12, 2.3994830e-12),
    ((81, 29000.0, 400.0, 60.0, -70.0, 150.0, 150.0, 4.0), 3.0630019e-12, 3.0628171e-12),
    ((172, 75000.0, 1000.0, 60.0, -70.0, 150.0, 150.0, 4.0), 3.3812204e-15, 2.7505811e-15),
    ((172, 29000.0, 100.0, 60.0, -70.0, 150.0, 150.0, 4.0), 3.5663416e-07, 3.5663416e-07),
    ((172, 29000.0, 400.0, 0.0, -70.0, 150.0, 150.0, 4.0), 1.9556978e-12, 1.9556641e-12),
    ((172, 29000.0, 400.0, 60.0, 0.0, 150.0, 150.0, 4.0), 3.6295346e-12, 3.6288260e-12),
    ((172, 29000.0, 400.0, 60.0, -70.0, 150.0, 70.0, 4.0), 8.9977169e-13, 8.9952937e-13),
    ((172, 29000.0, 400.0, 60.0, -70.0, 180.0, 150.0, 4.0), 2.7493916e-12, 2.7486832e-12),
    ((172, 29000.0, 400.0, 60.0, -70.0, 150.0, 150.0, 40.0), 3.2582507e-12, 3.2575054e-12),
    ((172, 29000.0, 30.0, 60.0, -70.0, 150.0, 150.0, 4.0), 1.9544795e-02, 1.9544795e-02),
    ((172, 29000.0, 70.0, 60.0, -70.0, 150.0, 150.0, 4.0), 1.1478036e-04, 1.1478036e-04),
    ((355, 3600.0, 550.0, -45.0, 120.0, 95.0, 110.0, 12.0), 2.2105168e-13, 2.2007060e-13),
    ((15, 82800.0, 250.0, -80.0, 170.0, 220.0, 190.0, 25.0), 1.2008677e-10, 1.2008676e-10),
)

# (GCRF position [m], UTC JD, effective density, ordinary density) with the
# default indices (F10.7 = F10.7A = 150, Ap = 4). skyfield 1.55 turned the
# position into WGS84 latitude, longitude and height (UTC date used as UT1)
# before the pymsis call: 0.110196 deg, -99.865576 deg, 400.000078 km;
# 46.368209 deg, -44.582559 deg, 554.006474 km; -30.331265 deg, 109.957715 deg,
# 576.385481 km.
INERTIAL_REFERENCE = (
    ((6778137.0, 0.0, 0.0), 2458849.5, 5.0754448e-12, 5.0754114e-12),
    ((-2100000.0, 4300000.0, 5000000.0), 2461376.75, 1.7419859e-13, 1.7405627e-13),
    ((3000000.0, -5200000.0, -3500000.0), 2460310.75, 4.9072991e-13, 4.9028690e-13),
)


@pytest.mark.parametrize("effective", (True, False), ids=("effective", "ordinary"))
@pytest.mark.parametrize("inputs,effective_density,ordinary_density", GEODETIC_REFERENCE)
def test_geodetic_density_matches_nrl_fortran(
    atmosphere_api: Any,
    inputs: tuple[float, ...],
    effective_density: float,
    ordinary_density: float,
    effective: bool,
) -> None:
    day, seconds, altitude, latitude, longitude, f107, f107a, ap = inputs
    density = atmosphere_api.NRLMSISE00.density_geodetic(
        int(day), seconds, altitude, latitude, longitude, f107, f107a, ap, effective
    )
    expected = effective_density if effective else ordinary_density
    np.testing.assert_allclose(density, expected, rtol=GEODETIC_RTOL, atol=0.0)


@pytest.mark.parametrize(
    "sign,expected", [(1.0, 2.351101952e-12), (-1.0, 4.286054150e-12)], ids=["north", "south"]
)
def test_inertial_density_above_the_poles(
    atmosphere_api: Any, sign: float, expected: float
) -> None:
    # 2020-01-01 00:00 UTC, 400 km over the WGS84 pole. Project the known
    # position to GCRF with the simulator's Earth orientation convention.
    # Reference density from pymsis 0.13.0, version=0, longitude 0, F10.7
    # and F10.7A of 150, Ap of 4. Choosing any other longitude at the pole
    # changes the reference by less than the inertial tolerance.
    from GenADCS.backends.python.helpers.math.frames import ecef_to_gcrf_matrix

    jd = 2458849.5
    polar_radius = 6378137.0 * (1.0 - 1.0 / 298.257223563)
    ecef = np.array([0.0, 0.0, sign * (polar_radius + 400000.0)])
    position = ecef_to_gcrf_matrix(jd, jd + 69.184 / 86400.0) @ ecef
    density = atmosphere_api.NRLMSISE00().density(position, jd, 150.0, 150.0, 4.0, True)
    np.testing.assert_allclose(density, expected, rtol=INERTIAL_RTOL, atol=0.0)


@pytest.mark.parametrize("effective", (True, False), ids=("effective", "ordinary"))
@pytest.mark.parametrize("position,utc_jd,effective_density,ordinary_density", INERTIAL_REFERENCE)
def test_inertial_density_matches_nrl_fortran(
    atmosphere_api: Any,
    position: tuple[float, float, float],
    utc_jd: float,
    effective_density: float,
    ordinary_density: float,
    effective: bool,
) -> None:
    density = atmosphere_api.NRLMSISE00().density(
        np.array(position), utc_jd, 150.0, 150.0, 4.0, effective
    )
    expected = effective_density if effective else ordinary_density
    np.testing.assert_allclose(density, expected, rtol=INERTIAL_RTOL, atol=0.0)


@pytest.mark.parametrize(
    "args",
    [
        (1, 0.0, -20.0, 0.0, 0.0),  # extrapolation gives a negative mass density
        (172, 29000.0, -100.0, 60.0, -70.0),  # extrapolation overflows
    ],
)
def test_invalid_geodetic_density_is_refused(
    atmosphere_api: Any, args: tuple[int, float, float, float, float]
) -> None:
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValueError, match="NRLMSISE-00.*density"),
    ):
        atmosphere_api.NRLMSISE00.density_geodetic(*args)


def test_invalid_inertial_density_is_refused(atmosphere_api: Any) -> None:
    # A direct query bypasses the propagation guard on the body radius.
    position = np.array([6_358_137.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="NRLMSISE-00.*density"):
        atmosphere_api.NRLMSISE00().density(position, 2_461_000.5)


def test_negative_geodetic_height_can_have_positive_density(atmosphere_api: Any) -> None:
    # Heights are relative to the ellipsoid, not the local terrain.
    density = atmosphere_api.NRLMSISE00.density_geodetic(1, 0.0, -0.4, 0.0, 0.0)
    assert np.isfinite(density) and density > 0.0
