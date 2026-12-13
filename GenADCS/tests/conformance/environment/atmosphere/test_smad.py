"""SMADAtmosphere against the published table and hand-computed values.

The table below is typed from GenADCS 0.2.2 (``ADCS/environment/atmosphere/
smad.py``), which takes it from Wertz and Larson, *Space Mission Analysis and
Design*, 3rd ed. Between nodes ``ln(rho)`` is linear in altitude, so the
density at the midpoint of an interval is the geometric mean of the two node
densities. Above 1000 km the density decays with the scale height of the
950-1000 km interval, so every further 50 km multiplies it by 2.86/3.78.
"""

import math
from typing import Any

import numpy as np
import pytest

R_E_KM = 6378.1363  # 0.2.2 spherical Earth radius for the SMAD altitude
TABLE = (
    (0.0, 1.2), (100.0, 5.69e-7), (150.0, 2.02e-9), (175.0, 7.66e-10),
    (200.0, 2.90e-10), (225.0, 1.46e-10), (250.0, 7.30e-11), (275.0, 4.10e-11),
    (300.0, 2.30e-11), (325.0, 1.38e-11), (350.0, 8.33e-12), (375.0, 5.24e-12),
    (400.0, 3.29e-12), (450.0, 1.39e-12), (500.0, 6.15e-13), (550.0, 2.84e-13),
    (600.0, 1.37e-13), (650.0, 6.87e-14), (700.0, 3.63e-14), (750.0, 2.02e-14),
    (800.0, 1.21e-14), (850.0, 7.69e-15), (900.0, 5.24e-15), (950.0, 3.78e-15),
    (1000.0, 2.86e-15),
)
HAND_VALUES = (
    (50.0, math.sqrt(1.2 * 5.69e-7)),  # 8.26317e-4
    (125.0, math.sqrt(5.69e-7 * 2.02e-9)),  # 3.39025e-8
    (410.0, 3.29e-12 * (1.39e-12 / 3.29e-12) ** (10.0 / 50.0)),  # 2.76923e-12
    (425.0, math.sqrt(3.29e-12 * 1.39e-12)),  # 2.13848e-12
    (975.0, math.sqrt(3.78e-15 * 2.86e-15)),
    (-10.0, 1.2),  # 0.2.2 clamps below the first node
    (1050.0, 2.86e-15 * (2.86 / 3.78)),  # 2.16391e-15
    (1100.0, 2.86e-15 * (2.86 / 3.78) ** 2),  # 1.63725e-15, H = 179.274 km
    (2000.0, 2.86e-15 * (2.86 / 3.78) ** 20),
)


@pytest.mark.parametrize("altitude_km,density", TABLE)
def test_smad_density_at_table_nodes(atmosphere_api: Any, altitude_km: float, density: float) -> None:
    model = atmosphere_api.SMADAtmosphere()
    assert model.interpolate(altitude_km) == pytest.approx(density, rel=1e-13)


@pytest.mark.parametrize("altitude_km,density", HAND_VALUES)
def test_smad_interpolation_clamp_and_extrapolation(
    atmosphere_api: Any, altitude_km: float, density: float
) -> None:
    model = atmosphere_api.SMADAtmosphere()
    assert model.interpolate(altitude_km) == pytest.approx(density, rel=1e-12)


def test_smad_default_table_and_constants(atmosphere_api: Any) -> None:
    model = atmosphere_api.SMADAtmosphere()
    np.testing.assert_array_equal(model.altitude_range, [row[0] for row in TABLE])
    np.testing.assert_array_equal(model.rho_range, [row[1] for row in TABLE])
    np.testing.assert_array_equal(atmosphere_api.SMAD.SMAD_DENSITY_KG_M3, [row[1] for row in TABLE])
    assert atmosphere_api.SMAD.SMAD_EARTH_RADIUS_KM == R_E_KM
    assert repr(model) == "SMADAtmosphere(n=25)"


def test_smad_density_strictly_decreases_with_altitude(atmosphere_api: Any) -> None:
    altitudes = np.linspace(0.0, 2000.0, 4001)
    density = np.asarray(atmosphere_api.SMADAtmosphere().interpolate(altitudes))
    assert density.shape == altitudes.shape
    assert np.all(np.diff(density) < 0.0)


def test_smad_density_from_position_uses_spherical_altitude(atmosphere_api: Any) -> None:
    model = atmosphere_api.SMADAtmosphere()
    radius_m = (R_E_KM + 400.0) * 1000.0
    for position in ((radius_m, 0.0, 0.0), (0.0, 0.0, -radius_m)):
        assert model.density(np.array(position), 2451545.0) == pytest.approx(3.29e-12, rel=1e-9)
    # The epoch is unused, as in 0.2.2.
    assert model.density(np.array((radius_m, 0.0, 0.0)), 2460000.5) == model.density(
        np.array((radius_m, 0.0, 0.0)), 2451545.0
    )


def test_smad_vector_paths_match_scalar_calls(atmosphere_api: Any) -> None:
    # 0.2.2 test_smad_vectorized.py, in metres.
    model = atmosphere_api.SMADAtmosphere()
    altitudes = np.array([-10.0, 0.0, 50.0, 400.0, 1000.0, 1200.0, 35000.0])
    np.testing.assert_allclose(
        model.interpolate(altitudes),
        [model.interpolate(float(h)) for h in altitudes],
        rtol=1e-14,
        atol=0.0,
    )
    altitudes = np.array([-5.0, 50.0, 225.0, 1000.0, 20000.0])
    positions = np.column_stack(
        ((R_E_KM + altitudes) * 1000.0, np.zeros_like(altitudes), np.zeros_like(altitudes))
    )
    np.testing.assert_allclose(
        model.density(positions, 2451545.0),
        [model.density(position, 2451545.0) for position in positions],
        rtol=1e-14,
        atol=0.0,
    )
    with pytest.raises(ValueError, match=r"\(3,\) or \(N, 3\)"):
        model.density(np.zeros(4), 2451545.0)


def test_smad_custom_table(atmosphere_api: Any) -> None:
    model = atmosphere_api.SMADAtmosphere(
        altitude_range=[0.0, 500.0, 1000.0], rho_range=[1e-9, 1e-12, 1e-13]
    )
    assert model.interpolate(250.0) == pytest.approx(math.sqrt(1e-9 * 1e-12), rel=1e-12)
    assert model.interpolate(1500.0) == pytest.approx(1e-14, rel=1e-12)
    assert repr(model) == "SMADAtmosphere(n=3)"


@pytest.mark.parametrize("rho_range", [[1e-9, 1e-12, 1e-12], [1e-9, 1e-12, 1e-11]])
def test_smad_rejects_tables_that_do_not_decay_at_the_top(atmosphere_api: Any, rho_range: Any) -> None:
    # 0.2.2: the scale height above the table would be infinite or negative.
    with pytest.raises(ValueError, match="decrease"):
        atmosphere_api.SMADAtmosphere(altitude_range=[0.0, 500.0, 1000.0], rho_range=rho_range)


@pytest.mark.parametrize(
    "altitude_range,rho_range",
    [
        ([0.0, 500.0, 500.0], [1e-9, 1e-12, 1e-13]),
        ([0.0, 600.0, 500.0], [1e-9, 1e-12, 1e-13]),
        ([-1.0, 500.0, 1000.0], [1e-9, 1e-12, 1e-13]),
        ([0.0, 500.0, 1000.0], [1e-9, 0.0, 1e-13]),
        ([0.0, 500.0, 1000.0], [1e-9, 1e-12]),
        ([0.0], [1e-9]),
        ([0.0, np.nan, 1000.0], [1e-9, 1e-12, 1e-13]),
        ([[0.0, 1000.0]], [[1e-9, 1e-13]]),
    ],
)
def test_smad_rejects_invalid_tables(atmosphere_api: Any, altitude_range: Any, rho_range: Any) -> None:
    with pytest.raises(ValueError, match="strictly ordered"):
        atmosphere_api.SMADAtmosphere(altitude_range=altitude_range, rho_range=rho_range)
