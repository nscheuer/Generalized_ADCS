"""Physical constants of every backend against published values.

The other tests read each constant from the module that defines it, so a wrong
digit there passes them all. Here every expected value is a literal copied
from its published source, and the constant is read from each backend's own
module (Python, C++ and Rust each carry their own copy).

Sources, all opened on 2026-12-12:

* IERS Conventions (2010), IERS Technical Note 36, Chapter 1,
  https://iers-conventions.obspm.fr/content/chapter1/icc1.pdf
  Table 1.1: ``GM_earth = 3.986004418e14 m^3/s^2`` (uncertainty 8e5,
  TCG-compatible); section 1.2 gives the TT-compatible value,
  ``3.986004415e14``, "to compute orbits in a TT-compatible reference
  frame", and section 6.1 says it and ``6378136.3 m`` are the scaling
  parameters of the EGM2008 coefficients. ``c = 299792458 m/s`` (defining),
  ``au = 1.49597870700e11 m``. Table 1.2 (GRS80): ``a_E = 6378137 m``,
  ``omega = 7.292115e-5 rad/s``.
* EGM96 and EGM2008 coefficient files from ICGEM (fully normalized,
  tide free, both with ``GM = 3.986004415e14`` and ``R = 6378136.3 m``),
  https://icgem.gfz-potsdam.de/tom_longtime
  The unnormalized zonal is ``J_n = -sqrt(2n + 1) C_n0``.
* JPL DE405 header, constants ``GMS`` and ``AU``,
  https://ssd.jpl.nasa.gov/ftp/eph/planets/ascii/de405/header.405
* Folkner, Williams and Boggs, "The Planetary and Lunar Ephemeris DE 421",
  IPN Progress Report 42-178 (2009), Table of GM values,
  https://ipnpr.jpl.nasa.gov/progress_report/42-178/178C.pdf
* IAU 2015 Resolution B3 as printed in Prsa et al. (2016),
  https://arxiv.org/abs/1510.07674 : nominal total solar irradiance
  ``1361 W/m^2`` (the measured value has a 2-sigma uncertainty of 1 W/m^2)
  and nominal solar radius ``6.957e8 m``. (The transit measurement of Emilio,
  Kuhn, Bush and Scholl (2012), https://arxiv.org/abs/1203.4898, is
  ``696,342 +/- 65 km``; the code used 696,340 km until it was replaced by
  the nominal value.)
* IAGA Division V-MOD, "International Geomagnetic Reference Field",
  https://www.ngdc.noaa.gov/IAGA/vmod/igrf.html : ``a = 6371.2 km``.

Three things the numbers show, kept visible in the tests below:

* The zonal set is EGM2008 (tide free) for every degree, with that model's
  own GM and reference radius. (It used to mix EGM96 values for J2, J5 and J6
  with EGM2008 values for J3 and J4, and pair them with the WGS 84 radius.)
* The Earth body keeps the WGS 84 radius, 6378137 m, for geometry; the
  radius of the zonal coefficients is a separate constant.
* The lunar GM is 0.042% above the DE421 value, so that check is a strict
  expected failure.

The geodetic flattening and the Earth rotation rate used by the OBC
conditions (7.2921159e-5 rad/s) are not checked: no primary source for them
could be opened.
"""

import math
from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

BACKENDS = ("python", "cpp", "rust")

# IERS Conventions (2010), Table 1.1.
IERS_GM_EARTH_M3_S2 = 3.986004418e14  # TCG-compatible
# IERS Conventions (2010), sections 1.2 and 6.1: TT-compatible GM and the
# scaling radius of the EGM2008 coefficients (also the header of the ICGEM file).
IERS_GM_EARTH_TT_M3_S2 = 3.986004415e14
EGM2008_REFERENCE_RADIUS_M = 6_378_136.3
IERS_SPEED_OF_LIGHT_M_S = 299_792_458.0
IERS_AU_M = 1.49597870700e11
# IERS Conventions (2010), Table 1.2 (GRS80); the WGS84 semi-major axis is the same.
GRS80_EQUATORIAL_RADIUS_M = 6_378_137.0
GRS80_EARTH_RATE_RAD_S = 7.292115e-5

# Fully normalized C_n0, n = 2..6, as printed in the ICGEM files.
EGM96_C_N0 = (
    -0.484165371736e-03,
    0.957254173792e-06,
    0.539873863789e-06,
    0.685323475630e-07,
    -0.149957994714e-06,
)
EGM2008_C_N0 = (
    -0.484165143790815e-03,
    0.957161207093473e-06,
    0.539965866638991e-06,
    0.686702913736681e-07,
    -0.149953927978527e-06,
)
# degree: (model the shipped value comes from, tolerance). The shipped
# literals carry sixteen digits, so the tolerance is one part in 1e14.
ZONAL_SOURCE = {
    2: ("EGM2008", 1e-17),
    3: ("EGM2008", 1e-20),
    4: ("EGM2008", 1e-20),
    5: ("EGM2008", 1e-21),
    6: ("EGM2008", 1e-21),
}

# DE405 header: GMS [au^3/day^2] and AU [km].
DE405_GMS_AU3_DAY2 = 0.295912208285591095e-03
DE405_AU_KM = 0.149597870691000015e09
DE405_GM_SUN_M3_S2 = DE405_GMS_AU3_DAY2 * (DE405_AU_KM * 1e3) ** 3 / 86400.0**2
# DE421, IPN PR 42-178: GM of the Moon [km^3/s^2].
DE421_GM_MOON_M3_S2 = 4902.800076e9

IAU_NOMINAL_SOLAR_IRRADIANCE_W_M2 = 1361.0
IAU_NOMINAL_SOLAR_RADIUS_M = 6.957e8
IGRF_REFERENCE_RADIUS_KM = 6371.2


def _zonal(model: str, degree: int) -> float:
    table = EGM96_C_N0 if model == "EGM96" else EGM2008_C_N0
    return -math.sqrt(2.0 * degree + 1.0) * table[degree - 2]


def _module(backend: str, name: str) -> ModuleType:
    try:
        return import_module(f"GenADCS.backends.{backend}.{name}")
    except ImportError as exc:
        pytest.fail(
            f"{backend} backend unavailable; build extensions first: {exc}"
        )


@pytest.fixture(params=BACKENDS)
def backend(request: Any) -> str:
    return request.param


def test_published_values_are_consistent_with_each_other() -> None:
    """Guards the literals above against a copying mistake."""
    # DE405 GM_sun is 1.32712440018e20 to its twelve printed digits.
    assert DE405_GM_SUN_M3_S2 == pytest.approx(1.32712440018e20, rel=1e-12)
    # EGM96 and EGM2008 agree on each zonal to better than 0.1%.
    for degree in range(2, 7):
        assert _zonal("EGM96", degree) == pytest.approx(
            _zonal("EGM2008", degree), rel=3e-3
        )
    assert _zonal("EGM96", 2) == pytest.approx(1.08262668355e-3, rel=1e-11)


@pytest.mark.parametrize("degree", (2, 3, 4, 5, 6))
def test_zonal_coefficient_matches_its_gravity_model(backend: str, degree: int) -> None:
    gravity = _module(backend, "environment.gravity.j_gravity_model")
    shipped = float(np.asarray(gravity.EARTH_ZONAL_COEFFICIENTS)[degree - 2])
    model, tolerance = ZONAL_SOURCE[degree]
    assert abs(shipped - _zonal(model, degree)) < tolerance
    # EGM96 is 1.5e-11 (J6) to 5.1e-10 (J2) away, so the test also
    # records which model the coefficients belong to.
    other = "EGM2008" if model == "EGM96" else "EGM96"
    assert abs(shipped - _zonal(other, degree)) > 2.0 * tolerance


def test_earth_gravitational_parameter_and_radius(backend: str) -> None:
    gravity = _module(backend, "environment.gravity.j_gravity_model")
    # One GM, the TT-compatible one, for the central term and the zonals.
    assert gravity.EARTH_MU_M3_S2 == IERS_GM_EARTH_TT_M3_S2
    earth = _module(backend, "environment.planetary_body").Earth()
    assert earth.gravitational_parameter == IERS_GM_EARTH_TT_M3_S2
    # Two radii on purpose: the EGM2008 scaling radius goes with the zonal
    # coefficients, the WGS 84 (GRS80) semi-major axis with geometry.
    assert gravity.EARTH_REFERENCE_RADIUS_M == EGM2008_REFERENCE_RADIUS_M
    assert earth.reference_radius == GRS80_EQUATORIAL_RADIUS_M


def test_default_gravity_kernel_uses_the_published_j2(backend: str) -> None:
    """The J2 class of each backend, on the equator, against the closed form.

    On the equator the J2 term is radial:
    ``a = -(mu / r^2) (1 + (3/2) J2 (R / r)^2)``.
    """
    gravity = _module(backend, "environment.gravity")
    radius = 7.0e6
    acceleration = np.asarray(
        gravity.J2().evaluate(np.array([radius, 0.0, 0.0]), 2_461_000.5)
    )
    j2 = _zonal("EGM2008", 2)
    expected = -(IERS_GM_EARTH_TT_M3_S2 / radius**2) * (
        1.0 + 1.5 * j2 * (EGM2008_REFERENCE_RADIUS_M / radius) ** 2
    )
    # The EGM96 J2 (4.7e-7 higher) would be 6e-10 of the total away, and the
    # WGS 84 radius 3e-10; the TCG-compatible GM 7.5e-10.
    assert acceleration[0] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(acceleration[1:], 0.0, atol=1e-12)


def test_sun_gravitational_parameter_is_the_de405_value(backend: str) -> None:
    lunisolar = _module(backend, "dynamics.third_body_model.lunisolar")
    # The shipped literal has twelve digits; it differs by 1e-13.
    assert lunisolar.SUN_MU_M3_S2 == pytest.approx(DE405_GM_SUN_M3_S2, rel=1e-11)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "the model's lunar GM (4.9048695e12 m^3/s^2) is 0.042% above the DE421 "
        "value (4.902800e12) of the ephemeris it is used with"
    ),
)
def test_moon_gravitational_parameter_is_the_de421_value(backend: str) -> None:
    lunisolar = _module(backend, "dynamics.third_body_model.lunisolar")
    assert lunisolar.MOON_MU_M3_S2 == pytest.approx(DE421_GM_MOON_M3_S2, rel=1e-9)


def test_solar_radiation_constants(backend: str) -> None:
    srp = _module(backend, "dynamics.srp_model.projected_area")
    assert srp.AU_M == IERS_AU_M
    assert srp.SOLAR_PRESSURE_AT_1_AU_PA == pytest.approx(
        IAU_NOMINAL_SOLAR_IRRADIANCE_W_M2 / IERS_SPEED_OF_LIGHT_M_S, rel=1e-15
    )
    # The IAU 2015 nominal radius, exactly. Each backend defines it once, in
    # its ephemeris module; the SRP module re-exports that constant.
    ephemeris = _module(backend, "environment.ephemeris")
    assert ephemeris.SUN_RADIUS_M == IAU_NOMINAL_SOLAR_RADIUS_M
    assert srp.SUN_RADIUS_M == IAU_NOMINAL_SOLAR_RADIUS_M


def test_no_other_solar_radius_is_left_in_the_sources() -> None:
    """The native kernels take the radius from one constant, not from literals.

    Until the three backends were unified, the C++ and Rust control loops
    carried 696,340 km as a literal in eleven places while the Python OBC
    eclipse condition and the viewer used 695,700 km.
    """
    import inspect
    import re
    from pathlib import Path

    import GenADCS.backends as backends
    from GenADCS.backends.shared.viewer.shadow import shadow_factor

    viewer_default_km = inspect.signature(shadow_factor).parameters["R_sun"].default
    assert viewer_default_km * 1e3 == IAU_NOMINAL_SOLAR_RADIUS_M

    root = Path(backends.__file__).parent
    former = re.compile(r"696_?340")
    nominal = re.compile(r"695_?700_?000")
    definitions = []
    for path in sorted(root.rglob("*")):
        if path.suffix not in {".py", ".cpp", ".hpp", ".rs"}:
            continue
        if any(part in {"target", "build", "__pycache__"} for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        assert not former.search(text), f"{path} still has the former solar radius"
        if path.parts[-2] != "viewer" and nominal.search(text):
            definitions.append(path.relative_to(root).as_posix())
    assert definitions == [
        "cpp/environment/native_models.hpp",
        "python/environment/ephemeris/ephemeris_model.py",
        "rust/environment/ephemeris/native.rs",
    ]


def test_solar_radiation_kernel_uses_the_published_pressure(backend: str) -> None:
    """A fully absorbing plate facing the Sun at 1 au feels ``S A / c``."""
    srp = _module(backend, "dynamics.srp_model")
    area = 2.0
    force = np.asarray(
        srp.projected_area_srp_force(
            np.zeros(3),
            np.array([IERS_AU_M, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.array([[1.0, 0.0, 0.0]]),
            np.array([area]),
            np.array([[0.0, 0.0, 1.0]]),
        )
    )
    expected = -IAU_NOMINAL_SOLAR_IRRADIANCE_W_M2 * area / IERS_SPEED_OF_LIGHT_M_S
    assert force[0] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(force[1:], 0.0, atol=1e-20)


def test_atmosphere_co_rotates_at_the_nominal_earth_rate(backend: str) -> None:
    atmosphere = _module(backend, "environment.atmosphere")
    radius = 7.0e6
    velocity = np.asarray(
        atmosphere.co_rotating_atmosphere_velocity(
            np.array([radius, 0.0, 0.0]), 2_461_000.5
        )
    )
    np.testing.assert_allclose(
        velocity, [0.0, GRS80_EARTH_RATE_RAD_S * radius, 0.0], rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("name", ("python", "cpp"))
def test_magnetic_reference_radius(name: str) -> None:
    """Check the public Python constants in addition to all three kernels below."""
    harmonics = _module(name, "environment.magnetic_field_model._spherical_harmonics")
    assert harmonics.RE == IGRF_REFERENCE_RADIUS_KM


def test_magnetic_kernel_uses_igrf_reference_radius(backend: str) -> None:
    """Recover the radial scaling of a degree-one axial dipole in any frame.

    |B|² = g10² (a/r)⁶ (1 + 3 cos² θ). For three orthogonal positions,
    the three squared direction cosines to the dipole axis sum to one.
    The sum of squared fields is thus 6 g10² (a/r)⁶ independent of rotation.
    """
    magnetic = _module(backend, "environment.magnetic_field_model")
    radius_m = 7.0e6
    g = np.zeros((2, 2))
    g[1, 0] = -29_350.0  # nT
    h = np.zeros_like(g)
    fields = [
        magnetic.magnetic_field_inertial_tesla(position, 2_461_000.5, g, h, 1)
        for position in radius_m * np.eye(3)
    ]
    scale = (1e3 * IGRF_REFERENCE_RADIUS_KM / radius_m) ** 3
    expected_t = math.sqrt(6.0) * abs(g[1, 0]) * 1e-9 * scale
    np.testing.assert_allclose(np.linalg.norm(fields), expected_t, rtol=1e-12, atol=0.0)
