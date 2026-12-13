"""NRLMSISE-00 total mass density against the upstream C code, on every backend.

Expected values come from Dominik Brodowski's C release 20190709
(https://git.linta.de/~brodo/nrlmsise-00.git, commit bc9a2fe), compiled on its
own with a small driver; no GenADCS backend produced them. That build
reproduces the 17 outputs printed in the release's DOCUMENTATION.

The GenADCS entry point derives the local solar time from the UTC seconds and
the longitude, while the official test cases set it independently (16 h, and
4 h in case 7). So the inputs below are official cases 1 to 6 and 8 to 15 with
the consistent local time, evaluated with ``gtd7`` and ``gtd7d``. Cases 16 and
17 need the Ap-history switch, which this entry point does not set.

The last four rows are at exactly 32.5 km, the node where release 20190709
fixed the output ("fix output at 32.5 km"). Before that fix the C code did not
fill the nodes of the layer below at this altitude and used whatever an
earlier call had left there: NaN on the first call of a process.
"""

from importlib import import_module
from typing import Any

import pytest

# (day of year, UTC seconds, altitude km, latitude deg, longitude deg,
#  F10.7, F10.7 81-day average, Ap, effective density, expected kg/m^3)
UPSTREAM_C_20190709 = (
    (172, 29000, 400, 60, -70, 150, 150, 4, False, 2.399478921686514e-12),
    (81, 29000, 400, 60, -70, 150, 150, 4, False, 3.062819605882903e-12),
    (172, 75000, 1000, 60, -70, 150, 150, 4, False, 2.750585449248483e-15),
    (172, 29000, 100, 60, -70, 150, 150, 4, False, 3.566331077034029e-07),
    (172, 29000, 400, 0, -70, 150, 150, 4, False, 1.955669710998307e-12),
    (172, 29000, 400, 60, 0, 150, 150, 4, False, 3.628828962721351e-12),
    (172, 29000, 400, 60, -70, 150, 70, 4, False, 8.995287020175063e-13),
    (172, 29000, 400, 60, -70, 180, 150, 4, False, 2.748680784450629e-12),
    (172, 29000, 400, 60, -70, 150, 150, 40, False, 3.257507006636638e-12),
    (172, 29000, 0, 60, -70, 150, 150, 4, False, 1.263427992496980e00),
    (172, 29000, 10, 60, -70, 150, 150, 4, False, 4.066743287801956e-01),
    (172, 29000, 30, 60, -70, 150, 150, 4, False, 1.954476685024082e-02),
    (172, 29000, 50, 60, -70, 150, 150, 4, False, 1.295541393193920e-03),
    (172, 29000, 70, 60, -70, 150, 150, 4, False, 1.147802733481668e-04),
    (172, 29000, 400, 60, -70, 150, 150, 4, True, 2.400187349450914e-12),
    (81, 29000, 400, 60, -70, 150, 150, 4, True, 3.063004375355653e-12),
    (172, 75000, 1000, 60, -70, 150, 150, 4, True, 3.381224536016920e-15),
    (172, 29000, 100, 60, -70, 150, 150, 4, True, 3.566331077034029e-07),
    (172, 29000, 400, 0, -70, 150, 150, 4, True, 1.955703294682520e-12),
    (172, 29000, 400, 60, 0, 150, 150, 4, True, 3.629537390485751e-12),
    (172, 29000, 400, 60, -70, 150, 70, 4, True, 8.997709774206127e-13),
    (172, 29000, 400, 60, -70, 180, 150, 4, True, 2.749389212215028e-12),
    (172, 29000, 400, 60, -70, 150, 150, 40, True, 3.258252132785379e-12),
    (172, 29000, 0, 60, -70, 150, 150, 4, True, 1.263427992496980e00),
    (172, 29000, 10, 60, -70, 150, 150, 4, True, 4.066743287801956e-01),
    (172, 29000, 30, 60, -70, 150, 150, 4, True, 1.954476685024082e-02),
    (172, 29000, 50, 60, -70, 150, 150, 4, True, 1.295541393193920e-03),
    (172, 29000, 70, 60, -70, 150, 150, 4, True, 1.147802733481668e-04),
    # Exactly on the 32.5 km node.
    (172, 29000, 32.5, 60, -70, 150, 150, 4, False, 1.334577126224269e-02),
    (81, 75000, 32.5, -30, 120, 180, 70, 40, False, 1.277656449414584e-02),
    (172, 29000, 32.5, 60, -70, 150, 150, 4, True, 1.334577126224269e-02),
    (81, 75000, 32.5, -30, 120, 180, 70, 40, True, 1.277656449414584e-02),
)


@pytest.fixture(params=("python", "cpp", "rust"))
def atmosphere(request: Any) -> Any:
    try:
        return import_module(
            f"GenADCS.backends.{request.param}.environment.atmosphere.NRMLSISE00.nrlmsise00"
        )
    except ImportError as exc:
        pytest.fail(f"{request.param} backend unavailable; build extensions first: {exc}")


@pytest.mark.parametrize("case", UPSTREAM_C_20190709)
def test_density_matches_upstream_c_release(atmosphere: Any, case: tuple) -> None:
    doy, seconds, altitude, latitude, longitude, f107, f107a, ap, effective, expected = case
    density = atmosphere.nrlmsise00_density_geodetic(
        doy,
        float(seconds),
        float(altitude),
        float(latitude),
        float(longitude),
        float(f107),
        float(f107a),
        float(ap),
        effective,
    )
    # Three independent transcriptions of the same arithmetic; worst seen is
    # far below this. A 1e-12 absolute floor would accept zero at 1000 km.
    assert density == pytest.approx(expected, rel=1e-9, abs=0.0)


def test_density_is_continuous_across_the_32_5_km_node(atmosphere: Any) -> None:
    below, at, above = (
        atmosphere.nrlmsise00_density_geodetic(
            172, 29000.0, altitude, 60.0, -70.0, 150.0, 150.0, 4.0, False
        )
        for altitude in (32.499999, 32.5, 32.500001)
    )
    # Upstream C: 1.334577329271709e-02 and 1.334576923176862e-02 on either side.
    assert below > at > above
    assert below == pytest.approx(1.334577329271709e-02, rel=1e-9, abs=0.0)
    assert above == pytest.approx(1.334576923176862e-02, rel=1e-9, abs=0.0)
