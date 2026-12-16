"""CHAOS-8.7 on every backend against chaosmagpy.

Two independent evaluations of the same published model:

* Tabulated values, computed offline with chaosmagpy 0.16 from the official
  ``CHAOS-8.7.mat`` (the B-spline model itself, not the ``.shc`` samples that
  GenADCS reads): time-dependent internal field to degree 20, plus the static
  field to degree 185 where stated. skyfield 1.55
  ``itrs.rotation_at(ts.ut1_jd(utc_jd))`` rotates the GCRF position to ITRS
  and the field back (the models use the UTC date as UT1). Epochs span 2010
  to December 2026.
* A live comparison when chaosmagpy is installed (it is not a GenADCS
  dependency): chaosmagpy reads the packaged ``.shc`` files and evaluates the
  field at random LEO points in the Earth-fixed frame, and the GenADCS
  rotation is applied to both sides, so only the field evaluation is compared
  and the tolerance can be tight.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.helpers.math.frames.conversions import gcrf_to_ecef_matrix
from GenADCS.backends.python.helpers.math.time import utc_jd_to_tt_jd
from GenADCS.tests.conformance._oracles import import_oracle

KERNELS = (
    Path(__file__).resolve().parents[4]
    / "kernels/environment/magnetic_field_model/chaos8"
)

# skyfield (IAU 2000A/2006) and GenADCS (a shorter precession-nutation series)
# rotate up to a few microradians apart, which is up to 0.1 nT on fields up to
# 37,000 nT; worst seen 0.022 nT. Without the frame difference the two
# evaluations agree far better: worst seen 1.7e-5 nT (static part, limited by
# the six decimals of the table) and 1.4e-6 nT (live).
FRAME_ATOL_NT = 0.2
STATIC_ATOL_NT = 1e-3
LIVE_ATOL_NT = 1e-4

# (GCRF position [m], UTC JD, field in GCRF [nT])
CORE_REFERENCE = (
    ((6778137.0, 0.0, 0.0), 2461376.75, (-200.421098, 4501.936715, 26322.246611)),
    ((-2100000.0, 4300000.0, 5000000.0), 2461376.75, (18994.552460, -29928.253014, -13504.860056)),
    ((3000000.0, -5200000.0, -3500000.0), 2458849.5, (22036.399736, -25310.595643, 4186.869650)),
    ((1200000.0, 6900000.0, -1500000.0), 2455197.5, (6945.557003, 13365.994254, 11257.436463)),
    ((-5000000.0, -3000000.0, 4200000.0), 2460310.5, (29607.692139, 19427.447129, 276.262266)),
)
CORE_AND_STATIC_REFERENCE = (
    ((6778137.0, 0.0, 0.0), 2461376.75, (-198.987282, 4501.951938, 26322.192526)),
    ((-2100000.0, 4300000.0, 5000000.0), 2461376.75, (18993.870298, -29928.144763, -13504.384770)),
    ((3000000.0, -5200000.0, -3500000.0), 2458849.5, (22035.686190, -25311.139295, 4186.930874)),
    ((1200000.0, 6900000.0, -1500000.0), 2455197.5, (6945.613863, 13366.128730, 11257.478667)),
    ((-5000000.0, -3000000.0, 4200000.0), 2460310.5, (29607.560751, 19427.384677, 276.061699)),
)


@pytest.mark.parametrize("include_static", (False, True), ids=("core", "core+static"))
@pytest.mark.parametrize("index", range(len(CORE_REFERENCE)))
def test_chaos8_inertial_field_matches_chaosmagpy_reference(
    magnetic_api: Any, index: int, include_static: bool
) -> None:
    table = CORE_AND_STATIC_REFERENCE if include_static else CORE_REFERENCE
    position, utc_jd, expected_nt = table[index]
    field = magnetic_api.CHAOS8(include_static).field(np.array(position), utc_jd)
    np.testing.assert_allclose(
        np.asarray(field) * 1e9, expected_nt, rtol=0, atol=FRAME_ATOL_NT
    )


@pytest.mark.parametrize("index", range(len(CORE_REFERENCE)))
def test_chaos8_static_field_matches_chaosmagpy_reference(
    magnetic_api: Any, index: int
) -> None:
    """The lithospheric part alone, where the frame difference cancels."""
    position, utc_jd, core_nt = CORE_REFERENCE[index]
    static_nt = np.subtract(CORE_AND_STATIC_REFERENCE[index][2], core_nt)
    assert np.abs(static_nt).max() > 0.05  # nT, far above the tolerance
    full = magnetic_api.CHAOS8(True).field(np.array(position), utc_jd)
    core = magnetic_api.CHAOS8(False).field(np.array(position), utc_jd)
    np.testing.assert_allclose(
        (np.asarray(full) - np.asarray(core)) * 1e9, static_nt, rtol=0, atol=STATIC_ATOL_NT
    )


@pytest.mark.parametrize("include_static", (False, True), ids=("core", "core+static"))
def test_chaos8_matches_live_chaosmagpy(magnetic_api: Any, include_static: bool) -> None:
    chaosmagpy = import_oracle("chaosmagpy")
    core = chaosmagpy.load_CHAOS_shcfile(str(KERNELS / "CHAOS-8.7_core.shc"), leap_year=False)
    static = chaosmagpy.load_CHAOS_shcfile(str(KERNELS / "CHAOS-8.7_static.shc"))
    model = magnetic_api.CHAOS8(include_static)
    rng = np.random.default_rng(11)
    for _ in range(12):
        radius = rng.uniform(6.6e6, 7.4e6)
        theta = np.arccos(rng.uniform(-1.0, 1.0))
        phi = rng.uniform(-np.pi, np.pi)
        utc_jd = rng.uniform(2451545.0, 2461400.0)  # 2000 to late 2026
        radial = np.array(
            (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
        )
        south = np.array(
            (np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta))
        )
        east = np.array((-np.sin(phi), np.cos(phi), 0.0))
        arguments = (radius / 1e3, np.degrees(theta), np.degrees(phi))
        b_r, b_t, b_p = core.synth_values_tdep(utc_jd - 2451544.5, *arguments, nmax=20)
        if include_static:
            s_r, s_t, s_p = static.synth_values_static(*arguments, nmax=185)
            b_r, b_t, b_p = b_r + s_r, b_t + s_t, b_p + s_p
        expected_ecef = float(b_r) * radial + float(b_t) * south + float(b_p) * east
        rotation = gcrf_to_ecef_matrix(utc_jd, utc_jd_to_tt_jd(utc_jd))
        field = model.field(rotation.T @ (radius * radial), utc_jd)
        np.testing.assert_allclose(
            rotation @ np.asarray(field) * 1e9, expected_ecef, rtol=0.0, atol=LIVE_ATOL_NT
        )
