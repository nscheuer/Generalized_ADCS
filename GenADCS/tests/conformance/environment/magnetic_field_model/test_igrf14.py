from typing import Any

import numpy as np
import pytest

# (GCRF position [m], UTC JD, IGRF-14 field in GCRF [nT]), computed offline:
# skyfield 1.55 itrs.rotation_at(ts.ut1_jd(utc_jd)) rotates the position to
# ITRS (the models use the UTC date as UT1), ppigrf 2.1.0 igrf_gc (IGRF-14)
# evaluates the field at that geocentric point, and the same rotation takes it
# back to GCRF. Epochs: 2026-12-02T06 and 2020-01-01T00 UTC.
IGRF14_REFERENCE = (
    (
        (6778137.0, 0.0, 0.0),
        2461376.75,
        (-193.051416, 4506.625601, 26316.391831),
    ),
    (
        (-2100000.0, 4300000.0, 5000000.0),
        2461376.75,
        (18992.435161, -29922.189906, -13493.188221),
    ),
    (
        (3000000.0, -5200000.0, -3500000.0),
        2458849.5,
        (22036.735596, -25311.832972, 4187.077180),
    ),
)


@pytest.mark.parametrize("position,utc_jd,expected_nt", IGRF14_REFERENCE)
def test_igrf14_inertial_field_matches_outside_reference(
    magnetic_api: Any, position: Any, utc_jd: float, expected_nt: Any
) -> None:
    field = magnetic_api.IGRF14().field(np.array(position), utc_jd)
    np.testing.assert_allclose(np.asarray(field) * 1e9, expected_nt, rtol=0, atol=1.0)
