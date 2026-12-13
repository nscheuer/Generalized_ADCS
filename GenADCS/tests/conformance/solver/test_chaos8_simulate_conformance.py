"""``CHAOS8`` as the magnetic field of ``simulate()`` on every backend.

The noise-free magnetometer reading at t = 0 with the body axes on the
inertial axes is the model field at the initial position. It is compared with
a value computed outside GenADCS: chaosmagpy 0.16 evaluating the official
``CHAOS-8.7.mat`` spline model (time-dependent field to degree 20, plus the
static field to degree 185 when requested) at the geocentric ITRS point, with
skyfield 1.55 ``itrs.rotation_at(ts.ut1_jd(utc_jd))`` for the rotation from
GCRF and back (the models use the UTC date as UT1). The recorded
``magnetic_field`` column is rebuilt in shared Python code after the run, so
the sensor path is what exercises each backend's own evaluation.
"""

import numpy as np
import pytest

from GenADCS.tests.conformance.solver.chaos8_simulate_scenarios import (
    BACKENDS,
    SOLVERS,
    clean_readings,
)

# Field in GCRF [nT] at POSITION_M and EPOCH_UTC_JD from chaosmagpy (see above).
REFERENCE_NT = {
    False: (29607.692139, 19427.447129, 276.262266),
    True: (29607.560751, 19427.384677, 276.061699),
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver_name", SOLVERS)
@pytest.mark.parametrize("include_static", (False, True), ids=("core", "core+static"))
def test_first_reading_matches_chaosmagpy(
    include_static: bool, solver_name: str, backend: str
) -> None:
    reading_nt = clean_readings(include_static, solver_name, backend)[0] * 1e9
    # skyfield uses IAU 2000A/2006 and GenADCS a shorter precession-nutation
    # series, so the two rotations differ by up to a few microradians: up to
    # 0.1 nT on a 35,000 nT field. Worst seen 0.009 nT.
    np.testing.assert_allclose(
        reading_nt, REFERENCE_NT[include_static], rtol=0.0, atol=0.2
    )
    # The static field moves the answer by less than that budget here, so the
    # switch itself is checked on the difference, which the frames cancel in.
    static_part = np.subtract(REFERENCE_NT[True], REFERENCE_NT[False])
    difference = (
        clean_readings(True, solver_name, backend)[0]
        - clean_readings(False, solver_name, backend)[0]
    ) * 1e9
    # Worst seen 1.4e-6 nT (the reference is tabulated to six decimals).
    np.testing.assert_allclose(difference, static_part, rtol=0.0, atol=1e-3)
