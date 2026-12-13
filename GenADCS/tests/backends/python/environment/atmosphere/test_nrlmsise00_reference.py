"""The NRLMSISE-00 core against the official 17-case test output.

The reference is section 7, "Testing Output", of the DOCUMENTATION file in
D. Brodowski's C release of NRLMSISE-00 (release 20151122,
https://www.brodo.de/space/nrlmsise/), the output of ``nrlmsise-00_test.c``.
Its closing note states that the values equal those of the official Fortran
package. Inputs are those of ``nrlmsise-00_test.c``: every case starts from
day 172, 29000 s UT, 400 km, 60 deg N, 70 deg W, 16 h local time,
F10.7 = F10.7A = 150, Ap = 4, and changes the listed entries. Cases 16 and 17
use the seven-value Ap history (all 100), which switches the storm-time mode
on.

The table gives number densities in cm^-3 and mass density in g/cm^3; the
GenADCS core returns m^-3 and kg/m^3. The local times of the table do not
follow from its UT and longitude, so only the core, which takes the local
time as an input, can run it; the public entry points derive the local time
and are checked on all three backends in
``tests/conformance/environment/atmosphere/test_nrlmsise00.py``.
"""

import numpy as np
import pytest

from GenADCS.backends.python.environment.atmosphere.NRMLSISE00._nrlmsise00_core import (
    msis_gtd7,
)

BASE = {
    "doy": 172, "sec": 29000.0, "alt": 400.0, "lat": 60.0, "lon": -70.0,
    "lst": 16.0, "f107a": 150.0, "f107": 150.0, "ap": 4.0, "ap_history": False,
}
CHANGES = (
    {},
    {"doy": 81},
    {"sec": 75000.0, "alt": 1000.0},
    {"alt": 100.0},
    {"lat": 0.0},
    {"lon": 0.0},
    {"lst": 4.0},
    {"f107a": 70.0},
    {"f107": 180.0},
    {"ap": 40.0},
    {"alt": 0.0},
    {"alt": 10.0},
    {"alt": 30.0},
    {"alt": 50.0},
    {"alt": 70.0},
    {"ap_history": True},
    {"ap_history": True, "alt": 100.0},
)
# He, O, N2, O2, Ar [cm^-3], mass density [g/cm^3], H, N, anomalous O [cm^-3],
# exospheric temperature, temperature at altitude [K].
OFFICIAL_OUTPUT = (
    (6.665177E+05, 1.138806E+08, 1.998211E+07, 4.022764E+05, 3.557465E+03, 4.074714E-15, 3.475312E+04, 4.095913E+06, 2.667273E+04, 1.250540E+03, 1.241416E+03),
    (3.407293E+06, 1.586333E+08, 1.391117E+07, 3.262560E+05, 1.559618E+03, 5.001846E-15, 4.854208E+04, 4.380967E+06, 6.956682E+03, 1.166754E+03, 1.161710E+03),
    (1.123767E+05, 6.934130E+04, 4.247105E+01, 1.322750E-01, 2.618848E-05, 2.756772E-18, 2.016750E+04, 5.741256E+03, 2.374394E+04, 1.239892E+03, 1.239891E+03),
    (5.411554E+07, 1.918893E+11, 6.115826E+12, 1.225201E+12, 6.023212E+10, 3.584426E-10, 1.059880E+07, 2.615737E+05, 2.819879E-42, 1.027318E+03, 2.068878E+02),
    (1.851122E+06, 1.476555E+08, 1.579356E+07, 2.633795E+05, 1.588781E+03, 4.809630E-15, 5.816167E+04, 5.478984E+06, 1.264446E+03, 1.212396E+03, 1.208135E+03),
    (8.673095E+05, 1.278862E+08, 1.822577E+07, 2.922214E+05, 2.402962E+03, 4.355866E-15, 3.686389E+04, 3.897276E+06, 2.667273E+04, 1.220146E+03, 1.212712E+03),
    (5.776251E+05, 6.979139E+07, 1.236814E+07, 2.492868E+05, 1.405739E+03, 2.470651E-15, 5.291986E+04, 1.069814E+06, 2.667273E+04, 1.116385E+03, 1.112999E+03),
    (3.740304E+05, 4.782720E+07, 5.240380E+06, 1.759875E+05, 5.501649E+02, 1.571889E-15, 8.896776E+04, 1.979741E+06, 9.121815E+03, 1.031247E+03, 1.024848E+03),
    (6.748339E+05, 1.245315E+08, 2.369010E+07, 4.911583E+05, 4.578781E+03, 4.564420E-15, 3.244595E+04, 5.370833E+06, 2.667273E+04, 1.306052E+03, 1.293374E+03),
    (5.528601E+05, 1.198041E+08, 3.495798E+07, 9.339618E+05, 1.096255E+04, 4.974543E-15, 2.686428E+04, 4.889974E+06, 2.805445E+04, 1.361868E+03, 1.347389E+03),
    (1.375488E+14, 0.000000E+00, 2.049687E+19, 5.498695E+18, 2.451733E+17, 1.261066E-03, 0.000000E+00, 0.000000E+00, 0.000000E+00, 1.027318E+03, 2.814648E+02),
    (4.427443E+13, 0.000000E+00, 6.597567E+18, 1.769929E+18, 7.891680E+16, 4.059139E-04, 0.000000E+00, 0.000000E+00, 0.000000E+00, 1.027318E+03, 2.274180E+02),
    (2.127829E+12, 0.000000E+00, 3.170791E+17, 8.506280E+16, 3.792741E+15, 1.950822E-05, 0.000000E+00, 0.000000E+00, 0.000000E+00, 1.027318E+03, 2.374389E+02),
    (1.412184E+11, 0.000000E+00, 2.104370E+16, 5.645392E+15, 2.517142E+14, 1.294709E-06, 0.000000E+00, 0.000000E+00, 0.000000E+00, 1.027318E+03, 2.795551E+02),
    (1.254884E+10, 0.000000E+00, 1.874533E+15, 4.923051E+14, 2.239685E+13, 1.147668E-07, 0.000000E+00, 0.000000E+00, 0.000000E+00, 1.027318E+03, 2.190732E+02),
    (5.196477E+05, 1.274494E+08, 4.850450E+07, 1.720838E+06, 2.354487E+04, 5.881940E-15, 2.500078E+04, 6.279210E+06, 2.667273E+04, 1.426412E+03, 1.408608E+03),
    (4.260860E+07, 1.241342E+11, 4.929562E+12, 1.048407E+12, 4.993465E+10, 2.914304E-10, 8.831229E+06, 2.252516E+05, 2.415246E-42, 1.027318E+03, 1.934071E+02),
)
# cm^-3 -> m^-3 for the eight number densities, g/cm^3 -> kg/m^3 for d[5].
TO_SI = np.array([1e6, 1e6, 1e6, 1e6, 1e6, 1e3, 1e6, 1e6, 1e6])


@pytest.mark.parametrize("case", range(17), ids=[f"case{k + 1}" for k in range(17)])
def test_core_matches_official_test_output(case: int) -> None:
    inputs = BASE | CHANGES[case]
    ap_history = np.full(7, 100.0 if inputs["ap_history"] else -1.0)
    output = msis_gtd7(
        inputs["doy"], inputs["sec"], inputs["alt"], inputs["lat"], inputs["lon"],
        inputs["lst"], inputs["f107a"], inputs["f107"], inputs["ap"], ap_history,
        False,
    )
    expected = np.array(OFFICIAL_OUTPUT[case])
    # The table is printed to seven significant digits. The anomalous oxygen
    # of cases 4 and 17 (about 1e-42 cm^-3) is below any meaning, and the
    # Fortran release prints it as zero; atol covers it.
    np.testing.assert_allclose(
        output.d, expected[:9] * TO_SI, rtol=1e-6, atol=1e-30
    )
    np.testing.assert_allclose(output.t, expected[9:], rtol=1e-6, atol=0.0)
