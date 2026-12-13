"""SGP4/SDP4 kernel in Numba (WGS-72 constants, improved operation mode).

Port of the reference implementation in D. A. Vallado, P. Crawford,
R. Hujsak and T. S. Kelso, "Revisiting Spacetrack Report #3", AIAA/AAS
Astrodynamics Specialist Conference, 2006, AIAA 2006-6753,
doi:10.2514/6.2006-6753.  The structure follows the paper's C++ code and
its Python translation ``python-sgp4`` by Brandon Rhodes, which is
distributed under the MIT licence, reproduced in full:

    The MIT License (MIT)
    Copyright © 2012–2016 Brandon Rhodes

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the "Software"),
    to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
    THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

Differences from the reference code: the propagation call does not modify the
record (the deep-space resonance integrator restarts from epoch on every
call, which gives the same numbers as the reference's cached restart because
both take the same fixed 720-minute steps), only the improved operation mode
(``opsmode='i'``) is provided, and the record is a flat ``float64`` array so
the kernel can run inside Numba simulation loops.

Units inside the kernel follow the reference: kilometres, minutes, radians
and Earth radii.  :func:`sgp4_gcrf` converts the TEME output to GCRF metres.
"""

import math

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.frames.conversions import _gcrf_to_teme
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tt_jd

# WGS-72 constants used by SGP4 (Vallado et al. 2006, getgravconst 'wgs72').
MU_KM3_S2 = 398600.8
RADIUS_EARTH_KM = 6378.135
XKE = 60.0 / math.sqrt(RADIUS_EARTH_KM**3 / MU_KM3_S2)
TUMIN = 1.0 / XKE
J2 = 0.001082616
J3 = -0.00000253881
J4 = -0.00000165597
J3OJ2 = J3 / J2
TWOPI = 2.0 * math.pi
DEG2RAD = math.pi / 180.0
#: Julian date of the SGP4 epoch origin, 1949 December 31 00:00 UT.
JD_1950 = 2433281.5

# Record layout.  Each name is an index into the float64 record array.
_FIELDS = (
    "epoch_jd", "epoch", "bstar", "ndot", "nddot", "ecco", "argpo", "inclo",
    "mo", "no_kozai", "nodeo", "no_unkozai", "isimp", "method", "aycof",
    "con41", "cc1", "cc4", "cc5", "d2", "d3", "d4", "delmo", "eta", "argpdot",
    "omgcof", "sinmao", "t2cof", "t3cof", "t4cof", "t5cof", "x1mth2", "x7thm1",
    "mdot", "nodedot", "xlcof", "xmcof", "nodecf", "irez", "d2201", "d2211",
    "d3210", "d3222", "d4410", "d4422", "d5220", "d5232", "d5421", "d5433",
    "dedt", "del1", "del2", "del3", "didt", "dmdt", "dnodt", "domdt", "e3",
    "ee2", "peo", "pgho", "pho", "pinco", "plo", "se2", "se3", "sgh2", "sgh3",
    "sgh4", "sh2", "sh3", "si2", "si3", "sl2", "sl3", "sl4", "gsto", "xfact",
    "xgh2", "xgh3", "xgh4", "xh2", "xh3", "xi2", "xi3", "xl2", "xl3", "xl4",
    "xlamo", "zmol", "zmos", "xli", "xni", "a", "alta", "altp", "init_error",
)
RECORD_SIZE = len(_FIELDS)
(
    EPOCH_JD, EPOCH, BSTAR, NDOT, NDDOT, ECCO, ARGPO, INCLO, MO, NO_KOZAI,
    NODEO, NO_UNKOZAI, ISIMP, METHOD, AYCOF, CON41, CC1, CC4, CC5, D2, D3, D4,
    DELMO, ETA, ARGPDOT, OMGCOF, SINMAO, T2COF, T3COF, T4COF, T5COF, X1MTH2,
    X7THM1, MDOT, NODEDOT, XLCOF, XMCOF, NODECF, IREZ, D2201, D2211, D3210,
    D3222, D4410, D4422, D5220, D5232, D5421, D5433, DEDT, DEL1, DEL2, DEL3,
    DIDT, DMDT, DNODT, DOMDT, E3, EE2, PEO, PGHO, PHO, PINCO, PLO, SE2, SE3,
    SGH2, SGH3, SGH4, SH2, SH3, SI2, SI3, SL2, SL3, SL4, GSTO, XFACT, XGH2,
    XGH3, XGH4, XH2, XH3, XI2, XI3, XL2, XL3, XL4, XLAMO, ZMOL, ZMOS, XLI, XNI,
    A, ALTA, ALTP, INIT_ERROR,
) = range(RECORD_SIZE)

#: Messages for the reference error codes, indexed by code.
ERROR_MESSAGES = (
    "",
    "mean eccentricity is outside 0 <= e < 1",
    "mean motion is not positive",
    "perturbed eccentricity is outside 0 <= e <= 1",
    "semi-latus rectum is negative",
    "",
    "satellite has decayed",
)


def error_message(code: int) -> str:
    """Return ``"SGP4 error <code>: <reason>"`` for a reference error code."""
    reason = ERROR_MESSAGES[code] if 0 <= code < len(ERROR_MESSAGES) else "unknown"
    return f"SGP4 error {code}: {reason}"


@njit(cache=True, nogil=True)
def _gstime(jdut1: float) -> float:
    tut1 = (jdut1 - 2451545.0) / 36525.0
    temp = (
        -6.2e-6 * tut1 * tut1 * tut1
        + 0.093104 * tut1 * tut1
        + (876600.0 * 3600 + 8640184.812866) * tut1
        + 67310.54841
    )
    temp = np.fmod(temp * DEG2RAD / 240.0, TWOPI)
    if temp < 0.0:
        temp += TWOPI
    return temp


@njit(cache=True, nogil=True)
def _dpper(rec, t, init, ep, inclp, nodep, argpp, mp):
    """Lunar-solar periodics (reference ``dpper``, improved mode)."""
    zns = 1.19459e-5
    zes = 0.01675
    znl = 1.5835218e-4
    zel = 0.05490
    zm = rec[ZMOS] + zns * t
    if init:
        zm = rec[ZMOS]
    zf = zm + 2.0 * zes * math.sin(zm)
    sinzf = math.sin(zf)
    f2 = 0.5 * sinzf * sinzf - 0.25
    f3 = -0.5 * sinzf * math.cos(zf)
    ses = rec[SE2] * f2 + rec[SE3] * f3
    sis = rec[SI2] * f2 + rec[SI3] * f3
    sls = rec[SL2] * f2 + rec[SL3] * f3 + rec[SL4] * sinzf
    sghs = rec[SGH2] * f2 + rec[SGH3] * f3 + rec[SGH4] * sinzf
    shs = rec[SH2] * f2 + rec[SH3] * f3
    zm = rec[ZMOL] + znl * t
    if init:
        zm = rec[ZMOL]
    zf = zm + 2.0 * zel * math.sin(zm)
    sinzf = math.sin(zf)
    f2 = 0.5 * sinzf * sinzf - 0.25
    f3 = -0.5 * sinzf * math.cos(zf)
    sel = rec[EE2] * f2 + rec[E3] * f3
    sil = rec[XI2] * f2 + rec[XI3] * f3
    sll = rec[XL2] * f2 + rec[XL3] * f3 + rec[XL4] * sinzf
    sghl = rec[XGH2] * f2 + rec[XGH3] * f3 + rec[XGH4] * sinzf
    shll = rec[XH2] * f2 + rec[XH3] * f3
    pe = ses + sel
    pinc = sis + sil
    pl = sls + sll
    pgh = sghs + sghl
    ph = shs + shll
    if not init:
        pe = pe - rec[PEO]
        pinc = pinc - rec[PINCO]
        pl = pl - rec[PLO]
        pgh = pgh - rec[PGHO]
        ph = ph - rec[PHO]
        inclp = inclp + pinc
        ep = ep + pe
        sinip = math.sin(inclp)
        cosip = math.cos(inclp)
        if inclp >= 0.2:
            ph = ph / sinip
            pgh = pgh - cosip * ph
            argpp = argpp + pgh
            nodep = nodep + ph
            mp = mp + pl
        else:
            # Lyddane modification for low inclination.
            sinop = math.sin(nodep)
            cosop = math.cos(nodep)
            alfdp = sinip * sinop
            betdp = sinip * cosop
            dalf = ph * cosop + pinc * cosip * sinop
            dbet = -ph * sinop + pinc * cosip * cosop
            alfdp = alfdp + dalf
            betdp = betdp + dbet
            nodep = np.fmod(nodep, TWOPI)
            xls = mp + argpp + pl + pgh + (cosip - pinc * sinip) * nodep
            xnoh = nodep
            nodep = math.atan2(alfdp, betdp)
            if abs(xnoh - nodep) > math.pi:
                if nodep < xnoh:
                    nodep = nodep + TWOPI
                else:
                    nodep = nodep - TWOPI
            mp = mp + pl
            argpp = xls - mp - cosip * nodep
    return ep, inclp, nodep, argpp, mp


@njit(cache=True, nogil=True)
def _dscom(rec, epoch, ep, argpp, tc, inclp, nodep, np_):
    """Deep-space common terms (reference ``dscom``); fills record fields.

    Returns the locals that ``dsinit`` needs, packed in an array ``w``.
    """
    zes = 0.01675
    zel = 0.05490
    c1ss = 2.9864797e-6
    c1l = 4.7968065e-7
    zsinis = 0.39785416
    zcosis = 0.91744867
    zcosgs = 0.1945905
    zsings = -0.98088458

    nm = np_
    em = ep
    snodm = math.sin(nodep)
    cnodm = math.cos(nodep)
    sinomm = math.sin(argpp)
    cosomm = math.cos(argpp)
    sinim = math.sin(inclp)
    cosim = math.cos(inclp)
    emsq = em * em
    betasq = 1.0 - emsq
    rtemsq = math.sqrt(betasq)

    rec[PEO] = 0.0
    rec[PINCO] = 0.0
    rec[PLO] = 0.0
    rec[PGHO] = 0.0
    rec[PHO] = 0.0
    day = epoch + 18261.5 + tc / 1440.0
    xnodce = np.fmod(4.5236020 - 9.2422029e-4 * day, TWOPI)
    stem = math.sin(xnodce)
    ctem = math.cos(xnodce)
    zcosil = 0.91375164 - 0.03568096 * ctem
    zsinil = math.sqrt(1.0 - zcosil * zcosil)
    zsinhl = 0.089683511 * stem / zsinil
    zcoshl = math.sqrt(1.0 - zsinhl * zsinhl)
    gam = 5.8351514 + 0.0019443680 * day
    zx = 0.39785416 * stem / zsinil
    zy = zcoshl * ctem + 0.91744867 * zsinhl * stem
    zx = math.atan2(zx, zy)
    zx = gam + zx - xnodce
    zcosgl = math.cos(zx)
    zsingl = math.sin(zx)

    zcosg = zcosgs
    zsing = zsings
    zcosi = zcosis
    zsini = zsinis
    zcosh = cnodm
    zsinh = snodm
    cc = c1ss
    xnoi = 1.0 / nm

    ss1 = ss2 = ss3 = ss4 = ss5 = ss6 = ss7 = 0.0
    sz1 = sz2 = sz3 = sz11 = sz12 = sz13 = sz21 = sz22 = sz23 = 0.0
    sz31 = sz32 = sz33 = 0.0
    s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
    z1 = z2 = z3 = z11 = z12 = z13 = z21 = z22 = z23 = z31 = z32 = z33 = 0.0
    for lsflg in range(1, 3):
        a1 = zcosg * zcosh + zsing * zcosi * zsinh
        a3 = -zsing * zcosh + zcosg * zcosi * zsinh
        a7 = -zcosg * zsinh + zsing * zcosi * zcosh
        a8 = zsing * zsini
        a9 = zsing * zsinh + zcosg * zcosi * zcosh
        a10 = zcosg * zsini
        a2 = cosim * a7 + sinim * a8
        a4 = cosim * a9 + sinim * a10
        a5 = -sinim * a7 + cosim * a8
        a6 = -sinim * a9 + cosim * a10

        x1 = a1 * cosomm + a2 * sinomm
        x2 = a3 * cosomm + a4 * sinomm
        x3 = -a1 * sinomm + a2 * cosomm
        x4 = -a3 * sinomm + a4 * cosomm
        x5 = a5 * sinomm
        x6 = a6 * sinomm
        x7 = a5 * cosomm
        x8 = a6 * cosomm

        z31 = 12.0 * x1 * x1 - 3.0 * x3 * x3
        z32 = 24.0 * x1 * x2 - 6.0 * x3 * x4
        z33 = 12.0 * x2 * x2 - 3.0 * x4 * x4
        z1 = 3.0 * (a1 * a1 + a2 * a2) + z31 * emsq
        z2 = 6.0 * (a1 * a3 + a2 * a4) + z32 * emsq
        z3 = 3.0 * (a3 * a3 + a4 * a4) + z33 * emsq
        z11 = -6.0 * a1 * a5 + emsq * (-24.0 * x1 * x7 - 6.0 * x3 * x5)
        z12 = -6.0 * (a1 * a6 + a3 * a5) + emsq * (
            -24.0 * (x2 * x7 + x1 * x8) - 6.0 * (x3 * x6 + x4 * x5)
        )
        z13 = -6.0 * a3 * a6 + emsq * (-24.0 * x2 * x8 - 6.0 * x4 * x6)
        z21 = 6.0 * a2 * a5 + emsq * (24.0 * x1 * x5 - 6.0 * x3 * x7)
        z22 = 6.0 * (a4 * a5 + a2 * a6) + emsq * (
            24.0 * (x2 * x5 + x1 * x6) - 6.0 * (x4 * x7 + x3 * x8)
        )
        z23 = 6.0 * a4 * a6 + emsq * (24.0 * x2 * x6 - 6.0 * x4 * x8)
        z1 = z1 + z1 + betasq * z31
        z2 = z2 + z2 + betasq * z32
        z3 = z3 + z3 + betasq * z33
        s3 = cc * xnoi
        s2 = -0.5 * s3 / rtemsq
        s4 = s3 * rtemsq
        s1 = -15.0 * em * s4
        s5 = x1 * x3 + x2 * x4
        s6 = x2 * x3 + x1 * x4
        s7 = x2 * x4 - x1 * x3

        if lsflg == 1:
            ss1 = s1
            ss2 = s2
            ss3 = s3
            ss4 = s4
            ss5 = s5
            ss6 = s6
            ss7 = s7
            sz1 = z1
            sz2 = z2
            sz3 = z3
            sz11 = z11
            sz12 = z12
            sz13 = z13
            sz21 = z21
            sz22 = z22
            sz23 = z23
            sz31 = z31
            sz32 = z32
            sz33 = z33
            zcosg = zcosgl
            zsing = zsingl
            zcosi = zcosil
            zsini = zsinil
            zcosh = zcoshl * cnodm + zsinhl * snodm
            zsinh = snodm * zcoshl - cnodm * zsinhl
            cc = c1l

    rec[ZMOL] = np.fmod(4.7199672 + 0.22997150 * day - gam, TWOPI)
    rec[ZMOS] = np.fmod(6.2565837 + 0.017201977 * day, TWOPI)

    # Solar terms.
    rec[SE2] = 2.0 * ss1 * ss6
    rec[SE3] = 2.0 * ss1 * ss7
    rec[SI2] = 2.0 * ss2 * sz12
    rec[SI3] = 2.0 * ss2 * (sz13 - sz11)
    rec[SL2] = -2.0 * ss3 * sz2
    rec[SL3] = -2.0 * ss3 * (sz3 - sz1)
    rec[SL4] = -2.0 * ss3 * (-21.0 - 9.0 * emsq) * zes
    rec[SGH2] = 2.0 * ss4 * sz32
    rec[SGH3] = 2.0 * ss4 * (sz33 - sz31)
    rec[SGH4] = -18.0 * ss4 * zes
    rec[SH2] = -2.0 * ss2 * sz22
    rec[SH3] = -2.0 * ss2 * (sz23 - sz21)

    # Lunar terms.
    rec[EE2] = 2.0 * s1 * s6
    rec[E3] = 2.0 * s1 * s7
    rec[XI2] = 2.0 * s2 * z12
    rec[XI3] = 2.0 * s2 * (z13 - z11)
    rec[XL2] = -2.0 * s3 * z2
    rec[XL3] = -2.0 * s3 * (z3 - z1)
    rec[XL4] = -2.0 * s3 * (-21.0 - 9.0 * emsq) * zel
    rec[XGH2] = 2.0 * s4 * z32
    rec[XGH3] = 2.0 * s4 * (z33 - z31)
    rec[XGH4] = -18.0 * s4 * zel
    rec[XH2] = -2.0 * s2 * z22
    rec[XH3] = -2.0 * s2 * (z23 - z21)

    w = np.empty(30)
    w[0] = sinim
    w[1] = cosim
    w[2] = emsq
    w[3] = em
    w[4] = nm
    w[5] = s1
    w[6] = s2
    w[7] = s3
    w[8] = s4
    w[9] = s5
    w[10] = ss1
    w[11] = ss2
    w[12] = ss3
    w[13] = ss4
    w[14] = ss5
    w[15] = sz1
    w[16] = sz3
    w[17] = sz11
    w[18] = sz13
    w[19] = sz21
    w[20] = sz23
    w[21] = sz31
    w[22] = sz33
    w[23] = z1
    w[24] = z3
    w[25] = z11
    w[26] = z13
    w[27] = z21
    w[28] = z23
    w[29] = z31
    return w, z33


@njit(cache=True, nogil=True)
def _dsinit(rec, w, z33, t, tc, xpidot, eccsq, inclm):
    """Deep-space resonance initialisation (reference ``dsinit``)."""
    sinim = w[0]
    cosim = w[1]
    emsq = w[2]
    em = w[3]
    nm = w[4]
    s1, s2, s3, s4, s5 = w[5], w[6], w[7], w[8], w[9]
    ss1, ss2, ss3, ss4, ss5 = w[10], w[11], w[12], w[13], w[14]
    sz1, sz3, sz11, sz13, sz21, sz23, sz31, sz33 = (
        w[15], w[16], w[17], w[18], w[19], w[20], w[21], w[22]
    )
    z1, z3, z11, z13, z21, z23, z31 = w[23], w[24], w[25], w[26], w[27], w[28], w[29]

    q22 = 1.7891679e-6
    q31 = 2.1460748e-6
    q33 = 2.2123015e-7
    root22 = 1.7891679e-6
    root44 = 7.3636953e-9
    root54 = 2.1765803e-9
    rptim = 4.37526908801129966e-3
    root32 = 3.7393792e-7
    root52 = 1.1428639e-7
    x2o3 = 2.0 / 3.0
    znl = 1.5835218e-4
    zns = 1.19459e-5

    irez = 0
    if 0.0034906585 < nm < 0.0052359877:
        irez = 1
    if 8.26e-3 <= nm <= 9.24e-3 and em >= 0.5:
        irez = 2
    rec[IREZ] = irez

    ses = ss1 * zns * ss5
    sis = ss2 * zns * (sz11 + sz13)
    sls = -zns * ss3 * (sz1 + sz3 - 14.0 - 6.0 * emsq)
    sghs = ss4 * zns * (sz31 + sz33 - 6.0)
    shs = -zns * ss2 * (sz21 + sz23)
    if inclm < 5.2359877e-2 or inclm > math.pi - 5.2359877e-2:
        shs = 0.0
    if sinim != 0.0:
        shs = shs / sinim
    sgs = sghs - cosim * shs

    dedt = ses + s1 * znl * s5
    didt = sis + s2 * znl * (z11 + z13)
    dmdt = sls - znl * s3 * (z1 + z3 - 14.0 - 6.0 * emsq)
    sghl = s4 * znl * (z31 + z33 - 6.0)
    shll = -znl * s2 * (z21 + z23)
    if inclm < 5.2359877e-2 or inclm > math.pi - 5.2359877e-2:
        shll = 0.0
    domdt = sgs + sghl
    dnodt = shs
    if sinim != 0.0:
        domdt = domdt - cosim / sinim * shll
        dnodt = dnodt + shll / sinim
    rec[DEDT] = dedt
    rec[DIDT] = didt
    rec[DMDT] = dmdt
    rec[DOMDT] = domdt
    rec[DNODT] = dnodt

    theta = np.fmod(rec[GSTO] + tc * rptim, TWOPI)

    if irez != 0:
        aonv = math.pow(nm / XKE, x2o3)
        if irez == 2:
            cosisq = cosim * cosim
            em = rec[ECCO]
            emsq = eccsq
            eoc = em * emsq
            g201 = -0.306 - (em - 0.64) * 0.440
            if em <= 0.65:
                g211 = 3.616 - 13.2470 * em + 16.2900 * emsq
                g310 = -19.302 + 117.3900 * em - 228.4190 * emsq + 156.5910 * eoc
                g322 = -18.9068 + 109.7927 * em - 214.6334 * emsq + 146.5816 * eoc
                g410 = -41.122 + 242.6940 * em - 471.0940 * emsq + 313.9530 * eoc
                g422 = -146.407 + 841.8800 * em - 1629.014 * emsq + 1083.4350 * eoc
                g520 = -532.114 + 3017.977 * em - 5740.032 * emsq + 3708.2760 * eoc
            else:
                g211 = -72.099 + 331.819 * em - 508.738 * emsq + 266.724 * eoc
                g310 = -346.844 + 1582.851 * em - 2415.925 * emsq + 1246.113 * eoc
                g322 = -342.585 + 1554.908 * em - 2366.899 * emsq + 1215.972 * eoc
                g410 = -1052.797 + 4758.686 * em - 7193.992 * emsq + 3651.957 * eoc
                g422 = -3581.690 + 16178.110 * em - 24462.770 * emsq + 12422.520 * eoc
                if em > 0.715:
                    g520 = -5149.66 + 29936.92 * em - 54087.36 * emsq + 31324.56 * eoc
                else:
                    g520 = 1464.74 - 4664.75 * em + 3763.64 * emsq
            if em < 0.7:
                g533 = -919.22770 + 4988.6100 * em - 9064.7700 * emsq + 5542.21 * eoc
                g521 = -822.71072 + 4568.6173 * em - 8491.4146 * emsq + 5337.524 * eoc
                g532 = -853.66600 + 4690.2500 * em - 8624.7700 * emsq + 5341.4 * eoc
            else:
                g533 = -37995.780 + 161616.52 * em - 229838.20 * emsq + 109377.94 * eoc
                g521 = -51752.104 + 218913.95 * em - 309468.16 * emsq + 146349.42 * eoc
                g532 = -40023.880 + 170470.89 * em - 242699.48 * emsq + 115605.82 * eoc

            sini2 = sinim * sinim
            f220 = 0.75 * (1.0 + 2.0 * cosim + cosisq)
            f221 = 1.5 * sini2
            f321 = 1.875 * sinim * (1.0 - 2.0 * cosim - 3.0 * cosisq)
            f322 = -1.875 * sinim * (1.0 + 2.0 * cosim - 3.0 * cosisq)
            f441 = 35.0 * sini2 * f220
            f442 = 39.3750 * sini2 * sini2
            f522 = 9.84375 * sinim * (
                sini2 * (1.0 - 2.0 * cosim - 5.0 * cosisq)
                + 0.33333333 * (-2.0 + 4.0 * cosim + 6.0 * cosisq)
            )
            f523 = sinim * (
                4.92187512 * sini2 * (-2.0 - 4.0 * cosim + 10.0 * cosisq)
                + 6.56250012 * (1.0 + 2.0 * cosim - 3.0 * cosisq)
            )
            f542 = 29.53125 * sinim * (
                2.0 - 8.0 * cosim + cosisq * (-12.0 + 8.0 * cosim + 10.0 * cosisq)
            )
            f543 = 29.53125 * sinim * (
                -2.0 - 8.0 * cosim + cosisq * (12.0 + 8.0 * cosim - 10.0 * cosisq)
            )
            xno2 = nm * nm
            ainv2 = aonv * aonv
            temp1 = 3.0 * xno2 * ainv2
            temp = temp1 * root22
            rec[D2201] = temp * f220 * g201
            rec[D2211] = temp * f221 * g211
            temp1 = temp1 * aonv
            temp = temp1 * root32
            rec[D3210] = temp * f321 * g310
            rec[D3222] = temp * f322 * g322
            temp1 = temp1 * aonv
            temp = 2.0 * temp1 * root44
            rec[D4410] = temp * f441 * g410
            rec[D4422] = temp * f442 * g422
            temp1 = temp1 * aonv
            temp = temp1 * root52
            rec[D5220] = temp * f522 * g520
            rec[D5232] = temp * f523 * g532
            temp = 2.0 * temp1 * root54
            rec[D5421] = temp * f542 * g521
            rec[D5433] = temp * f543 * g533
            rec[XLAMO] = np.fmod(
                rec[MO] + rec[NODEO] + rec[NODEO] - theta - theta, TWOPI
            )
            rec[XFACT] = (
                rec[MDOT] + dmdt + 2.0 * (rec[NODEDOT] + dnodt - rptim)
                - rec[NO_UNKOZAI]
            )
        if irez == 1:
            g200 = 1.0 + emsq * (-2.5 + 0.8125 * emsq)
            g310 = 1.0 + 2.0 * emsq
            g300 = 1.0 + emsq * (-6.0 + 6.60937 * emsq)
            f220 = 0.75 * (1.0 + cosim) * (1.0 + cosim)
            f311 = 0.9375 * sinim * sinim * (1.0 + 3.0 * cosim) - 0.75 * (1.0 + cosim)
            f330 = 1.0 + cosim
            f330 = 1.875 * f330 * f330 * f330
            del1 = 3.0 * nm * nm * aonv * aonv
            rec[DEL2] = 2.0 * del1 * f220 * g200 * q22
            rec[DEL3] = 3.0 * del1 * f330 * g300 * q33 * aonv
            rec[DEL1] = del1 * f311 * g310 * q31 * aonv
            rec[XLAMO] = np.fmod(rec[MO] + rec[NODEO] + rec[ARGPO] - theta, TWOPI)
            rec[XFACT] = (
                rec[MDOT] + xpidot - rptim + dmdt + domdt + dnodt - rec[NO_UNKOZAI]
            )
        rec[XLI] = rec[XLAMO]
        rec[XNI] = rec[NO_UNKOZAI]


@njit(cache=True, nogil=True)
def _dspace(rec, t, tc, em, argpm, inclm, mm, nodem, nm):
    """Deep-space secular effects and resonance integration (``dspace``)."""
    fasx2 = 0.13130908
    fasx4 = 2.8843198
    fasx6 = 0.37448087
    g22 = 5.7686396
    g32 = 0.95240898
    g44 = 1.8014998
    g52 = 1.0508330
    g54 = 4.4108898
    rptim = 4.37526908801129966e-3
    stepp = 720.0
    stepn = -720.0
    step2 = 259200.0

    irez = int(rec[IREZ])
    theta = np.fmod(rec[GSTO] + tc * rptim, TWOPI)
    em = em + rec[DEDT] * t
    inclm = inclm + rec[DIDT] * t
    argpm = argpm + rec[DOMDT] * t
    nodem = nodem + rec[DNODT] * t
    mm = mm + rec[DMDT] * t

    ft = 0.0
    if irez != 0:
        # Stateless: always restart the fixed-step integrator at epoch.
        atime = 0.0
        xni = rec[NO_UNKOZAI]
        xli = rec[XLAMO]
        delt = stepp if t > 0.0 else stepn
        xndt = 0.0
        xldot = 0.0
        xnddt = 0.0
        while True:
            if irez != 2:
                xndt = (
                    rec[DEL1] * math.sin(xli - fasx2)
                    + rec[DEL2] * math.sin(2.0 * (xli - fasx4))
                    + rec[DEL3] * math.sin(3.0 * (xli - fasx6))
                )
                xldot = xni + rec[XFACT]
                xnddt = (
                    rec[DEL1] * math.cos(xli - fasx2)
                    + 2.0 * rec[DEL2] * math.cos(2.0 * (xli - fasx4))
                    + 3.0 * rec[DEL3] * math.cos(3.0 * (xli - fasx6))
                )
                xnddt = xnddt * xldot
            else:
                xomi = rec[ARGPO] + rec[ARGPDOT] * atime
                x2omi = xomi + xomi
                x2li = xli + xli
                xndt = (
                    rec[D2201] * math.sin(x2omi + xli - g22)
                    + rec[D2211] * math.sin(xli - g22)
                    + rec[D3210] * math.sin(xomi + xli - g32)
                    + rec[D3222] * math.sin(-xomi + xli - g32)
                    + rec[D4410] * math.sin(x2omi + x2li - g44)
                    + rec[D4422] * math.sin(x2li - g44)
                    + rec[D5220] * math.sin(xomi + xli - g52)
                    + rec[D5232] * math.sin(-xomi + xli - g52)
                    + rec[D5421] * math.sin(xomi + x2li - g54)
                    + rec[D5433] * math.sin(-xomi + x2li - g54)
                )
                xldot = xni + rec[XFACT]
                xnddt = (
                    rec[D2201] * math.cos(x2omi + xli - g22)
                    + rec[D2211] * math.cos(xli - g22)
                    + rec[D3210] * math.cos(xomi + xli - g32)
                    + rec[D3222] * math.cos(-xomi + xli - g32)
                    + rec[D5220] * math.cos(xomi + xli - g52)
                    + rec[D5232] * math.cos(-xomi + xli - g52)
                    + 2.0
                    * (
                        rec[D4410] * math.cos(x2omi + x2li - g44)
                        + rec[D4422] * math.cos(x2li - g44)
                        + rec[D5421] * math.cos(xomi + x2li - g54)
                        + rec[D5433] * math.cos(-xomi + x2li - g54)
                    )
                )
                xnddt = xnddt * xldot
            if abs(t - atime) >= stepp:
                xli = xli + xldot * delt + xndt * step2
                xni = xni + xndt * delt + xnddt * step2
                atime = atime + delt
            else:
                ft = t - atime
                break
        nm = xni + xndt * ft + xnddt * ft * ft * 0.5
        xl = xli + xldot * ft + xndt * ft * ft * 0.5
        if irez != 1:
            mm = xl - 2.0 * nodem + 2.0 * theta
        else:
            mm = xl - nodem - argpm + theta
        dndt = nm - rec[NO_UNKOZAI]
        nm = rec[NO_UNKOZAI] + dndt
    return em, argpm, inclm, mm, nodem, nm


@njit(cache=True, nogil=True)
def sgp4_init(
    epoch_jd: float,
    bstar: float,
    ndot: float,
    nddot: float,
    ecco: float,
    argpo: float,
    inclo: float,
    mo: float,
    no_kozai: float,
    nodeo: float,
) -> np.ndarray:
    """Initialise an SGP4/SDP4 record (reference ``sgp4init``, WGS-72, 'i').

    :param epoch_jd: Element-set epoch, UTC Julian date.
    :param bstar: Drag term B* in inverse Earth radii.
    :param ndot: First derivative of mean motion, rad/min^2 (stored only).
    :param nddot: Second derivative of mean motion, rad/min^3 (stored only).
    :param ecco: Eccentricity.
    :param argpo: Argument of perigee, rad.
    :param inclo: Inclination, rad.
    :param mo: Mean anomaly, rad.
    :param no_kozai: Kozai mean motion, rad/min.
    :param nodeo: Right ascension of the ascending node, rad.
    :return: Record array; ``record[INIT_ERROR]`` holds the error code at epoch.
    """
    rec = np.zeros(RECORD_SIZE)
    temp4 = 1.5e-12
    epoch = epoch_jd - JD_1950
    rec[EPOCH_JD] = epoch_jd
    rec[EPOCH] = epoch
    rec[BSTAR] = bstar
    rec[NDOT] = ndot
    rec[NDDOT] = nddot
    rec[ECCO] = ecco
    rec[ARGPO] = argpo
    rec[INCLO] = inclo
    rec[MO] = mo
    rec[NO_KOZAI] = no_kozai
    rec[NODEO] = nodeo

    ss = 78.0 / RADIUS_EARTH_KM + 1.0
    qzms2ttemp = (120.0 - 78.0) / RADIUS_EARTH_KM
    qzms2t = qzms2ttemp * qzms2ttemp * qzms2ttemp * qzms2ttemp
    x2o3 = 2.0 / 3.0

    # initl
    eccsq = ecco * ecco
    omeosq = 1.0 - eccsq
    rteosq = math.sqrt(omeosq)
    cosio = math.cos(inclo)
    cosio2 = cosio * cosio
    ak = math.pow(XKE / no_kozai, x2o3)
    d1 = 0.75 * J2 * (3.0 * cosio2 - 1.0) / (rteosq * omeosq)
    del_ = d1 / (ak * ak)
    adel = ak * (1.0 - del_ * del_ - del_ * (1.0 / 3.0 + 134.0 * del_ * del_ / 81.0))
    del_ = d1 / (adel * adel)
    no_unkozai = no_kozai / (1.0 + del_)
    ao = math.pow(XKE / no_unkozai, x2o3)
    sinio = math.sin(inclo)
    po = ao * omeosq
    con42 = 1.0 - 5.0 * cosio2
    con41 = -con42 - cosio2 - cosio2
    posq = po * po
    rp = ao * (1.0 - ecco)
    gsto = _gstime(epoch + 2433281.5)
    rec[NO_UNKOZAI] = no_unkozai
    rec[CON41] = con41
    rec[GSTO] = gsto

    rec[A] = math.pow(no_unkozai * TUMIN, -2.0 / 3.0)
    rec[ALTA] = rec[A] * (1.0 + ecco) - 1.0
    rec[ALTP] = rec[A] * (1.0 - ecco) - 1.0

    if omeosq >= 0.0 or no_unkozai >= 0.0:
        isimp = 0
        if rp < 220.0 / RADIUS_EARTH_KM + 1.0:
            isimp = 1
        sfour = ss
        qzms24 = qzms2t
        perige = (rp - 1.0) * RADIUS_EARTH_KM
        if perige < 156.0:
            sfour = perige - 78.0
            if perige < 98.0:
                sfour = 20.0
            qzms24temp = (120.0 - sfour) / RADIUS_EARTH_KM
            qzms24 = qzms24temp * qzms24temp * qzms24temp * qzms24temp
            sfour = sfour / RADIUS_EARTH_KM + 1.0
        pinvsq = 1.0 / posq

        tsi = 1.0 / (ao - sfour)
        eta = ao * ecco * tsi
        etasq = eta * eta
        eeta = ecco * eta
        psisq = abs(1.0 - etasq)
        coef = qzms24 * math.pow(tsi, 4.0)
        coef1 = coef / math.pow(psisq, 3.5)
        cc2 = coef1 * no_unkozai * (
            ao * (1.0 + 1.5 * etasq + eeta * (4.0 + etasq))
            + 0.375 * J2 * tsi / psisq * con41 * (8.0 + 3.0 * etasq * (8.0 + etasq))
        )
        cc1 = bstar * cc2
        cc3 = 0.0
        if ecco > 1.0e-4:
            cc3 = -2.0 * coef * tsi * J3OJ2 * no_unkozai * sinio / ecco
        x1mth2 = 1.0 - cosio2
        cc4 = 2.0 * no_unkozai * coef1 * ao * omeosq * (
            eta * (2.0 + 0.5 * etasq)
            + ecco * (0.5 + 2.0 * etasq)
            - J2 * tsi / (ao * psisq)
            * (
                -3.0 * con41 * (1.0 - 2.0 * eeta + etasq * (1.5 - 0.5 * eeta))
                + 0.75 * x1mth2 * (2.0 * etasq - eeta * (1.0 + etasq))
                * math.cos(2.0 * argpo)
            )
        )
        cc5 = 2.0 * coef1 * ao * omeosq * (1.0 + 2.75 * (etasq + eeta) + eeta * etasq)
        cosio4 = cosio2 * cosio2
        temp1 = 1.5 * J2 * pinvsq * no_unkozai
        temp2 = 0.5 * temp1 * J2 * pinvsq
        temp3 = -0.46875 * J4 * pinvsq * pinvsq * no_unkozai
        mdot = (
            no_unkozai
            + 0.5 * temp1 * rteosq * con41
            + 0.0625 * temp2 * rteosq * (13.0 - 78.0 * cosio2 + 137.0 * cosio4)
        )
        argpdot = (
            -0.5 * temp1 * con42
            + 0.0625 * temp2 * (7.0 - 114.0 * cosio2 + 395.0 * cosio4)
            + temp3 * (3.0 - 36.0 * cosio2 + 49.0 * cosio4)
        )
        xhdot1 = -temp1 * cosio
        nodedot = xhdot1 + (
            0.5 * temp2 * (4.0 - 19.0 * cosio2) + 2.0 * temp3 * (3.0 - 7.0 * cosio2)
        ) * cosio
        xpidot = argpdot + nodedot
        omgcof = bstar * cc3 * math.cos(argpo)
        xmcof = 0.0
        if ecco > 1.0e-4:
            xmcof = -x2o3 * coef * bstar / eeta
        nodecf = 3.5 * omeosq * xhdot1 * cc1
        t2cof = 1.5 * cc1
        if abs(cosio + 1.0) > 1.5e-12:
            xlcof = -0.25 * J3OJ2 * sinio * (3.0 + 5.0 * cosio) / (1.0 + cosio)
        else:
            xlcof = -0.25 * J3OJ2 * sinio * (3.0 + 5.0 * cosio) / temp4
        aycof = -0.5 * J3OJ2 * sinio
        delmotemp = 1.0 + eta * math.cos(mo)
        delmo = delmotemp * delmotemp * delmotemp
        sinmao = math.sin(mo)
        x7thm1 = 7.0 * cosio2 - 1.0

        rec[ETA] = eta
        rec[CC1] = cc1
        rec[CC4] = cc4
        rec[CC5] = cc5
        rec[X1MTH2] = x1mth2
        rec[MDOT] = mdot
        rec[ARGPDOT] = argpdot
        rec[NODEDOT] = nodedot
        rec[OMGCOF] = omgcof
        rec[XMCOF] = xmcof
        rec[NODECF] = nodecf
        rec[T2COF] = t2cof
        rec[XLCOF] = xlcof
        rec[AYCOF] = aycof
        rec[DELMO] = delmo
        rec[SINMAO] = sinmao
        rec[X7THM1] = x7thm1

        if TWOPI / no_unkozai >= 225.0:
            # Deep space (SDP4): period of 225 minutes or more.
            rec[METHOD] = 1.0
            isimp = 1
            tc = 0.0
            inclm = inclo
            w, z33 = _dscom(rec, epoch, ecco, argpo, tc, inclo, nodeo, no_unkozai)
            # dpper at init leaves the elements unchanged in improved mode.
            _dsinit(rec, w, z33, 0.0, tc, xpidot, eccsq, inclm)

        rec[ISIMP] = isimp
        if isimp != 1:
            cc1sq = cc1 * cc1
            d2 = 4.0 * ao * tsi * cc1sq
            temp = d2 * tsi * cc1 / 3.0
            d3 = (17.0 * ao + sfour) * temp
            d4 = 0.5 * temp * ao * tsi * (221.0 * ao + 31.0 * sfour) * cc1
            rec[D2] = d2
            rec[D3] = d3
            rec[D4] = d4
            rec[T3COF] = d2 + 2.0 * cc1sq
            rec[T4COF] = 0.25 * (3.0 * d3 + cc1 * (12.0 * d2 + 10.0 * cc1sq))
            rec[T5COF] = 0.2 * (
                3.0 * d4 + 12.0 * cc1 * d3 + 6.0 * d2 * d2
                + 15.0 * cc1sq * (2.0 * d2 + cc1sq)
            )

    err, _, _ = sgp4_teme(rec, 0.0)
    rec[INIT_ERROR] = err
    return rec


@njit(cache=True, nogil=True)
def sgp4_teme(rec: np.ndarray, tsince: float) -> tuple[int, np.ndarray, np.ndarray]:
    """Evaluate SGP4/SDP4 at ``tsince`` minutes from the element epoch.

    :return: ``(error, r_km, v_km_s)`` in TEME.  ``error`` is the reference
        error code (0 for success; 6 still returns the decayed position).
    """
    r = np.full(3, np.nan)
    v = np.full(3, np.nan)
    temp4 = 1.5e-12
    x2o3 = 2.0 / 3.0
    vkmpersec = RADIUS_EARTH_KM * XKE / 60.0
    t = tsince
    deep = rec[METHOD] == 1.0

    xmdf = rec[MO] + rec[MDOT] * t
    argpdf = rec[ARGPO] + rec[ARGPDOT] * t
    nodedf = rec[NODEO] + rec[NODEDOT] * t
    argpm = argpdf
    mm = xmdf
    t2 = t * t
    nodem = nodedf + rec[NODECF] * t2
    tempa = 1.0 - rec[CC1] * t
    tempe = rec[BSTAR] * rec[CC4] * t
    templ = rec[T2COF] * t2

    if rec[ISIMP] != 1.0:
        delomg = rec[OMGCOF] * t
        delmtemp = 1.0 + rec[ETA] * math.cos(xmdf)
        delm = rec[XMCOF] * (delmtemp * delmtemp * delmtemp - rec[DELMO])
        temp = delomg + delm
        mm = xmdf + temp
        argpm = argpdf - temp
        t3 = t2 * t
        t4 = t3 * t
        tempa = tempa - rec[D2] * t2 - rec[D3] * t3 - rec[D4] * t4
        tempe = tempe + rec[BSTAR] * rec[CC5] * (math.sin(mm) - rec[SINMAO])
        templ = templ + rec[T3COF] * t3 + t4 * (rec[T4COF] + t * rec[T5COF])

    nm = rec[NO_UNKOZAI]
    em = rec[ECCO]
    inclm = rec[INCLO]
    if deep:
        em, argpm, inclm, mm, nodem, nm = _dspace(
            rec, t, t, em, argpm, inclm, mm, nodem, nm
        )

    if nm <= 0.0:
        return 2, r, v
    am = math.pow(XKE / nm, x2o3) * tempa * tempa
    nm = XKE / math.pow(am, 1.5)
    em = em - tempe

    if em >= 1.0 or em < -0.001:
        return 1, r, v
    if em < 1.0e-6:
        em = 1.0e-6
    mm = mm + rec[NO_UNKOZAI] * templ
    xlm = mm + argpm + nodem
    nodem = np.fmod(nodem, TWOPI)
    argpm = np.fmod(argpm, TWOPI)
    xlm = np.fmod(xlm, TWOPI)
    mm = np.fmod(xlm - argpm - nodem, TWOPI)

    sinim = math.sin(inclm)
    cosim = math.cos(inclm)

    ep = em
    xincp = inclm
    argpp = argpm
    nodep = nodem
    mp = mm
    sinip = sinim
    cosip = cosim
    aycof = rec[AYCOF]
    xlcof = rec[XLCOF]
    con41 = rec[CON41]
    x1mth2 = rec[X1MTH2]
    x7thm1 = rec[X7THM1]
    if deep:
        ep, xincp, nodep, argpp, mp = _dpper(
            rec, t, False, ep, xincp, nodep, argpp, mp
        )
        if xincp < 0.0:
            xincp = -xincp
            nodep = nodep + math.pi
            argpp = argpp - math.pi
        if ep < 0.0 or ep > 1.0:
            return 3, r, v
        sinip = math.sin(xincp)
        cosip = math.cos(xincp)
        aycof = -0.5 * J3OJ2 * sinip
        if abs(cosip + 1.0) > 1.5e-12:
            xlcof = -0.25 * J3OJ2 * sinip * (3.0 + 5.0 * cosip) / (1.0 + cosip)
        else:
            xlcof = -0.25 * J3OJ2 * sinip * (3.0 + 5.0 * cosip) / temp4

    axnl = ep * math.cos(argpp)
    temp = 1.0 / (am * (1.0 - ep * ep))
    aynl = ep * math.sin(argpp) + temp * aycof
    xl = mp + argpp + nodep + temp * xlcof * axnl

    # Kepler's equation in the long-period variables.
    u = np.fmod(xl - nodep, TWOPI)
    eo1 = u
    tem5 = 9999.9
    ktr = 1
    sineo1 = 0.0
    coseo1 = 0.0
    while abs(tem5) >= 1.0e-12 and ktr <= 10:
        sineo1 = math.sin(eo1)
        coseo1 = math.cos(eo1)
        tem5 = 1.0 - coseo1 * axnl - sineo1 * aynl
        tem5 = (u - aynl * coseo1 + axnl * sineo1 - eo1) / tem5
        if abs(tem5) >= 0.95:
            tem5 = 0.95 if tem5 > 0.0 else -0.95
        eo1 = eo1 + tem5
        ktr = ktr + 1

    ecose = axnl * coseo1 + aynl * sineo1
    esine = axnl * sineo1 - aynl * coseo1
    el2 = axnl * axnl + aynl * aynl
    pl = am * (1.0 - el2)
    if pl < 0.0:
        return 4, r, v

    rl = am * (1.0 - ecose)
    rdotl = math.sqrt(am) * esine / rl
    rvdotl = math.sqrt(pl) / rl
    betal = math.sqrt(1.0 - el2)
    temp = esine / (1.0 + betal)
    sinu = am / rl * (sineo1 - aynl - axnl * temp)
    cosu = am / rl * (coseo1 - axnl + aynl * temp)
    su = math.atan2(sinu, cosu)
    sin2u = (cosu + cosu) * sinu
    cos2u = 1.0 - 2.0 * sinu * sinu
    temp = 1.0 / pl
    temp1 = 0.5 * J2 * temp
    temp2 = temp1 * temp

    if deep:
        cosisq = cosip * cosip
        con41 = 3.0 * cosisq - 1.0
        x1mth2 = 1.0 - cosisq
        x7thm1 = 7.0 * cosisq - 1.0

    mrt = rl * (1.0 - 1.5 * temp2 * betal * con41) + 0.5 * temp1 * x1mth2 * cos2u
    su = su - 0.25 * temp2 * x7thm1 * sin2u
    xnode = nodep + 1.5 * temp2 * cosip * sin2u
    xinc = xincp + 1.5 * temp2 * cosip * sinip * cos2u
    mvt = rdotl - nm * temp1 * x1mth2 * sin2u / XKE
    rvdot = rvdotl + nm * temp1 * (x1mth2 * cos2u + 1.5 * con41) / XKE

    sinsu = math.sin(su)
    cossu = math.cos(su)
    snod = math.sin(xnode)
    cnod = math.cos(xnode)
    sini = math.sin(xinc)
    cosi = math.cos(xinc)
    xmx = -snod * cosi
    xmy = cnod * cosi
    ux = xmx * sinsu + cnod * cossu
    uy = xmy * sinsu + snod * cossu
    uz = sini * sinsu
    vx = xmx * cossu - cnod * sinsu
    vy = xmy * cossu - snod * sinsu
    vz = sini * cossu

    mr = mrt * RADIUS_EARTH_KM
    r[0] = mr * ux
    r[1] = mr * uy
    r[2] = mr * uz
    v[0] = (mvt * ux + rvdot * vx) * vkmpersec
    v[1] = (mvt * uy + rvdot * vy) * vkmpersec
    v[2] = (mvt * uz + rvdot * vz) * vkmpersec
    if mrt < 1.0:
        return 6, r, v
    return 0, r, v


@njit(cache=True, nogil=True)
def sgp4_gcrf(rec: np.ndarray, jd_utc: float) -> tuple[int, np.ndarray, np.ndarray]:
    """Evaluate SGP4 at UTC Julian date ``jd_utc`` and return GCRF SI vectors.

    TEME is rotated to GCRF with the package's IAU-76/80 frame model at TT.
    TEME is quasi-inertial, so velocity is rotated without a transport term.

    :return: ``(error, position_m, velocity_m_s)``.
    """
    tsince = (jd_utc - rec[EPOCH_JD]) * 1440.0
    return sgp4_gcrf_tsince(rec, tsince, jd_utc)


@njit(cache=True, nogil=True)
def sgp4_gcrf_tsince(
    rec: np.ndarray, tsince: float, jd_utc: float
) -> tuple[int, np.ndarray, np.ndarray]:
    """Like :func:`sgp4_gcrf` with the minutes since epoch given directly."""
    err, r_km, v_kms = sgp4_teme(rec, tsince)
    teme_to_gcrf = _gcrf_to_teme(utc_jd_to_tt_jd(jd_utc)).T
    return err, 1000.0 * (teme_to_gcrf @ r_km), 1000.0 * (teme_to_gcrf @ v_kms)
