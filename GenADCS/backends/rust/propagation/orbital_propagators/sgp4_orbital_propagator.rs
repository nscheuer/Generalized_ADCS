//! SGP4/SDP4 orbit propagation (WGS-72 constants, improved operation mode).
//!
//! Port of the reference implementation in D. A. Vallado, P. Crawford,
//! R. Hujsak and T. S. Kelso, "Revisiting Spacetrack Report #3", AIAA/AAS
//! Astrodynamics Specialist Conference, 2006, AIAA 2006-6753,
//! doi:10.2514/6.2006-6753. The structure follows the paper's C++ code and
//! its Python translation python-sgp4 by Brandon Rhodes, distributed under
//! the MIT licence below. The propagation call does not modify the record:
//! the deep-space resonance integrator restarts from epoch on every call,
//! which gives the reference's numbers because both take the same 720-minute
//! steps.
//!
//! The MIT License (MIT)
//! Copyright © 2012–2016 Brandon Rhodes
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the "Software"),
//! to deal in the Software without restriction, including without limitation
//! the rights to use, copy, modify, merge, publish, distribute, sublicense,
//! and/or sell copies of the Software, and to permit persons to whom the
//! Software is furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
//! THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
//! FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
//! DEALINGS IN THE SOFTWARE.

// The state crate also compiles this module without a dependency on ADCS.
#[allow(dead_code)]
#[path = "../../hardware/ADCS_subsystem/state_layout.rs"]
mod state_layout;

use state_layout::{BASE_SIZE, POSITION, VELOCITY};

use std::f64::consts::PI;

#[allow(dead_code)]
#[path = "../../helpers/math/time/time_grid.rs"]
mod time_grid;
use self::time_grid::split_duration;

const TWO_PI: f64 = 2.0 * PI;
const DEG2RAD: f64 = PI / 180.0;
const MU_KM3_S2: f64 = 398600.8;
const RADIUS_EARTH_KM: f64 = 6378.135;
const J2: f64 = 0.001082616;
const J3: f64 = -0.00000253881;
const J4: f64 = -0.00000165597;
const J3OJ2: f64 = J3 / J2;
const JD_1950: f64 = 2433281.5;

fn xke() -> f64 {
    60.0 / (RADIUS_EARTH_KM * RADIUS_EARTH_KM * RADIUS_EARTH_KM / MU_KM3_S2).sqrt()
}

/// C `fmod`: the remainder has the sign of the dividend.
fn fmod(x: f64, y: f64) -> f64 {
    x % y
}

/// Mean elements accepted by [`sgp4_init`] (radians, rad/min, UTC Julian date).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sgp4Elements {
    pub epoch_jd: f64,
    pub bstar: f64,
    pub ndot: f64,
    pub nddot: f64,
    pub ecco: f64,
    pub argpo: f64,
    pub inclo: f64,
    pub mo: f64,
    pub no_kozai: f64,
    pub nodeo: f64,
}

/// Initialised SGP4/SDP4 state (reference "satrec" without per-call fields).
#[derive(Clone, Debug, Default)]
pub struct Sgp4Record {
    pub elements: Sgp4Elements,
    pub epoch: f64,
    pub no_unkozai: f64,
    pub isimp: i32,
    pub deep_space: bool,
    pub aycof: f64,
    pub con41: f64,
    pub cc1: f64,
    pub cc4: f64,
    pub cc5: f64,
    pub d2: f64,
    pub d3: f64,
    pub d4: f64,
    pub delmo: f64,
    pub eta: f64,
    pub argpdot: f64,
    pub omgcof: f64,
    pub sinmao: f64,
    pub t2cof: f64,
    pub t3cof: f64,
    pub t4cof: f64,
    pub t5cof: f64,
    pub x1mth2: f64,
    pub x7thm1: f64,
    pub mdot: f64,
    pub nodedot: f64,
    pub xlcof: f64,
    pub xmcof: f64,
    pub nodecf: f64,
    pub irez: i32,
    pub d2201: f64,
    pub d2211: f64,
    pub d3210: f64,
    pub d3222: f64,
    pub d4410: f64,
    pub d4422: f64,
    pub d5220: f64,
    pub d5232: f64,
    pub d5421: f64,
    pub d5433: f64,
    pub dedt: f64,
    pub del1: f64,
    pub del2: f64,
    pub del3: f64,
    pub didt: f64,
    pub dmdt: f64,
    pub dnodt: f64,
    pub domdt: f64,
    pub e3: f64,
    pub ee2: f64,
    pub peo: f64,
    pub pgho: f64,
    pub pho: f64,
    pub pinco: f64,
    pub plo: f64,
    pub se2: f64,
    pub se3: f64,
    pub sgh2: f64,
    pub sgh3: f64,
    pub sgh4: f64,
    pub sh2: f64,
    pub sh3: f64,
    pub si2: f64,
    pub si3: f64,
    pub sl2: f64,
    pub sl3: f64,
    pub sl4: f64,
    pub gsto: f64,
    pub xfact: f64,
    pub xgh2: f64,
    pub xgh3: f64,
    pub xgh4: f64,
    pub xh2: f64,
    pub xh3: f64,
    pub xi2: f64,
    pub xi3: f64,
    pub xl2: f64,
    pub xl3: f64,
    pub xl4: f64,
    pub xlamo: f64,
    pub zmol: f64,
    pub zmos: f64,
    /// Semi-major axis, Earth radii.
    pub a: f64,
    /// Reference error code at the epoch.
    pub init_error: i32,
}

fn gstime(jdut1: f64) -> f64 {
    let tut1 = (jdut1 - 2451545.0) / 36525.0;
    let mut temp = -6.2e-6 * tut1 * tut1 * tut1
        + 0.093104 * tut1 * tut1
        + (876600.0 * 3600.0 + 8640184.812866) * tut1
        + 67310.54841;
    temp = fmod(temp * DEG2RAD / 240.0, TWO_PI);
    if temp < 0.0 {
        temp += TWO_PI;
    }
    temp
}

/// Lunar-solar periodics (reference `dpper`, improved mode).
fn dpper(
    rec: &Sgp4Record,
    t: f64,
    init: bool,
    ep: &mut f64,
    inclp: &mut f64,
    nodep: &mut f64,
    argpp: &mut f64,
    mp: &mut f64,
) {
    let (zns, zes, znl, zel) = (1.19459e-5, 0.01675, 1.5835218e-4, 0.05490);
    let mut zm = if init { rec.zmos } else { rec.zmos + zns * t };
    let mut zf = zm + 2.0 * zes * zm.sin();
    let mut sinzf = zf.sin();
    let mut f2 = 0.5 * sinzf * sinzf - 0.25;
    let mut f3 = -0.5 * sinzf * zf.cos();
    let ses = rec.se2 * f2 + rec.se3 * f3;
    let sis = rec.si2 * f2 + rec.si3 * f3;
    let sls = rec.sl2 * f2 + rec.sl3 * f3 + rec.sl4 * sinzf;
    let sghs = rec.sgh2 * f2 + rec.sgh3 * f3 + rec.sgh4 * sinzf;
    let shs = rec.sh2 * f2 + rec.sh3 * f3;
    zm = if init { rec.zmol } else { rec.zmol + znl * t };
    zf = zm + 2.0 * zel * zm.sin();
    sinzf = zf.sin();
    f2 = 0.5 * sinzf * sinzf - 0.25;
    f3 = -0.5 * sinzf * zf.cos();
    let sel = rec.ee2 * f2 + rec.e3 * f3;
    let sil = rec.xi2 * f2 + rec.xi3 * f3;
    let sll = rec.xl2 * f2 + rec.xl3 * f3 + rec.xl4 * sinzf;
    let sghl = rec.xgh2 * f2 + rec.xgh3 * f3 + rec.xgh4 * sinzf;
    let shll = rec.xh2 * f2 + rec.xh3 * f3;
    let (mut pe, mut pinc, mut pl, mut pgh, mut ph) =
        (ses + sel, sis + sil, sls + sll, sghs + sghl, shs + shll);
    if init {
        return;
    }
    pe -= rec.peo;
    pinc -= rec.pinco;
    pl -= rec.plo;
    pgh -= rec.pgho;
    ph -= rec.pho;
    *inclp += pinc;
    *ep += pe;
    let (sinip, cosip) = (inclp.sin(), inclp.cos());
    if *inclp >= 0.2 {
        ph /= sinip;
        pgh -= cosip * ph;
        *argpp += pgh;
        *nodep += ph;
        *mp += pl;
    } else {
        // Lyddane modification for low inclination.
        let (sinop, cosop) = (nodep.sin(), nodep.cos());
        let mut alfdp = sinip * sinop;
        let mut betdp = sinip * cosop;
        let dalf = ph * cosop + pinc * cosip * sinop;
        let dbet = -ph * sinop + pinc * cosip * cosop;
        alfdp += dalf;
        betdp += dbet;
        *nodep = fmod(*nodep, TWO_PI);
        let xls = *mp + *argpp + pl + pgh + (cosip - pinc * sinip) * *nodep;
        let xnoh = *nodep;
        *nodep = alfdp.atan2(betdp);
        if (xnoh - *nodep).abs() > PI {
            if *nodep < xnoh {
                *nodep += TWO_PI;
            } else {
                *nodep -= TWO_PI;
            }
        }
        *mp += pl;
        *argpp = xls - *mp - cosip * *nodep;
    }
}

/// Locals of `dscom` that `dsinit` needs.
#[derive(Default)]
struct DscomOut {
    sinim: f64,
    cosim: f64,
    emsq: f64,
    em: f64,
    nm: f64,
    s1: f64,
    s2: f64,
    s3: f64,
    s4: f64,
    s5: f64,
    ss1: f64,
    ss2: f64,
    ss3: f64,
    ss4: f64,
    ss5: f64,
    sz1: f64,
    sz3: f64,
    sz11: f64,
    sz13: f64,
    sz21: f64,
    sz23: f64,
    sz31: f64,
    sz33: f64,
    z1: f64,
    z3: f64,
    z11: f64,
    z13: f64,
    z21: f64,
    z23: f64,
    z31: f64,
    z33: f64,
}

/// Deep-space common terms (reference `dscom`); fills record fields.
fn dscom(rec: &mut Sgp4Record, epoch: f64, ep: f64, argpp: f64, tc: f64, inclp: f64, nodep: f64, np: f64) -> DscomOut {
    let (zes, zel, c1ss, c1l) = (0.01675, 0.05490, 2.9864797e-6, 4.7968065e-7);
    let (zsinis, zcosis, zcosgs, zsings) = (0.39785416, 0.91744867, 0.1945905, -0.98088458);
    let mut o = DscomOut {
        nm: np,
        em: ep,
        ..Default::default()
    };
    let (snodm, cnodm) = (nodep.sin(), nodep.cos());
    let (sinomm, cosomm) = (argpp.sin(), argpp.cos());
    o.sinim = inclp.sin();
    o.cosim = inclp.cos();
    o.emsq = o.em * o.em;
    let betasq = 1.0 - o.emsq;
    let rtemsq = betasq.sqrt();
    rec.peo = 0.0;
    rec.pinco = 0.0;
    rec.plo = 0.0;
    rec.pgho = 0.0;
    rec.pho = 0.0;
    let day = epoch + 18261.5 + tc / 1440.0;
    let xnodce = fmod(4.5236020 - 9.2422029e-4 * day, TWO_PI);
    let (stem, ctem) = (xnodce.sin(), xnodce.cos());
    let zcosil = 0.91375164 - 0.03568096 * ctem;
    let zsinil = (1.0 - zcosil * zcosil).sqrt();
    let zsinhl = 0.089683511 * stem / zsinil;
    let zcoshl = (1.0 - zsinhl * zsinhl).sqrt();
    let gam = 5.8351514 + 0.0019443680 * day;
    let mut zx = 0.39785416 * stem / zsinil;
    let zy = zcoshl * ctem + 0.91744867 * zsinhl * stem;
    zx = zx.atan2(zy);
    zx = gam + zx - xnodce;
    let (zcosgl, zsingl) = (zx.cos(), zx.sin());

    let (mut zcosg, mut zsing, mut zcosi, mut zsini) = (zcosgs, zsings, zcosis, zsinis);
    let (mut zcosh, mut zsinh, mut cc) = (cnodm, snodm, c1ss);
    let xnoi = 1.0 / o.nm;
    let (mut s6, mut s7, mut ss6, mut ss7) = (0.0, 0.0, 0.0, 0.0);
    let (mut sz2, mut sz12, mut sz22, mut sz32) = (0.0, 0.0, 0.0, 0.0);
    let (mut z2, mut z12, mut z22, mut z32) = (0.0, 0.0, 0.0, 0.0);
    for lsflg in 1..=2 {
        let a1 = zcosg * zcosh + zsing * zcosi * zsinh;
        let a3 = -zsing * zcosh + zcosg * zcosi * zsinh;
        let a7 = -zcosg * zsinh + zsing * zcosi * zcosh;
        let a8 = zsing * zsini;
        let a9 = zsing * zsinh + zcosg * zcosi * zcosh;
        let a10 = zcosg * zsini;
        let a2 = o.cosim * a7 + o.sinim * a8;
        let a4 = o.cosim * a9 + o.sinim * a10;
        let a5 = -o.sinim * a7 + o.cosim * a8;
        let a6 = -o.sinim * a9 + o.cosim * a10;
        let x1 = a1 * cosomm + a2 * sinomm;
        let x2 = a3 * cosomm + a4 * sinomm;
        let x3 = -a1 * sinomm + a2 * cosomm;
        let x4 = -a3 * sinomm + a4 * cosomm;
        let x5 = a5 * sinomm;
        let x6 = a6 * sinomm;
        let x7 = a5 * cosomm;
        let x8 = a6 * cosomm;
        let emsq = o.emsq;
        o.z31 = 12.0 * x1 * x1 - 3.0 * x3 * x3;
        z32 = 24.0 * x1 * x2 - 6.0 * x3 * x4;
        o.z33 = 12.0 * x2 * x2 - 3.0 * x4 * x4;
        o.z1 = 3.0 * (a1 * a1 + a2 * a2) + o.z31 * emsq;
        z2 = 6.0 * (a1 * a3 + a2 * a4) + z32 * emsq;
        o.z3 = 3.0 * (a3 * a3 + a4 * a4) + o.z33 * emsq;
        o.z11 = -6.0 * a1 * a5 + emsq * (-24.0 * x1 * x7 - 6.0 * x3 * x5);
        z12 = -6.0 * (a1 * a6 + a3 * a5)
            + emsq * (-24.0 * (x2 * x7 + x1 * x8) - 6.0 * (x3 * x6 + x4 * x5));
        o.z13 = -6.0 * a3 * a6 + emsq * (-24.0 * x2 * x8 - 6.0 * x4 * x6);
        o.z21 = 6.0 * a2 * a5 + emsq * (24.0 * x1 * x5 - 6.0 * x3 * x7);
        z22 = 6.0 * (a4 * a5 + a2 * a6)
            + emsq * (24.0 * (x2 * x5 + x1 * x6) - 6.0 * (x4 * x7 + x3 * x8));
        o.z23 = 6.0 * a4 * a6 + emsq * (24.0 * x2 * x6 - 6.0 * x4 * x8);
        o.z1 = o.z1 + o.z1 + betasq * o.z31;
        z2 = z2 + z2 + betasq * z32;
        o.z3 = o.z3 + o.z3 + betasq * o.z33;
        o.s3 = cc * xnoi;
        o.s2 = -0.5 * o.s3 / rtemsq;
        o.s4 = o.s3 * rtemsq;
        o.s1 = -15.0 * o.em * o.s4;
        o.s5 = x1 * x3 + x2 * x4;
        s6 = x2 * x3 + x1 * x4;
        s7 = x2 * x4 - x1 * x3;
        if lsflg == 1 {
            o.ss1 = o.s1;
            o.ss2 = o.s2;
            o.ss3 = o.s3;
            o.ss4 = o.s4;
            o.ss5 = o.s5;
            ss6 = s6;
            ss7 = s7;
            o.sz1 = o.z1;
            sz2 = z2;
            o.sz3 = o.z3;
            o.sz11 = o.z11;
            sz12 = z12;
            o.sz13 = o.z13;
            o.sz21 = o.z21;
            sz22 = z22;
            o.sz23 = o.z23;
            o.sz31 = o.z31;
            sz32 = z32;
            o.sz33 = o.z33;
            zcosg = zcosgl;
            zsing = zsingl;
            zcosi = zcosil;
            zsini = zsinil;
            zcosh = zcoshl * cnodm + zsinhl * snodm;
            zsinh = snodm * zcoshl - cnodm * zsinhl;
            cc = c1l;
        }
    }
    rec.zmol = fmod(4.7199672 + 0.22997150 * day - gam, TWO_PI);
    rec.zmos = fmod(6.2565837 + 0.017201977 * day, TWO_PI);
    let emsq = o.emsq;
    rec.se2 = 2.0 * o.ss1 * ss6;
    rec.se3 = 2.0 * o.ss1 * ss7;
    rec.si2 = 2.0 * o.ss2 * sz12;
    rec.si3 = 2.0 * o.ss2 * (o.sz13 - o.sz11);
    rec.sl2 = -2.0 * o.ss3 * sz2;
    rec.sl3 = -2.0 * o.ss3 * (o.sz3 - o.sz1);
    rec.sl4 = -2.0 * o.ss3 * (-21.0 - 9.0 * emsq) * zes;
    rec.sgh2 = 2.0 * o.ss4 * sz32;
    rec.sgh3 = 2.0 * o.ss4 * (o.sz33 - o.sz31);
    rec.sgh4 = -18.0 * o.ss4 * zes;
    rec.sh2 = -2.0 * o.ss2 * sz22;
    rec.sh3 = -2.0 * o.ss2 * (o.sz23 - o.sz21);
    rec.ee2 = 2.0 * o.s1 * s6;
    rec.e3 = 2.0 * o.s1 * s7;
    rec.xi2 = 2.0 * o.s2 * z12;
    rec.xi3 = 2.0 * o.s2 * (o.z13 - o.z11);
    rec.xl2 = -2.0 * o.s3 * z2;
    rec.xl3 = -2.0 * o.s3 * (o.z3 - o.z1);
    rec.xl4 = -2.0 * o.s3 * (-21.0 - 9.0 * emsq) * zel;
    rec.xgh2 = 2.0 * o.s4 * z32;
    rec.xgh3 = 2.0 * o.s4 * (o.z33 - o.z31);
    rec.xgh4 = -18.0 * o.s4 * zel;
    rec.xh2 = -2.0 * o.s2 * z22;
    rec.xh3 = -2.0 * o.s2 * (o.z23 - o.z21);
    o
}

/// Deep-space resonance initialisation (reference `dsinit`).
fn dsinit(rec: &mut Sgp4Record, w: &DscomOut, tc: f64, xpidot: f64, eccsq: f64, inclm: f64) {
    let (q22, q31, q33) = (1.7891679e-6, 2.1460748e-6, 2.2123015e-7);
    let (root22, root44, root54) = (1.7891679e-6, 7.3636953e-9, 2.1765803e-9);
    // Vallado SGP4 literal, kept verbatim to match the Python and C++ kernels.
    #[allow(clippy::excessive_precision)]
    let rptim = 4.37526908801129966e-3;
    let (root32, root52) = (3.7393792e-7, 1.1428639e-7);
    let (znl, zns) = (1.5835218e-4, 1.19459e-5);
    let x2o3 = 2.0 / 3.0;
    let (sinim, cosim, nm) = (w.sinim, w.cosim, w.nm);
    let mut em = w.em;
    let mut emsq = w.emsq;
    let mut irez = 0;
    if 0.0034906585 < nm && nm < 0.0052359877 {
        irez = 1;
    }
    if (8.26e-3..=9.24e-3).contains(&nm) && em >= 0.5 {
        irez = 2;
    }
    rec.irez = irez;

    let ses = w.ss1 * zns * w.ss5;
    let sis = w.ss2 * zns * (w.sz11 + w.sz13);
    let sls = -zns * w.ss3 * (w.sz1 + w.sz3 - 14.0 - 6.0 * emsq);
    let sghs = w.ss4 * zns * (w.sz31 + w.sz33 - 6.0);
    let mut shs = -zns * w.ss2 * (w.sz21 + w.sz23);
    if inclm < 5.2359877e-2 || inclm > PI - 5.2359877e-2 {
        shs = 0.0;
    }
    if sinim != 0.0 {
        shs /= sinim;
    }
    let sgs = sghs - cosim * shs;
    rec.dedt = ses + w.s1 * znl * w.s5;
    rec.didt = sis + w.s2 * znl * (w.z11 + w.z13);
    rec.dmdt = sls - znl * w.s3 * (w.z1 + w.z3 - 14.0 - 6.0 * emsq);
    let sghl = w.s4 * znl * (w.z31 + w.z33 - 6.0);
    let mut shll = -znl * w.s2 * (w.z21 + w.z23);
    if inclm < 5.2359877e-2 || inclm > PI - 5.2359877e-2 {
        shll = 0.0;
    }
    rec.domdt = sgs + sghl;
    rec.dnodt = shs;
    if sinim != 0.0 {
        rec.domdt -= cosim / sinim * shll;
        rec.dnodt += shll / sinim;
    }
    let theta = fmod(rec.gsto + tc * rptim, TWO_PI);
    if irez == 0 {
        return;
    }
    let aonv = (nm / xke()).powf(x2o3);
    if irez == 2 {
        let cosisq = cosim * cosim;
        em = rec.elements.ecco;
        emsq = eccsq;
        let eoc = em * emsq;
        let g201 = -0.306 - (em - 0.64) * 0.440;
        let (g211, g310, g322, g410, g422, g520);
        if em <= 0.65 {
            g211 = 3.616 - 13.2470 * em + 16.2900 * emsq;
            g310 = -19.302 + 117.3900 * em - 228.4190 * emsq + 156.5910 * eoc;
            g322 = -18.9068 + 109.7927 * em - 214.6334 * emsq + 146.5816 * eoc;
            g410 = -41.122 + 242.6940 * em - 471.0940 * emsq + 313.9530 * eoc;
            g422 = -146.407 + 841.8800 * em - 1629.014 * emsq + 1083.4350 * eoc;
            g520 = -532.114 + 3017.977 * em - 5740.032 * emsq + 3708.2760 * eoc;
        } else {
            g211 = -72.099 + 331.819 * em - 508.738 * emsq + 266.724 * eoc;
            g310 = -346.844 + 1582.851 * em - 2415.925 * emsq + 1246.113 * eoc;
            g322 = -342.585 + 1554.908 * em - 2366.899 * emsq + 1215.972 * eoc;
            g410 = -1052.797 + 4758.686 * em - 7193.992 * emsq + 3651.957 * eoc;
            g422 = -3581.690 + 16178.110 * em - 24462.770 * emsq + 12422.520 * eoc;
            g520 = if em > 0.715 {
                -5149.66 + 29936.92 * em - 54087.36 * emsq + 31324.56 * eoc
            } else {
                1464.74 - 4664.75 * em + 3763.64 * emsq
            };
        }
        let (g533, g521, g532);
        if em < 0.7 {
            g533 = -919.22770 + 4988.6100 * em - 9064.7700 * emsq + 5542.21 * eoc;
            g521 = -822.71072 + 4568.6173 * em - 8491.4146 * emsq + 5337.524 * eoc;
            g532 = -853.66600 + 4690.2500 * em - 8624.7700 * emsq + 5341.4 * eoc;
        } else {
            g533 = -37995.780 + 161616.52 * em - 229838.20 * emsq + 109377.94 * eoc;
            g521 = -51752.104 + 218913.95 * em - 309468.16 * emsq + 146349.42 * eoc;
            g532 = -40023.880 + 170470.89 * em - 242699.48 * emsq + 115605.82 * eoc;
        }
        let sini2 = sinim * sinim;
        let f220 = 0.75 * (1.0 + 2.0 * cosim + cosisq);
        let f221 = 1.5 * sini2;
        let f321 = 1.875 * sinim * (1.0 - 2.0 * cosim - 3.0 * cosisq);
        let f322 = -1.875 * sinim * (1.0 + 2.0 * cosim - 3.0 * cosisq);
        let f441 = 35.0 * sini2 * f220;
        let f442 = 39.3750 * sini2 * sini2;
        let f522 = 9.84375
            * sinim
            * (sini2 * (1.0 - 2.0 * cosim - 5.0 * cosisq)
                + 0.33333333 * (-2.0 + 4.0 * cosim + 6.0 * cosisq));
        let f523 = sinim
            * (4.92187512 * sini2 * (-2.0 - 4.0 * cosim + 10.0 * cosisq)
                + 6.56250012 * (1.0 + 2.0 * cosim - 3.0 * cosisq));
        let f542 = 29.53125
            * sinim
            * (2.0 - 8.0 * cosim + cosisq * (-12.0 + 8.0 * cosim + 10.0 * cosisq));
        let f543 = 29.53125
            * sinim
            * (-2.0 - 8.0 * cosim + cosisq * (12.0 + 8.0 * cosim - 10.0 * cosisq));
        let xno2 = nm * nm;
        let ainv2 = aonv * aonv;
        let mut temp1 = 3.0 * xno2 * ainv2;
        let mut temp = temp1 * root22;
        rec.d2201 = temp * f220 * g201;
        rec.d2211 = temp * f221 * g211;
        temp1 *= aonv;
        temp = temp1 * root32;
        rec.d3210 = temp * f321 * g310;
        rec.d3222 = temp * f322 * g322;
        temp1 *= aonv;
        temp = 2.0 * temp1 * root44;
        rec.d4410 = temp * f441 * g410;
        rec.d4422 = temp * f442 * g422;
        temp1 *= aonv;
        temp = temp1 * root52;
        rec.d5220 = temp * f522 * g520;
        rec.d5232 = temp * f523 * g532;
        temp = 2.0 * temp1 * root54;
        rec.d5421 = temp * f542 * g521;
        rec.d5433 = temp * f543 * g533;
        rec.xlamo = fmod(
            rec.elements.mo + rec.elements.nodeo + rec.elements.nodeo - theta - theta,
            TWO_PI,
        );
        rec.xfact =
            rec.mdot + rec.dmdt + 2.0 * (rec.nodedot + rec.dnodt - rptim) - rec.no_unkozai;
    }
    if irez == 1 {
        let g200 = 1.0 + emsq * (-2.5 + 0.8125 * emsq);
        let g310 = 1.0 + 2.0 * emsq;
        let g300 = 1.0 + emsq * (-6.0 + 6.60937 * emsq);
        let f220 = 0.75 * (1.0 + cosim) * (1.0 + cosim);
        let f311 = 0.9375 * sinim * sinim * (1.0 + 3.0 * cosim) - 0.75 * (1.0 + cosim);
        let mut f330 = 1.0 + cosim;
        f330 = 1.875 * f330 * f330 * f330;
        let del1 = 3.0 * nm * nm * aonv * aonv;
        rec.del2 = 2.0 * del1 * f220 * g200 * q22;
        rec.del3 = 3.0 * del1 * f330 * g300 * q33 * aonv;
        rec.del1 = del1 * f311 * g310 * q31 * aonv;
        rec.xlamo = fmod(
            rec.elements.mo + rec.elements.nodeo + rec.elements.argpo - theta,
            TWO_PI,
        );
        rec.xfact =
            rec.mdot + xpidot - rptim + rec.dmdt + rec.domdt + rec.dnodt - rec.no_unkozai;
    }
}

/// Deep-space secular effects and resonance integration (reference `dspace`).
fn dspace(
    rec: &Sgp4Record,
    t: f64,
    tc: f64,
    em: &mut f64,
    argpm: &mut f64,
    inclm: &mut f64,
    mm: &mut f64,
    nodem: &mut f64,
    nm: &mut f64,
) {
    let (fasx2, fasx4, fasx6) = (0.13130908, 2.8843198, 0.37448087);
    let (g22, g32, g44, g52, g54) = (5.7686396, 0.95240898, 1.8014998, 1.0508330, 4.4108898);
    // Vallado SGP4 literal, kept verbatim to match the Python and C++ kernels.
    #[allow(clippy::excessive_precision)]
    let rptim = 4.37526908801129966e-3;
    let (stepp, stepn, step2) = (720.0, -720.0, 259200.0);
    let theta = fmod(rec.gsto + tc * rptim, TWO_PI);
    *em += rec.dedt * t;
    *inclm += rec.didt * t;
    *argpm += rec.domdt * t;
    *nodem += rec.dnodt * t;
    *mm += rec.dmdt * t;
    if rec.irez == 0 {
        return;
    }
    // Stateless: always restart the fixed-step integrator at epoch.
    let (mut atime, mut xni, mut xli) = (0.0, rec.no_unkozai, rec.xlamo);
    let delt = if t > 0.0 { stepp } else { stepn };
    let (mut xndt, mut xldot, mut xnddt);
    let ft;
    loop {
        if rec.irez != 2 {
            xndt = rec.del1 * (xli - fasx2).sin()
                + rec.del2 * (2.0 * (xli - fasx4)).sin()
                + rec.del3 * (3.0 * (xli - fasx6)).sin();
            xldot = xni + rec.xfact;
            xnddt = rec.del1 * (xli - fasx2).cos()
                + 2.0 * rec.del2 * (2.0 * (xli - fasx4)).cos()
                + 3.0 * rec.del3 * (3.0 * (xli - fasx6)).cos();
            xnddt *= xldot;
        } else {
            let xomi = rec.elements.argpo + rec.argpdot * atime;
            let x2omi = xomi + xomi;
            let x2li = xli + xli;
            xndt = rec.d2201 * (x2omi + xli - g22).sin()
                + rec.d2211 * (xli - g22).sin()
                + rec.d3210 * (xomi + xli - g32).sin()
                + rec.d3222 * (-xomi + xli - g32).sin()
                + rec.d4410 * (x2omi + x2li - g44).sin()
                + rec.d4422 * (x2li - g44).sin()
                + rec.d5220 * (xomi + xli - g52).sin()
                + rec.d5232 * (-xomi + xli - g52).sin()
                + rec.d5421 * (xomi + x2li - g54).sin()
                + rec.d5433 * (-xomi + x2li - g54).sin();
            xldot = xni + rec.xfact;
            xnddt = rec.d2201 * (x2omi + xli - g22).cos()
                + rec.d2211 * (xli - g22).cos()
                + rec.d3210 * (xomi + xli - g32).cos()
                + rec.d3222 * (-xomi + xli - g32).cos()
                + rec.d5220 * (xomi + xli - g52).cos()
                + rec.d5232 * (-xomi + xli - g52).cos()
                + 2.0
                    * (rec.d4410 * (x2omi + x2li - g44).cos()
                        + rec.d4422 * (x2li - g44).cos()
                        + rec.d5421 * (xomi + x2li - g54).cos()
                        + rec.d5433 * (-xomi + x2li - g54).cos());
            xnddt *= xldot;
        }
        if (t - atime).abs() >= stepp {
            xli = xli + xldot * delt + xndt * step2;
            xni = xni + xndt * delt + xnddt * step2;
            atime += delt;
        } else {
            ft = t - atime;
            break;
        }
    }
    *nm = xni + xndt * ft + xnddt * ft * ft * 0.5;
    let xl = xli + xldot * ft + xndt * ft * ft * 0.5;
    if rec.irez != 1 {
        *mm = xl - 2.0 * *nodem + 2.0 * theta;
    } else {
        *mm = xl - *nodem - *argpm + theta;
    }
    let dndt = *nm - rec.no_unkozai;
    *nm = rec.no_unkozai + dndt;
}

/// Initialise a record (reference `sgp4init` with WGS-72 and opsmode 'i').
pub fn sgp4_init(el: &Sgp4Elements) -> Sgp4Record {
    let mut rec = Sgp4Record {
        elements: *el,
        ..Default::default()
    };
    let temp4 = 1.5e-12;
    let xke = xke();
    let epoch = el.epoch_jd - JD_1950;
    rec.epoch = epoch;
    let (ecco, inclo, argpo, mo, bstar) = (el.ecco, el.inclo, el.argpo, el.mo, el.bstar);
    let ss = 78.0 / RADIUS_EARTH_KM + 1.0;
    let qzms2ttemp = (120.0 - 78.0) / RADIUS_EARTH_KM;
    let qzms2t = qzms2ttemp * qzms2ttemp * qzms2ttemp * qzms2ttemp;
    let x2o3 = 2.0 / 3.0;

    // initl
    let eccsq = ecco * ecco;
    let omeosq = 1.0 - eccsq;
    let rteosq = omeosq.sqrt();
    let cosio = inclo.cos();
    let cosio2 = cosio * cosio;
    let ak = (xke / el.no_kozai).powf(x2o3);
    let d1 = 0.75 * J2 * (3.0 * cosio2 - 1.0) / (rteosq * omeosq);
    let mut del = d1 / (ak * ak);
    let adel = ak * (1.0 - del * del - del * (1.0 / 3.0 + 134.0 * del * del / 81.0));
    del = d1 / (adel * adel);
    rec.no_unkozai = el.no_kozai / (1.0 + del);
    let no = rec.no_unkozai;
    let ao = (xke / no).powf(x2o3);
    let sinio = inclo.sin();
    let po = ao * omeosq;
    let con42 = 1.0 - 5.0 * cosio2;
    rec.con41 = -con42 - cosio2 - cosio2;
    let posq = po * po;
    let rp = ao * (1.0 - ecco);
    rec.gsto = gstime(epoch + 2433281.5);
    rec.a = (no / xke).powf(-2.0 / 3.0);

    if omeosq >= 0.0 || no >= 0.0 {
        rec.isimp = i32::from(rp < 220.0 / RADIUS_EARTH_KM + 1.0);
        let mut sfour = ss;
        let mut qzms24 = qzms2t;
        let perige = (rp - 1.0) * RADIUS_EARTH_KM;
        if perige < 156.0 {
            sfour = perige - 78.0;
            if perige < 98.0 {
                sfour = 20.0;
            }
            let qzms24temp = (120.0 - sfour) / RADIUS_EARTH_KM;
            qzms24 = qzms24temp * qzms24temp * qzms24temp * qzms24temp;
            sfour = sfour / RADIUS_EARTH_KM + 1.0;
        }
        let pinvsq = 1.0 / posq;
        let tsi = 1.0 / (ao - sfour);
        rec.eta = ao * ecco * tsi;
        let etasq = rec.eta * rec.eta;
        let eeta = ecco * rec.eta;
        let psisq = (1.0 - etasq).abs();
        let coef = qzms24 * tsi.powf(4.0);
        let coef1 = coef / psisq.powf(3.5);
        let cc2 = coef1
            * no
            * (ao * (1.0 + 1.5 * etasq + eeta * (4.0 + etasq))
                + 0.375 * J2 * tsi / psisq * rec.con41 * (8.0 + 3.0 * etasq * (8.0 + etasq)));
        rec.cc1 = bstar * cc2;
        let mut cc3 = 0.0;
        if ecco > 1.0e-4 {
            cc3 = -2.0 * coef * tsi * J3OJ2 * no * sinio / ecco;
        }
        rec.x1mth2 = 1.0 - cosio2;
        rec.cc4 = 2.0
            * no
            * coef1
            * ao
            * omeosq
            * (rec.eta * (2.0 + 0.5 * etasq) + ecco * (0.5 + 2.0 * etasq)
                - J2 * tsi / (ao * psisq)
                    * (-3.0 * rec.con41 * (1.0 - 2.0 * eeta + etasq * (1.5 - 0.5 * eeta))
                        + 0.75
                            * rec.x1mth2
                            * (2.0 * etasq - eeta * (1.0 + etasq))
                            * (2.0 * argpo).cos()));
        rec.cc5 = 2.0 * coef1 * ao * omeosq * (1.0 + 2.75 * (etasq + eeta) + eeta * etasq);
        let cosio4 = cosio2 * cosio2;
        let temp1 = 1.5 * J2 * pinvsq * no;
        let temp2 = 0.5 * temp1 * J2 * pinvsq;
        let temp3 = -0.46875 * J4 * pinvsq * pinvsq * no;
        rec.mdot = no
            + 0.5 * temp1 * rteosq * rec.con41
            + 0.0625 * temp2 * rteosq * (13.0 - 78.0 * cosio2 + 137.0 * cosio4);
        rec.argpdot = -0.5 * temp1 * con42
            + 0.0625 * temp2 * (7.0 - 114.0 * cosio2 + 395.0 * cosio4)
            + temp3 * (3.0 - 36.0 * cosio2 + 49.0 * cosio4);
        let xhdot1 = -temp1 * cosio;
        rec.nodedot = xhdot1
            + (0.5 * temp2 * (4.0 - 19.0 * cosio2) + 2.0 * temp3 * (3.0 - 7.0 * cosio2))
                * cosio;
        let xpidot = rec.argpdot + rec.nodedot;
        rec.omgcof = bstar * cc3 * argpo.cos();
        rec.xmcof = 0.0;
        if ecco > 1.0e-4 {
            rec.xmcof = -x2o3 * coef * bstar / eeta;
        }
        rec.nodecf = 3.5 * omeosq * xhdot1 * rec.cc1;
        rec.t2cof = 1.5 * rec.cc1;
        rec.xlcof = if (cosio + 1.0).abs() > 1.5e-12 {
            -0.25 * J3OJ2 * sinio * (3.0 + 5.0 * cosio) / (1.0 + cosio)
        } else {
            -0.25 * J3OJ2 * sinio * (3.0 + 5.0 * cosio) / temp4
        };
        rec.aycof = -0.5 * J3OJ2 * sinio;
        let delmotemp = 1.0 + rec.eta * mo.cos();
        rec.delmo = delmotemp * delmotemp * delmotemp;
        rec.sinmao = mo.sin();
        rec.x7thm1 = 7.0 * cosio2 - 1.0;

        if TWO_PI / no >= 225.0 {
            // Deep space (SDP4): period of 225 minutes or more.
            rec.deep_space = true;
            rec.isimp = 1;
            let tc = 0.0;
            let w = dscom(&mut rec, epoch, ecco, argpo, tc, inclo, el.nodeo, no);
            // dpper at init leaves the elements unchanged in improved mode.
            dsinit(&mut rec, &w, tc, xpidot, eccsq, inclo);
        }
        if rec.isimp != 1 {
            let cc1sq = rec.cc1 * rec.cc1;
            rec.d2 = 4.0 * ao * tsi * cc1sq;
            let temp = rec.d2 * tsi * rec.cc1 / 3.0;
            rec.d3 = (17.0 * ao + sfour) * temp;
            rec.d4 = 0.5 * temp * ao * tsi * (221.0 * ao + 31.0 * sfour) * rec.cc1;
            rec.t3cof = rec.d2 + 2.0 * cc1sq;
            rec.t4cof = 0.25 * (3.0 * rec.d3 + rec.cc1 * (12.0 * rec.d2 + 10.0 * cc1sq));
            rec.t5cof = 0.2
                * (3.0 * rec.d4
                    + 12.0 * rec.cc1 * rec.d3
                    + 6.0 * rec.d2 * rec.d2
                    + 15.0 * cc1sq * (2.0 * rec.d2 + cc1sq));
        }
    }
    rec.init_error = sgp4_teme(&rec, 0.0).0;
    rec
}

/// Evaluate SGP4 at `tsince` minutes from epoch: `(error, r_km, v_km_s)` in TEME.
/// Error 6 (decayed) still returns the position; other errors return NaN.
pub fn sgp4_teme(rec: &Sgp4Record, tsince: f64) -> (i32, [f64; 3], [f64; 3]) {
    let nan = [f64::NAN; 3];
    let temp4 = 1.5e-12;
    let x2o3 = 2.0 / 3.0;
    let xke = xke();
    let vkmpersec = RADIUS_EARTH_KM * xke / 60.0;
    let t = tsince;
    let el = &rec.elements;
    let xmdf = el.mo + rec.mdot * t;
    let argpdf = el.argpo + rec.argpdot * t;
    let nodedf = el.nodeo + rec.nodedot * t;
    let mut argpm = argpdf;
    let mut mm = xmdf;
    let t2 = t * t;
    let mut nodem = nodedf + rec.nodecf * t2;
    let mut tempa = 1.0 - rec.cc1 * t;
    let mut tempe = el.bstar * rec.cc4 * t;
    let mut templ = rec.t2cof * t2;
    if rec.isimp != 1 {
        let delomg = rec.omgcof * t;
        let delmtemp = 1.0 + rec.eta * xmdf.cos();
        let delm = rec.xmcof * (delmtemp * delmtemp * delmtemp - rec.delmo);
        let temp = delomg + delm;
        mm = xmdf + temp;
        argpm = argpdf - temp;
        let t3 = t2 * t;
        let t4 = t3 * t;
        tempa = tempa - rec.d2 * t2 - rec.d3 * t3 - rec.d4 * t4;
        tempe += el.bstar * rec.cc5 * (mm.sin() - rec.sinmao);
        templ = templ + rec.t3cof * t3 + t4 * (rec.t4cof + t * rec.t5cof);
    }
    let mut nm = rec.no_unkozai;
    let mut em = el.ecco;
    let mut inclm = el.inclo;
    if rec.deep_space {
        dspace(rec, t, t, &mut em, &mut argpm, &mut inclm, &mut mm, &mut nodem, &mut nm);
    }
    if nm <= 0.0 {
        return (2, nan, nan);
    }
    let am = (xke / nm).powf(x2o3) * tempa * tempa;
    nm = xke / am.powf(1.5);
    em -= tempe;
    if em >= 1.0 || em < -0.001 {
        return (1, nan, nan);
    }
    if em < 1.0e-6 {
        em = 1.0e-6;
    }
    mm += rec.no_unkozai * templ;
    let mut xlm = mm + argpm + nodem;
    nodem = fmod(nodem, TWO_PI);
    argpm = fmod(argpm, TWO_PI);
    xlm = fmod(xlm, TWO_PI);
    mm = fmod(xlm - argpm - nodem, TWO_PI);

    let (sinim, cosim) = (inclm.sin(), inclm.cos());
    let (mut ep, mut xincp, mut argpp, mut nodep, mut mp) = (em, inclm, argpm, nodem, mm);
    let (mut sinip, mut cosip) = (sinim, cosim);
    let (mut aycof, mut xlcof, mut con41, mut x1mth2, mut x7thm1) =
        (rec.aycof, rec.xlcof, rec.con41, rec.x1mth2, rec.x7thm1);
    if rec.deep_space {
        dpper(rec, t, false, &mut ep, &mut xincp, &mut nodep, &mut argpp, &mut mp);
        if xincp < 0.0 {
            xincp = -xincp;
            nodep += PI;
            argpp -= PI;
        }
        if !(0.0..=1.0).contains(&ep) {
            return (3, nan, nan);
        }
        sinip = xincp.sin();
        cosip = xincp.cos();
        aycof = -0.5 * J3OJ2 * sinip;
        xlcof = if (cosip + 1.0).abs() > 1.5e-12 {
            -0.25 * J3OJ2 * sinip * (3.0 + 5.0 * cosip) / (1.0 + cosip)
        } else {
            -0.25 * J3OJ2 * sinip * (3.0 + 5.0 * cosip) / temp4
        };
    }
    let axnl = ep * argpp.cos();
    let mut temp = 1.0 / (am * (1.0 - ep * ep));
    let aynl = ep * argpp.sin() + temp * aycof;
    let xl = mp + argpp + nodep + temp * xlcof * axnl;

    // Kepler's equation in the long-period variables.
    let u = fmod(xl - nodep, TWO_PI);
    let mut eo1 = u;
    let mut tem5: f64 = 9999.9;
    let (mut sineo1, mut coseo1) = (0.0, 0.0);
    let mut ktr = 1;
    while tem5.abs() >= 1.0e-12 && ktr <= 10 {
        sineo1 = eo1.sin();
        coseo1 = eo1.cos();
        tem5 = 1.0 - coseo1 * axnl - sineo1 * aynl;
        tem5 = (u - aynl * coseo1 + axnl * sineo1 - eo1) / tem5;
        if tem5.abs() >= 0.95 {
            tem5 = if tem5 > 0.0 { 0.95 } else { -0.95 };
        }
        eo1 += tem5;
        ktr += 1;
    }
    let ecose = axnl * coseo1 + aynl * sineo1;
    let esine = axnl * sineo1 - aynl * coseo1;
    let el2 = axnl * axnl + aynl * aynl;
    let pl = am * (1.0 - el2);
    if pl < 0.0 {
        return (4, nan, nan);
    }
    let rl = am * (1.0 - ecose);
    let rdotl = am.sqrt() * esine / rl;
    let rvdotl = pl.sqrt() / rl;
    let betal = (1.0 - el2).sqrt();
    temp = esine / (1.0 + betal);
    let sinu = am / rl * (sineo1 - aynl - axnl * temp);
    let cosu = am / rl * (coseo1 - axnl + aynl * temp);
    let mut su = sinu.atan2(cosu);
    let sin2u = (cosu + cosu) * sinu;
    let cos2u = 1.0 - 2.0 * sinu * sinu;
    temp = 1.0 / pl;
    let temp1 = 0.5 * J2 * temp;
    let temp2 = temp1 * temp;
    if rec.deep_space {
        let cosisq = cosip * cosip;
        con41 = 3.0 * cosisq - 1.0;
        x1mth2 = 1.0 - cosisq;
        x7thm1 = 7.0 * cosisq - 1.0;
    }
    let mrt = rl * (1.0 - 1.5 * temp2 * betal * con41) + 0.5 * temp1 * x1mth2 * cos2u;
    su -= 0.25 * temp2 * x7thm1 * sin2u;
    let xnode = nodep + 1.5 * temp2 * cosip * sin2u;
    let xinc = xincp + 1.5 * temp2 * cosip * sinip * cos2u;
    let mvt = rdotl - nm * temp1 * x1mth2 * sin2u / xke;
    let rvdot = rvdotl + nm * temp1 * (x1mth2 * cos2u + 1.5 * con41) / xke;
    let (sinsu, cossu) = (su.sin(), su.cos());
    let (snod, cnod) = (xnode.sin(), xnode.cos());
    let (sini, cosi) = (xinc.sin(), xinc.cos());
    let xmx = -snod * cosi;
    let xmy = cnod * cosi;
    let ux = xmx * sinsu + cnod * cossu;
    let uy = xmy * sinsu + snod * cossu;
    let uz = sini * sinsu;
    let vx = xmx * cossu - cnod * sinsu;
    let vy = xmy * cossu - snod * sinsu;
    let vz = sini * cossu;
    let mr = mrt * RADIUS_EARTH_KM;
    let r = [mr * ux, mr * uy, mr * uz];
    let v = [
        (mvt * ux + rvdot * vx) * vkmpersec,
        (mvt * uy + rvdot * vy) * vkmpersec,
        (mvt * uz + rvdot * vz) * vkmpersec,
    ];
    (if mrt < 1.0 { 6 } else { 0 }, r, v)
}

/// SGP4 at `tsince` minutes, rotated to GCRF metres and m/s at UTC JD `jd_utc`.
pub fn sgp4_gcrf_tsince(
    rec: &Sgp4Record,
    tsince: f64,
    jd_utc: f64,
) -> Result<(i32, [f64; 3], [f64; 3]), String> {
    let (code, r, v) = sgp4_teme(rec, tsince);
    let jd_tt = math_native::utc_jd_to_tt_jd_native(jd_utc).map_err(str::to_owned)?;
    let m = frames_native::teme_to_gcrf_matrix_native(jd_tt);
    let rotate = |x: [f64; 3]| {
        let mut out = [0.0; 3];
        for (i, value) in out.iter_mut().enumerate() {
            *value = 1000.0 * (m[(i, 0)] * x[0] + m[(i, 1)] * x[1] + m[(i, 2)] * x[2]);
        }
        out
    };
    Ok((code, rotate(r), rotate(v)))
}

/// SGP4 at UTC Julian date `jd_utc` in GCRF metres and m/s.
pub fn sgp4_gcrf(rec: &Sgp4Record, jd_utc: f64) -> Result<(i32, [f64; 3], [f64; 3]), String> {
    sgp4_gcrf_tsince(rec, (jd_utc - rec.elements.epoch_jd) * 1440.0, jd_utc)
}

/// `"SGP4 error <code>: <reason>"` for a reference error code.
pub fn sgp4_error_message(code: i32) -> String {
    let reason = match code {
        1 => "mean eccentricity is outside 0 <= e < 1",
        2 => "mean motion is not positive",
        3 => "perturbed eccentricity is outside 0 <= e <= 1",
        4 => "semi-latus rectum is negative",
        6 => "satellite has decayed",
        _ => "unknown",
    };
    format!("SGP4 error {code}: {reason}")
}

/// `Err(sgp4_error_message(code))` for a nonzero code.
pub fn check_sgp4(code: i32) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(sgp4_error_message(code))
    }
}

/// GCRF orbit at `elapsed` seconds after UTC Julian date `jd`, checked for errors.
pub fn sgp4_orbit_at(rec: &Sgp4Record, jd: f64, elapsed: f64) -> Result<([f64; 3], [f64; 3]), String> {
    let (code, r, v) = sgp4_gcrf_tsince(
        rec,
        (jd - rec.elements.epoch_jd) * 1440.0 + elapsed / 60.0,
        jd + elapsed / 86400.0,
    )?;
    check_sgp4(code)?;
    Ok((r, v))
}

/// Evaluate SGP4 at every step; row 0 is SGP4 at `jd`. Returns times and rows.
pub fn integrate_sgp4_native(
    y: Vec<f64>,
    jd: f64,
    dt: f64,
    tf: f64,
    record_every: usize,
    rec: &Sgp4Record,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    integrate_sgp4_from_epoch(y, jd, 0.0, dt, tf, record_every, rec)
}

/// Row 0 uses jd plus residual_s. Elapsed times start at zero.
pub(crate) fn integrate_sgp4_from_epoch(
    mut y: Vec<f64>,
    jd: f64,
    residual_s: f64,
    dt: f64,
    tf: f64,
    record_every: usize,
    rec: &Sgp4Record,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    if y.len() < BASE_SIZE
        || !dt.is_finite()
        || dt <= 0.0
        || !tf.is_finite()
        || tf < 0.0
        || record_every == 0
    {
        return Err("invalid SGP4 integration arguments".into());
    }
    check_sgp4(rec.init_error)?;
    let (full, rem) = split_duration(tf, dt);
    let total = full + usize::from(rem > 0.0);
    let (r, v) = sgp4_orbit_at(rec, jd, residual_s)?;
    y[POSITION..VELOCITY].copy_from_slice(&r);
    y[VELOCITY..BASE_SIZE].copy_from_slice(&v);
    let mut times = vec![0.0];
    let mut states = vec![y.clone()];
    for completed in 1..=total {
        let elapsed = if completed == total { tf } else { completed as f64 * dt };
        let (r, v) = sgp4_orbit_at(rec, jd, residual_s + elapsed)?;
        y[POSITION..VELOCITY].copy_from_slice(&r);
        y[VELOCITY..BASE_SIZE].copy_from_slice(&v);
        if completed % record_every == 0 || completed == total {
            times.push(elapsed);
            states.push(y.clone());
        }
    }
    Ok((times, states))
}
