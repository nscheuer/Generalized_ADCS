// SGP4/SDP4 kernel; see sgp4_orbit_propagator.hpp for the reference
// (Vallado et al. 2006, AIAA 2006-6753). The structure follows python-sgp4 by
// Brandon Rhodes, distributed under the MIT licence:
//
// The MIT License (MIT)
// Copyright © 2012–2016 Brandon Rhodes
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.
#include "../../hardware/ADCS_subsystem/state_layout.hpp"

#include "sgp4_orbit_propagator.hpp"

#include "../../helpers/math/frames/conversions.hpp"
#include "../../helpers/math/time/conversions.hpp"
#include "../../helpers/math/time/time_grid.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace omni::propagation {
namespace layout = omni::hardware::layout;
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kDeg2Rad = kPi / 180.0;
// WGS-72 constants (reference getgravconst "wgs72").
constexpr double kMu = 398600.8;
constexpr double kRadiusEarthKm = 6378.135;
const double kXke = 60.0 / std::sqrt(kRadiusEarthKm * kRadiusEarthKm * kRadiusEarthKm / kMu);
const double kTumin = 1.0 / kXke;
constexpr double kJ2 = 0.001082616;
constexpr double kJ3 = -0.00000253881;
constexpr double kJ4 = -0.00000165597;
constexpr double kJ3oJ2 = kJ3 / kJ2;
constexpr double kJd1950 = 2433281.5;

double gstime(double jdut1) {
  const double tut1 = (jdut1 - 2451545.0) / 36525.0;
  double temp = -6.2e-6 * tut1 * tut1 * tut1 + 0.093104 * tut1 * tut1 +
                (876600.0 * 3600 + 8640184.812866) * tut1 + 67310.54841;
  temp = std::fmod(temp * kDeg2Rad / 240.0, kTwoPi);
  if (temp < 0.0) temp += kTwoPi;
  return temp;
}

// Lunar-solar periodics (reference dpper, improved mode).
void dpper(const Sgp4Record &rec, double t, bool init, double &ep, double &inclp,
           double &nodep, double &argpp, double &mp) {
  constexpr double zns = 1.19459e-5, zes = 0.01675, znl = 1.5835218e-4,
                   zel = 0.05490;
  double zm = init ? rec.zmos : rec.zmos + zns * t;
  double zf = zm + 2.0 * zes * std::sin(zm);
  double sinzf = std::sin(zf);
  double f2 = 0.5 * sinzf * sinzf - 0.25;
  double f3 = -0.5 * sinzf * std::cos(zf);
  const double ses = rec.se2 * f2 + rec.se3 * f3;
  const double sis = rec.si2 * f2 + rec.si3 * f3;
  const double sls = rec.sl2 * f2 + rec.sl3 * f3 + rec.sl4 * sinzf;
  const double sghs = rec.sgh2 * f2 + rec.sgh3 * f3 + rec.sgh4 * sinzf;
  const double shs = rec.sh2 * f2 + rec.sh3 * f3;
  zm = init ? rec.zmol : rec.zmol + znl * t;
  zf = zm + 2.0 * zel * std::sin(zm);
  sinzf = std::sin(zf);
  f2 = 0.5 * sinzf * sinzf - 0.25;
  f3 = -0.5 * sinzf * std::cos(zf);
  const double sel = rec.ee2 * f2 + rec.e3 * f3;
  const double sil = rec.xi2 * f2 + rec.xi3 * f3;
  const double sll = rec.xl2 * f2 + rec.xl3 * f3 + rec.xl4 * sinzf;
  const double sghl = rec.xgh2 * f2 + rec.xgh3 * f3 + rec.xgh4 * sinzf;
  const double shll = rec.xh2 * f2 + rec.xh3 * f3;
  double pe = ses + sel, pinc = sis + sil, pl = sls + sll, pgh = sghs + sghl,
         ph = shs + shll;
  if (init) return;
  pe -= rec.peo;
  pinc -= rec.pinco;
  pl -= rec.plo;
  pgh -= rec.pgho;
  ph -= rec.pho;
  inclp += pinc;
  ep += pe;
  const double sinip = std::sin(inclp), cosip = std::cos(inclp);
  if (inclp >= 0.2) {
    ph /= sinip;
    pgh -= cosip * ph;
    argpp += pgh;
    nodep += ph;
    mp += pl;
  } else {
    // Lyddane modification for low inclination.
    const double sinop = std::sin(nodep), cosop = std::cos(nodep);
    double alfdp = sinip * sinop, betdp = sinip * cosop;
    const double dalf = ph * cosop + pinc * cosip * sinop;
    const double dbet = -ph * sinop + pinc * cosip * cosop;
    alfdp += dalf;
    betdp += dbet;
    nodep = std::fmod(nodep, kTwoPi);
    const double xls = mp + argpp + pl + pgh + (cosip - pinc * sinip) * nodep;
    const double xnoh = nodep;
    nodep = std::atan2(alfdp, betdp);
    if (std::fabs(xnoh - nodep) > kPi) {
      nodep = nodep < xnoh ? nodep + kTwoPi : nodep - kTwoPi;
    }
    mp += pl;
    argpp = xls - mp - cosip * nodep;
  }
}

// Locals of dscom that dsinit needs.
struct DscomOut {
  double sinim, cosim, emsq, em, nm, s1, s2, s3, s4, s5, ss1, ss2, ss3, ss4, ss5,
      sz1, sz3, sz11, sz13, sz21, sz23, sz31, sz33, z1, z3, z11, z13, z21, z23,
      z31, z33;
};

// Deep-space common terms (reference dscom); fills record fields.
DscomOut dscom(Sgp4Record &rec, double epoch, double ep, double argpp, double tc,
               double inclp, double nodep, double np) {
  constexpr double zes = 0.01675, zel = 0.05490, c1ss = 2.9864797e-6,
                   c1l = 4.7968065e-7, zsinis = 0.39785416,
                   zcosis = 0.91744867, zcosgs = 0.1945905,
                   zsings = -0.98088458;
  DscomOut o{};
  o.nm = np;
  o.em = ep;
  const double snodm = std::sin(nodep), cnodm = std::cos(nodep);
  const double sinomm = std::sin(argpp), cosomm = std::cos(argpp);
  o.sinim = std::sin(inclp);
  o.cosim = std::cos(inclp);
  o.emsq = o.em * o.em;
  const double betasq = 1.0 - o.emsq;
  const double rtemsq = std::sqrt(betasq);
  rec.peo = rec.pinco = rec.plo = rec.pgho = rec.pho = 0.0;
  const double day = epoch + 18261.5 + tc / 1440.0;
  const double xnodce = std::fmod(4.5236020 - 9.2422029e-4 * day, kTwoPi);
  const double stem = std::sin(xnodce), ctem = std::cos(xnodce);
  const double zcosil = 0.91375164 - 0.03568096 * ctem;
  const double zsinil = std::sqrt(1.0 - zcosil * zcosil);
  const double zsinhl = 0.089683511 * stem / zsinil;
  const double zcoshl = std::sqrt(1.0 - zsinhl * zsinhl);
  const double gam = 5.8351514 + 0.0019443680 * day;
  double zx = 0.39785416 * stem / zsinil;
  const double zy = zcoshl * ctem + 0.91744867 * zsinhl * stem;
  zx = std::atan2(zx, zy);
  zx = gam + zx - xnodce;
  const double zcosgl = std::cos(zx), zsingl = std::sin(zx);

  double zcosg = zcosgs, zsing = zsings, zcosi = zcosis, zsini = zsinis;
  double zcosh = cnodm, zsinh = snodm, cc = c1ss;
  const double xnoi = 1.0 / o.nm;
  double s6 = 0, s7 = 0, ss6 = 0, ss7 = 0, sz2 = 0, sz12 = 0, sz22 = 0, sz32 = 0;
  double z2 = 0, z12 = 0, z22 = 0, z32 = 0;
  for (int lsflg = 1; lsflg <= 2; ++lsflg) {
    const double a1 = zcosg * zcosh + zsing * zcosi * zsinh;
    const double a3 = -zsing * zcosh + zcosg * zcosi * zsinh;
    const double a7 = -zcosg * zsinh + zsing * zcosi * zcosh;
    const double a8 = zsing * zsini;
    const double a9 = zsing * zsinh + zcosg * zcosi * zcosh;
    const double a10 = zcosg * zsini;
    const double a2 = o.cosim * a7 + o.sinim * a8;
    const double a4 = o.cosim * a9 + o.sinim * a10;
    const double a5 = -o.sinim * a7 + o.cosim * a8;
    const double a6 = -o.sinim * a9 + o.cosim * a10;
    const double x1 = a1 * cosomm + a2 * sinomm;
    const double x2 = a3 * cosomm + a4 * sinomm;
    const double x3 = -a1 * sinomm + a2 * cosomm;
    const double x4 = -a3 * sinomm + a4 * cosomm;
    const double x5 = a5 * sinomm;
    const double x6 = a6 * sinomm;
    const double x7 = a5 * cosomm;
    const double x8 = a6 * cosomm;
    const double emsq = o.emsq;
    o.z31 = 12.0 * x1 * x1 - 3.0 * x3 * x3;
    z32 = 24.0 * x1 * x2 - 6.0 * x3 * x4;
    o.z33 = 12.0 * x2 * x2 - 3.0 * x4 * x4;
    o.z1 = 3.0 * (a1 * a1 + a2 * a2) + o.z31 * emsq;
    z2 = 6.0 * (a1 * a3 + a2 * a4) + z32 * emsq;
    o.z3 = 3.0 * (a3 * a3 + a4 * a4) + o.z33 * emsq;
    o.z11 = -6.0 * a1 * a5 + emsq * (-24.0 * x1 * x7 - 6.0 * x3 * x5);
    z12 = -6.0 * (a1 * a6 + a3 * a5) +
          emsq * (-24.0 * (x2 * x7 + x1 * x8) - 6.0 * (x3 * x6 + x4 * x5));
    o.z13 = -6.0 * a3 * a6 + emsq * (-24.0 * x2 * x8 - 6.0 * x4 * x6);
    o.z21 = 6.0 * a2 * a5 + emsq * (24.0 * x1 * x5 - 6.0 * x3 * x7);
    z22 = 6.0 * (a4 * a5 + a2 * a6) +
          emsq * (24.0 * (x2 * x5 + x1 * x6) - 6.0 * (x4 * x7 + x3 * x8));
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
    if (lsflg == 1) {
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
  rec.zmol = std::fmod(4.7199672 + 0.22997150 * day - gam, kTwoPi);
  rec.zmos = std::fmod(6.2565837 + 0.017201977 * day, kTwoPi);
  const double emsq = o.emsq;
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
  return o;
}

// Deep-space resonance initialisation (reference dsinit).
void dsinit(Sgp4Record &rec, const DscomOut &w, double tc, double xpidot,
            double eccsq, double inclm) {
  constexpr double q22 = 1.7891679e-6, q31 = 2.1460748e-6, q33 = 2.2123015e-7,
                   root22 = 1.7891679e-6, root44 = 7.3636953e-9,
                   root54 = 2.1765803e-9, rptim = 4.37526908801129966e-3,
                   root32 = 3.7393792e-7, root52 = 1.1428639e-7,
                   znl = 1.5835218e-4, zns = 1.19459e-5;
  const double x2o3 = 2.0 / 3.0;
  const double sinim = w.sinim, cosim = w.cosim, nm = w.nm;
  double em = w.em, emsq = w.emsq;
  int irez = 0;
  if (0.0034906585 < nm && nm < 0.0052359877) irez = 1;
  if (8.26e-3 <= nm && nm <= 9.24e-3 && em >= 0.5) irez = 2;
  rec.irez = irez;

  const double ses = w.ss1 * zns * w.ss5;
  const double sis = w.ss2 * zns * (w.sz11 + w.sz13);
  const double sls = -zns * w.ss3 * (w.sz1 + w.sz3 - 14.0 - 6.0 * emsq);
  const double sghs = w.ss4 * zns * (w.sz31 + w.sz33 - 6.0);
  double shs = -zns * w.ss2 * (w.sz21 + w.sz23);
  if (inclm < 5.2359877e-2 || inclm > kPi - 5.2359877e-2) shs = 0.0;
  if (sinim != 0.0) shs /= sinim;
  const double sgs = sghs - cosim * shs;
  rec.dedt = ses + w.s1 * znl * w.s5;
  rec.didt = sis + w.s2 * znl * (w.z11 + w.z13);
  rec.dmdt = sls - znl * w.s3 * (w.z1 + w.z3 - 14.0 - 6.0 * emsq);
  const double sghl = w.s4 * znl * (w.z31 + w.z33 - 6.0);
  double shll = -znl * w.s2 * (w.z21 + w.z23);
  if (inclm < 5.2359877e-2 || inclm > kPi - 5.2359877e-2) shll = 0.0;
  rec.domdt = sgs + sghl;
  rec.dnodt = shs;
  if (sinim != 0.0) {
    rec.domdt -= cosim / sinim * shll;
    rec.dnodt += shll / sinim;
  }
  const double theta = std::fmod(rec.gsto + tc * rptim, kTwoPi);
  if (irez == 0) return;
  const double aonv = std::pow(nm / kXke, x2o3);
  if (irez == 2) {
    const double cosisq = cosim * cosim;
    em = rec.elements.ecco;
    emsq = eccsq;
    const double eoc = em * emsq;
    const double g201 = -0.306 - (em - 0.64) * 0.440;
    double g211, g310, g322, g410, g422, g520, g533, g521, g532;
    if (em <= 0.65) {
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
      if (em > 0.715)
        g520 = -5149.66 + 29936.92 * em - 54087.36 * emsq + 31324.56 * eoc;
      else
        g520 = 1464.74 - 4664.75 * em + 3763.64 * emsq;
    }
    if (em < 0.7) {
      g533 = -919.22770 + 4988.6100 * em - 9064.7700 * emsq + 5542.21 * eoc;
      g521 = -822.71072 + 4568.6173 * em - 8491.4146 * emsq + 5337.524 * eoc;
      g532 = -853.66600 + 4690.2500 * em - 8624.7700 * emsq + 5341.4 * eoc;
    } else {
      g533 = -37995.780 + 161616.52 * em - 229838.20 * emsq + 109377.94 * eoc;
      g521 = -51752.104 + 218913.95 * em - 309468.16 * emsq + 146349.42 * eoc;
      g532 = -40023.880 + 170470.89 * em - 242699.48 * emsq + 115605.82 * eoc;
    }
    const double sini2 = sinim * sinim;
    const double f220 = 0.75 * (1.0 + 2.0 * cosim + cosisq);
    const double f221 = 1.5 * sini2;
    const double f321 = 1.875 * sinim * (1.0 - 2.0 * cosim - 3.0 * cosisq);
    const double f322 = -1.875 * sinim * (1.0 + 2.0 * cosim - 3.0 * cosisq);
    const double f441 = 35.0 * sini2 * f220;
    const double f442 = 39.3750 * sini2 * sini2;
    const double f522 =
        9.84375 * sinim *
        (sini2 * (1.0 - 2.0 * cosim - 5.0 * cosisq) +
         0.33333333 * (-2.0 + 4.0 * cosim + 6.0 * cosisq));
    const double f523 =
        sinim * (4.92187512 * sini2 * (-2.0 - 4.0 * cosim + 10.0 * cosisq) +
                 6.56250012 * (1.0 + 2.0 * cosim - 3.0 * cosisq));
    const double f542 =
        29.53125 * sinim *
        (2.0 - 8.0 * cosim + cosisq * (-12.0 + 8.0 * cosim + 10.0 * cosisq));
    const double f543 =
        29.53125 * sinim *
        (-2.0 - 8.0 * cosim + cosisq * (12.0 + 8.0 * cosim - 10.0 * cosisq));
    const double xno2 = nm * nm;
    const double ainv2 = aonv * aonv;
    double temp1 = 3.0 * xno2 * ainv2;
    double temp = temp1 * root22;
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
    rec.xlamo = std::fmod(rec.elements.mo + rec.elements.nodeo +
                              rec.elements.nodeo - theta - theta,
                          kTwoPi);
    rec.xfact = rec.mdot + rec.dmdt + 2.0 * (rec.nodedot + rec.dnodt - rptim) -
                rec.no_unkozai;
  }
  if (irez == 1) {
    const double g200 = 1.0 + emsq * (-2.5 + 0.8125 * emsq);
    const double g310 = 1.0 + 2.0 * emsq;
    const double g300 = 1.0 + emsq * (-6.0 + 6.60937 * emsq);
    const double f220 = 0.75 * (1.0 + cosim) * (1.0 + cosim);
    const double f311 =
        0.9375 * sinim * sinim * (1.0 + 3.0 * cosim) - 0.75 * (1.0 + cosim);
    double f330 = 1.0 + cosim;
    f330 = 1.875 * f330 * f330 * f330;
    const double del1 = 3.0 * nm * nm * aonv * aonv;
    rec.del2 = 2.0 * del1 * f220 * g200 * q22;
    rec.del3 = 3.0 * del1 * f330 * g300 * q33 * aonv;
    rec.del1 = del1 * f311 * g310 * q31 * aonv;
    rec.xlamo = std::fmod(
        rec.elements.mo + rec.elements.nodeo + rec.elements.argpo - theta,
        kTwoPi);
    rec.xfact = rec.mdot + xpidot - rptim + rec.dmdt + rec.domdt + rec.dnodt -
                rec.no_unkozai;
  }
}

// Deep-space secular effects and resonance integration (reference dspace).
void dspace(const Sgp4Record &rec, double t, double tc, double &em,
            double &argpm, double &inclm, double &mm, double &nodem,
            double &nm) {
  constexpr double fasx2 = 0.13130908, fasx4 = 2.8843198, fasx6 = 0.37448087,
                   g22 = 5.7686396, g32 = 0.95240898, g44 = 1.8014998,
                   g52 = 1.0508330, g54 = 4.4108898,
                   rptim = 4.37526908801129966e-3, stepp = 720.0,
                   stepn = -720.0, step2 = 259200.0;
  const double theta = std::fmod(rec.gsto + tc * rptim, kTwoPi);
  em += rec.dedt * t;
  inclm += rec.didt * t;
  argpm += rec.domdt * t;
  nodem += rec.dnodt * t;
  mm += rec.dmdt * t;
  if (rec.irez == 0) return;
  // Stateless: always restart the fixed-step integrator at epoch.
  double atime = 0.0, xni = rec.no_unkozai, xli = rec.xlamo, ft = 0.0;
  const double delt = t > 0.0 ? stepp : stepn;
  double xndt = 0.0, xldot = 0.0, xnddt = 0.0;
  while (true) {
    if (rec.irez != 2) {
      xndt = rec.del1 * std::sin(xli - fasx2) +
             rec.del2 * std::sin(2.0 * (xli - fasx4)) +
             rec.del3 * std::sin(3.0 * (xli - fasx6));
      xldot = xni + rec.xfact;
      xnddt = rec.del1 * std::cos(xli - fasx2) +
              2.0 * rec.del2 * std::cos(2.0 * (xli - fasx4)) +
              3.0 * rec.del3 * std::cos(3.0 * (xli - fasx6));
      xnddt *= xldot;
    } else {
      const double xomi = rec.elements.argpo + rec.argpdot * atime;
      const double x2omi = xomi + xomi;
      const double x2li = xli + xli;
      xndt = rec.d2201 * std::sin(x2omi + xli - g22) +
             rec.d2211 * std::sin(xli - g22) +
             rec.d3210 * std::sin(xomi + xli - g32) +
             rec.d3222 * std::sin(-xomi + xli - g32) +
             rec.d4410 * std::sin(x2omi + x2li - g44) +
             rec.d4422 * std::sin(x2li - g44) +
             rec.d5220 * std::sin(xomi + xli - g52) +
             rec.d5232 * std::sin(-xomi + xli - g52) +
             rec.d5421 * std::sin(xomi + x2li - g54) +
             rec.d5433 * std::sin(-xomi + x2li - g54);
      xldot = xni + rec.xfact;
      xnddt = rec.d2201 * std::cos(x2omi + xli - g22) +
              rec.d2211 * std::cos(xli - g22) +
              rec.d3210 * std::cos(xomi + xli - g32) +
              rec.d3222 * std::cos(-xomi + xli - g32) +
              rec.d5220 * std::cos(xomi + xli - g52) +
              rec.d5232 * std::cos(-xomi + xli - g52) +
              2.0 * (rec.d4410 * std::cos(x2omi + x2li - g44) +
                     rec.d4422 * std::cos(x2li - g44) +
                     rec.d5421 * std::cos(xomi + x2li - g54) +
                     rec.d5433 * std::cos(-xomi + x2li - g54));
      xnddt *= xldot;
    }
    if (std::fabs(t - atime) >= stepp) {
      xli = xli + xldot * delt + xndt * step2;
      xni = xni + xndt * delt + xnddt * step2;
      atime += delt;
    } else {
      ft = t - atime;
      break;
    }
  }
  nm = xni + xndt * ft + xnddt * ft * ft * 0.5;
  const double xl = xli + xldot * ft + xndt * ft * ft * 0.5;
  if (rec.irez != 1)
    mm = xl - 2.0 * nodem + 2.0 * theta;
  else
    mm = xl - nodem - argpm + theta;
  const double dndt = nm - rec.no_unkozai;
  nm = rec.no_unkozai + dndt;
}
} // namespace

Sgp4Record sgp4_init(const Sgp4Elements &el) {
  Sgp4Record rec;
  rec.elements = el;
  constexpr double temp4 = 1.5e-12;
  const double epoch = el.epoch_jd - kJd1950;
  rec.epoch = epoch;
  const double ecco = el.ecco, inclo = el.inclo, argpo = el.argpo, mo = el.mo,
               bstar = el.bstar;
  const double ss = 78.0 / kRadiusEarthKm + 1.0;
  const double qzms2ttemp = (120.0 - 78.0) / kRadiusEarthKm;
  const double qzms2t = qzms2ttemp * qzms2ttemp * qzms2ttemp * qzms2ttemp;
  const double x2o3 = 2.0 / 3.0;

  // initl
  const double eccsq = ecco * ecco;
  const double omeosq = 1.0 - eccsq;
  const double rteosq = std::sqrt(omeosq);
  const double cosio = std::cos(inclo);
  const double cosio2 = cosio * cosio;
  const double ak = std::pow(kXke / el.no_kozai, x2o3);
  const double d1 = 0.75 * kJ2 * (3.0 * cosio2 - 1.0) / (rteosq * omeosq);
  double del = d1 / (ak * ak);
  const double adel =
      ak * (1.0 - del * del - del * (1.0 / 3.0 + 134.0 * del * del / 81.0));
  del = d1 / (adel * adel);
  rec.no_unkozai = el.no_kozai / (1.0 + del);
  const double no = rec.no_unkozai;
  const double ao = std::pow(kXke / no, x2o3);
  const double sinio = std::sin(inclo);
  const double po = ao * omeosq;
  const double con42 = 1.0 - 5.0 * cosio2;
  rec.con41 = -con42 - cosio2 - cosio2;
  const double posq = po * po;
  const double rp = ao * (1.0 - ecco);
  rec.gsto = gstime(epoch + 2433281.5);
  rec.a = std::pow(no * kTumin, -2.0 / 3.0);

  if (omeosq >= 0.0 || no >= 0.0) {
    rec.isimp = rp < 220.0 / kRadiusEarthKm + 1.0 ? 1 : 0;
    double sfour = ss, qzms24 = qzms2t;
    const double perige = (rp - 1.0) * kRadiusEarthKm;
    if (perige < 156.0) {
      sfour = perige - 78.0;
      if (perige < 98.0) sfour = 20.0;
      const double qzms24temp = (120.0 - sfour) / kRadiusEarthKm;
      qzms24 = qzms24temp * qzms24temp * qzms24temp * qzms24temp;
      sfour = sfour / kRadiusEarthKm + 1.0;
    }
    const double pinvsq = 1.0 / posq;
    const double tsi = 1.0 / (ao - sfour);
    rec.eta = ao * ecco * tsi;
    const double etasq = rec.eta * rec.eta;
    const double eeta = ecco * rec.eta;
    const double psisq = std::fabs(1.0 - etasq);
    const double coef = qzms24 * std::pow(tsi, 4.0);
    const double coef1 = coef / std::pow(psisq, 3.5);
    const double cc2 =
        coef1 * no *
        (ao * (1.0 + 1.5 * etasq + eeta * (4.0 + etasq)) +
         0.375 * kJ2 * tsi / psisq * rec.con41 *
             (8.0 + 3.0 * etasq * (8.0 + etasq)));
    rec.cc1 = bstar * cc2;
    double cc3 = 0.0;
    if (ecco > 1.0e-4) cc3 = -2.0 * coef * tsi * kJ3oJ2 * no * sinio / ecco;
    rec.x1mth2 = 1.0 - cosio2;
    rec.cc4 = 2.0 * no * coef1 * ao * omeosq *
              (rec.eta * (2.0 + 0.5 * etasq) + ecco * (0.5 + 2.0 * etasq) -
               kJ2 * tsi / (ao * psisq) *
                   (-3.0 * rec.con41 *
                        (1.0 - 2.0 * eeta + etasq * (1.5 - 0.5 * eeta)) +
                    0.75 * rec.x1mth2 * (2.0 * etasq - eeta * (1.0 + etasq)) *
                        std::cos(2.0 * argpo)));
    rec.cc5 = 2.0 * coef1 * ao * omeosq *
              (1.0 + 2.75 * (etasq + eeta) + eeta * etasq);
    const double cosio4 = cosio2 * cosio2;
    const double temp1 = 1.5 * kJ2 * pinvsq * no;
    const double temp2 = 0.5 * temp1 * kJ2 * pinvsq;
    const double temp3 = -0.46875 * kJ4 * pinvsq * pinvsq * no;
    rec.mdot = no + 0.5 * temp1 * rteosq * rec.con41 +
               0.0625 * temp2 * rteosq * (13.0 - 78.0 * cosio2 + 137.0 * cosio4);
    rec.argpdot = -0.5 * temp1 * con42 +
                  0.0625 * temp2 * (7.0 - 114.0 * cosio2 + 395.0 * cosio4) +
                  temp3 * (3.0 - 36.0 * cosio2 + 49.0 * cosio4);
    const double xhdot1 = -temp1 * cosio;
    rec.nodedot = xhdot1 + (0.5 * temp2 * (4.0 - 19.0 * cosio2) +
                            2.0 * temp3 * (3.0 - 7.0 * cosio2)) *
                               cosio;
    const double xpidot = rec.argpdot + rec.nodedot;
    rec.omgcof = bstar * cc3 * std::cos(argpo);
    rec.xmcof = 0.0;
    if (ecco > 1.0e-4) rec.xmcof = -x2o3 * coef * bstar / eeta;
    rec.nodecf = 3.5 * omeosq * xhdot1 * rec.cc1;
    rec.t2cof = 1.5 * rec.cc1;
    if (std::fabs(cosio + 1.0) > 1.5e-12)
      rec.xlcof = -0.25 * kJ3oJ2 * sinio * (3.0 + 5.0 * cosio) / (1.0 + cosio);
    else
      rec.xlcof = -0.25 * kJ3oJ2 * sinio * (3.0 + 5.0 * cosio) / temp4;
    rec.aycof = -0.5 * kJ3oJ2 * sinio;
    const double delmotemp = 1.0 + rec.eta * std::cos(mo);
    rec.delmo = delmotemp * delmotemp * delmotemp;
    rec.sinmao = std::sin(mo);
    rec.x7thm1 = 7.0 * cosio2 - 1.0;

    if (kTwoPi / no >= 225.0) {
      // Deep space (SDP4): period of 225 minutes or more.
      rec.deep_space = true;
      rec.isimp = 1;
      const double tc = 0.0;
      const DscomOut w = dscom(rec, epoch, ecco, argpo, tc, inclo, el.nodeo, no);
      // dpper at init leaves the elements unchanged in improved mode.
      dsinit(rec, w, tc, xpidot, eccsq, inclo);
    }
    if (rec.isimp != 1) {
      const double cc1sq = rec.cc1 * rec.cc1;
      rec.d2 = 4.0 * ao * tsi * cc1sq;
      const double temp = rec.d2 * tsi * rec.cc1 / 3.0;
      rec.d3 = (17.0 * ao + sfour) * temp;
      rec.d4 = 0.5 * temp * ao * tsi * (221.0 * ao + 31.0 * sfour) * rec.cc1;
      rec.t3cof = rec.d2 + 2.0 * cc1sq;
      rec.t4cof = 0.25 * (3.0 * rec.d3 + rec.cc1 * (12.0 * rec.d2 + 10.0 * cc1sq));
      rec.t5cof = 0.2 * (3.0 * rec.d4 + 12.0 * rec.cc1 * rec.d3 +
                         6.0 * rec.d2 * rec.d2 +
                         15.0 * cc1sq * (2.0 * rec.d2 + cc1sq));
    }
  }
  Eigen::Vector3d r, v;
  rec.init_error = sgp4_teme(rec, 0.0, r, v);
  return rec;
}

int sgp4_teme(const Sgp4Record &rec, double tsince, Eigen::Vector3d &r,
              Eigen::Vector3d &v) {
  const double nan = std::nan("");
  r.setConstant(nan);
  v.setConstant(nan);
  constexpr double temp4 = 1.5e-12;
  const double x2o3 = 2.0 / 3.0;
  const double vkmpersec = kRadiusEarthKm * kXke / 60.0;
  const double t = tsince;
  const Sgp4Elements &el = rec.elements;

  const double xmdf = el.mo + rec.mdot * t;
  const double argpdf = el.argpo + rec.argpdot * t;
  const double nodedf = el.nodeo + rec.nodedot * t;
  double argpm = argpdf, mm = xmdf;
  const double t2 = t * t;
  double nodem = nodedf + rec.nodecf * t2;
  double tempa = 1.0 - rec.cc1 * t;
  double tempe = el.bstar * rec.cc4 * t;
  double templ = rec.t2cof * t2;
  if (rec.isimp != 1) {
    const double delomg = rec.omgcof * t;
    const double delmtemp = 1.0 + rec.eta * std::cos(xmdf);
    const double delm =
        rec.xmcof * (delmtemp * delmtemp * delmtemp - rec.delmo);
    const double temp = delomg + delm;
    mm = xmdf + temp;
    argpm = argpdf - temp;
    const double t3 = t2 * t, t4 = t3 * t;
    tempa = tempa - rec.d2 * t2 - rec.d3 * t3 - rec.d4 * t4;
    tempe = tempe + el.bstar * rec.cc5 * (std::sin(mm) - rec.sinmao);
    templ = templ + rec.t3cof * t3 + t4 * (rec.t4cof + t * rec.t5cof);
  }
  double nm = rec.no_unkozai, em = el.ecco, inclm = el.inclo;
  if (rec.deep_space) dspace(rec, t, t, em, argpm, inclm, mm, nodem, nm);
  if (nm <= 0.0) return 2;
  const double am = std::pow(kXke / nm, x2o3) * tempa * tempa;
  nm = kXke / std::pow(am, 1.5);
  em -= tempe;
  if (em >= 1.0 || em < -0.001) return 1;
  if (em < 1.0e-6) em = 1.0e-6;
  mm += rec.no_unkozai * templ;
  double xlm = mm + argpm + nodem;
  nodem = std::fmod(nodem, kTwoPi);
  argpm = std::fmod(argpm, kTwoPi);
  xlm = std::fmod(xlm, kTwoPi);
  mm = std::fmod(xlm - argpm - nodem, kTwoPi);

  const double sinim = std::sin(inclm), cosim = std::cos(inclm);
  double ep = em, xincp = inclm, argpp = argpm, nodep = nodem, mp = mm;
  double sinip = sinim, cosip = cosim;
  double aycof = rec.aycof, xlcof = rec.xlcof, con41 = rec.con41,
         x1mth2 = rec.x1mth2, x7thm1 = rec.x7thm1;
  if (rec.deep_space) {
    dpper(rec, t, false, ep, xincp, nodep, argpp, mp);
    if (xincp < 0.0) {
      xincp = -xincp;
      nodep += kPi;
      argpp -= kPi;
    }
    if (ep < 0.0 || ep > 1.0) return 3;
    sinip = std::sin(xincp);
    cosip = std::cos(xincp);
    aycof = -0.5 * kJ3oJ2 * sinip;
    if (std::fabs(cosip + 1.0) > 1.5e-12)
      xlcof = -0.25 * kJ3oJ2 * sinip * (3.0 + 5.0 * cosip) / (1.0 + cosip);
    else
      xlcof = -0.25 * kJ3oJ2 * sinip * (3.0 + 5.0 * cosip) / temp4;
  }
  const double axnl = ep * std::cos(argpp);
  double temp = 1.0 / (am * (1.0 - ep * ep));
  const double aynl = ep * std::sin(argpp) + temp * aycof;
  const double xl = mp + argpp + nodep + temp * xlcof * axnl;

  // Kepler's equation in the long-period variables.
  const double u = std::fmod(xl - nodep, kTwoPi);
  double eo1 = u, tem5 = 9999.9, sineo1 = 0.0, coseo1 = 0.0;
  for (int ktr = 1; std::fabs(tem5) >= 1.0e-12 && ktr <= 10; ++ktr) {
    sineo1 = std::sin(eo1);
    coseo1 = std::cos(eo1);
    tem5 = 1.0 - coseo1 * axnl - sineo1 * aynl;
    tem5 = (u - aynl * coseo1 + axnl * sineo1 - eo1) / tem5;
    if (std::fabs(tem5) >= 0.95) tem5 = tem5 > 0.0 ? 0.95 : -0.95;
    eo1 += tem5;
  }
  const double ecose = axnl * coseo1 + aynl * sineo1;
  const double esine = axnl * sineo1 - aynl * coseo1;
  const double el2 = axnl * axnl + aynl * aynl;
  const double pl = am * (1.0 - el2);
  if (pl < 0.0) return 4;

  const double rl = am * (1.0 - ecose);
  const double rdotl = std::sqrt(am) * esine / rl;
  const double rvdotl = std::sqrt(pl) / rl;
  const double betal = std::sqrt(1.0 - el2);
  temp = esine / (1.0 + betal);
  const double sinu = am / rl * (sineo1 - aynl - axnl * temp);
  const double cosu = am / rl * (coseo1 - axnl + aynl * temp);
  double su = std::atan2(sinu, cosu);
  const double sin2u = (cosu + cosu) * sinu;
  const double cos2u = 1.0 - 2.0 * sinu * sinu;
  temp = 1.0 / pl;
  const double temp1 = 0.5 * kJ2 * temp;
  const double temp2 = temp1 * temp;
  if (rec.deep_space) {
    const double cosisq = cosip * cosip;
    con41 = 3.0 * cosisq - 1.0;
    x1mth2 = 1.0 - cosisq;
    x7thm1 = 7.0 * cosisq - 1.0;
  }
  const double mrt = rl * (1.0 - 1.5 * temp2 * betal * con41) +
                     0.5 * temp1 * x1mth2 * cos2u;
  su -= 0.25 * temp2 * x7thm1 * sin2u;
  const double xnode = nodep + 1.5 * temp2 * cosip * sin2u;
  const double xinc = xincp + 1.5 * temp2 * cosip * sinip * cos2u;
  const double mvt = rdotl - nm * temp1 * x1mth2 * sin2u / kXke;
  const double rvdot =
      rvdotl + nm * temp1 * (x1mth2 * cos2u + 1.5 * con41) / kXke;
  const double sinsu = std::sin(su), cossu = std::cos(su);
  const double snod = std::sin(xnode), cnod = std::cos(xnode);
  const double sini = std::sin(xinc), cosi = std::cos(xinc);
  const double xmx = -snod * cosi, xmy = cnod * cosi;
  const double ux = xmx * sinsu + cnod * cossu;
  const double uy = xmy * sinsu + snod * cossu;
  const double uz = sini * sinsu;
  const double vx = xmx * cossu - cnod * sinsu;
  const double vy = xmy * cossu - snod * sinsu;
  const double vz = sini * cossu;
  const double mr = mrt * kRadiusEarthKm;
  r << mr * ux, mr * uy, mr * uz;
  v << (mvt * ux + rvdot * vx) * vkmpersec, (mvt * uy + rvdot * vy) * vkmpersec,
      (mvt * uz + rvdot * vz) * vkmpersec;
  return mrt < 1.0 ? 6 : 0;
}

int sgp4_gcrf_tsince(const Sgp4Record &record, double tsince, double jd_utc,
                     Eigen::Vector3d &position_m, Eigen::Vector3d &velocity_m_s) {
  Eigen::Vector3d r, v;
  const int code = sgp4_teme(record, tsince, r, v);
  const Eigen::Matrix3d rotation =
      omni::frames::teme_to_gcrf_matrix(omni::time::utc_jd_to_tt_jd(jd_utc));
  position_m = 1000.0 * (rotation * r);
  velocity_m_s = 1000.0 * (rotation * v);
  return code;
}

int sgp4_gcrf(const Sgp4Record &record, double jd_utc,
              Eigen::Vector3d &position_m, Eigen::Vector3d &velocity_m_s) {
  return sgp4_gcrf_tsince(record, (jd_utc - record.elements.epoch_jd) * 1440.0,
                          jd_utc, position_m, velocity_m_s);
}

std::string sgp4_error_message(int code) {
  const char *reason = "unknown";
  switch (code) {
  case 1: reason = "mean eccentricity is outside 0 <= e < 1"; break;
  case 2: reason = "mean motion is not positive"; break;
  case 3: reason = "perturbed eccentricity is outside 0 <= e <= 1"; break;
  case 4: reason = "semi-latus rectum is negative"; break;
  case 6: reason = "satellite has decayed"; break;
  default: break;
  }
  return "SGP4 error " + std::to_string(code) + ": " + reason;
}

void throw_if_sgp4_error(int code) {
  if (code != 0) throw std::domain_error(sgp4_error_message(code));
}

SGP4OrbitPropagator::SGP4OrbitPropagator(double dt, Sgp4Record record)
    : dt_(dt), record_(std::move(record)) {
  if (!std::isfinite(dt) || dt <= 0)
    throw std::invalid_argument("dt must be finite and positive seconds");
  throw_if_sgp4_error(record_.init_error);
}

Eigen::VectorXd SGP4OrbitPropagator::step(const Eigen::VectorXd &state,
                                          double julian_date, double residual_s) const {
  if (state.size() < layout::BASE_SIZE)
    throw std::invalid_argument("packed state must contain at least 13 values");
  Eigen::VectorXd out = state;
  Eigen::Vector3d r, v;
  const double offset = (julian_date - record_.elements.epoch_jd) * 1440.0;
  const double elapsed = residual_s + dt_;
  throw_if_sgp4_error(sgp4_gcrf_tsince(record_, offset + elapsed / 60.0,
                                       julian_date + elapsed / 86400.0, r, v));
  out.segment<3>(layout::POSITION) = r;
  out.segment<3>(layout::VELOCITY) = v;
  return out;
}

std::pair<std::vector<double>, Eigen::MatrixXd>
SGP4OrbitPropagator::integrate(const Eigen::VectorXd &initial, double julian_date,
                               double tf, int record_every,
                               const std::function<void(std::size_t)> &progress,
                               double residual_s) const {
  if (!std::isfinite(tf) || tf < 0)
    throw std::invalid_argument("tf must be finite and nonnegative seconds");
  if (record_every < 1)
    throw std::invalid_argument("record_every must be a positive integer");
  if (initial.size() < layout::BASE_SIZE)
    throw std::invalid_argument("packed state must contain at least 13 values");
  const std::size_t total = step_count(tf, dt_);
  const auto stride = static_cast<std::size_t>(record_every);
  const std::size_t rows = 1 + total / stride + (total % stride != 0 ? 1 : 0);
  const double offset = (julian_date - record_.elements.epoch_jd) * 1440.0;
  Eigen::VectorXd y = initial;
  Eigen::Vector3d r, v;
  throw_if_sgp4_error(sgp4_gcrf_tsince(record_, offset + residual_s / 60.0,
                                       julian_date, r, v));
  y.segment<3>(layout::POSITION) = r;
  y.segment<3>(layout::VELOCITY) = v;
  std::vector<double> times;
  times.reserve(rows);
  Eigen::MatrixXd out(static_cast<Eigen::Index>(rows), y.size());
  times.push_back(0.0);
  out.row(0) = y.transpose();
  for (std::size_t step = 0; step < total; ++step) {
    const std::size_t completed = step + 1;
    const double elapsed = completed == total ? tf : static_cast<double>(completed) * dt_;
    const double t = residual_s + elapsed;
    throw_if_sgp4_error(sgp4_gcrf_tsince(record_, offset + t / 60.0,
                                         julian_date + t / 86400.0, r, v));
    y.segment<3>(layout::POSITION) = r;
    y.segment<3>(layout::VELOCITY) = v;
    if (completed % stride == 0 || completed == total) {
      out.row(static_cast<Eigen::Index>(times.size())) = y.transpose();
      times.push_back(elapsed);
    }
    if (progress) progress(1);
  }
  return {std::move(times), std::move(out)};
}
} // namespace omni::propagation
