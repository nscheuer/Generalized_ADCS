#pragma once
// SGP4/SDP4 orbit propagation (WGS-72 constants, improved operation mode).
//
// Port of the reference implementation in D. A. Vallado, P. Crawford,
// R. Hujsak and T. S. Kelso, "Revisiting Spacetrack Report #3", AIAA/AAS
// Astrodynamics Specialist Conference, 2006, AIAA 2006-6753,
// doi:10.2514/6.2006-6753. The structure follows the paper's C++ code and its
// Python translation python-sgp4 by Brandon Rhodes, distributed under the MIT
// licence below. The propagation call does not modify the record: the
// deep-space resonance integrator restarts from epoch on every call, which
// gives the reference's numbers because both take the same 720-minute steps.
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
#include <Eigen/Dense>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace omni::propagation {
/// Mean elements accepted by sgp4_init (radians, rad/min, UTC Julian date).
struct Sgp4Elements {
  double epoch_jd = 0.0;  ///< Element-set epoch, UTC Julian date.
  double bstar = 0.0;     ///< B* drag term, inverse Earth radii.
  double ndot = 0.0;      ///< Mean-motion rate, rad/min^2 (stored only).
  double nddot = 0.0;     ///< Mean-motion second rate, rad/min^3 (stored only).
  double ecco = 0.0;      ///< Eccentricity.
  double argpo = 0.0;     ///< Argument of perigee, rad.
  double inclo = 0.0;     ///< Inclination, rad.
  double mo = 0.0;        ///< Mean anomaly, rad.
  double no_kozai = 0.0;  ///< Kozai mean motion, rad/min.
  double nodeo = 0.0;     ///< Right ascension of the ascending node, rad.
};

/// Initialised SGP4/SDP4 state (reference "satrec" without per-call fields).
struct Sgp4Record {
  Sgp4Elements elements;
  double epoch = 0.0;  ///< Days since 1949 December 31 00:00 UT.
  double no_unkozai = 0.0;
  int isimp = 0;
  bool deep_space = false;
  double aycof = 0, con41 = 0, cc1 = 0, cc4 = 0, cc5 = 0, d2 = 0, d3 = 0, d4 = 0,
         delmo = 0, eta = 0, argpdot = 0, omgcof = 0, sinmao = 0, t2cof = 0,
         t3cof = 0, t4cof = 0, t5cof = 0, x1mth2 = 0, x7thm1 = 0, mdot = 0,
         nodedot = 0, xlcof = 0, xmcof = 0, nodecf = 0;
  int irez = 0;
  double d2201 = 0, d2211 = 0, d3210 = 0, d3222 = 0, d4410 = 0, d4422 = 0,
         d5220 = 0, d5232 = 0, d5421 = 0, d5433 = 0, dedt = 0, del1 = 0,
         del2 = 0, del3 = 0, didt = 0, dmdt = 0, dnodt = 0, domdt = 0, e3 = 0,
         ee2 = 0, peo = 0, pgho = 0, pho = 0, pinco = 0, plo = 0, se2 = 0,
         se3 = 0, sgh2 = 0, sgh3 = 0, sgh4 = 0, sh2 = 0, sh3 = 0, si2 = 0,
         si3 = 0, sl2 = 0, sl3 = 0, sl4 = 0, gsto = 0, xfact = 0, xgh2 = 0,
         xgh3 = 0, xgh4 = 0, xh2 = 0, xh3 = 0, xi2 = 0, xi3 = 0, xl2 = 0,
         xl3 = 0, xl4 = 0, xlamo = 0, zmol = 0, zmos = 0;
  double a = 0.0;    ///< Semi-major axis, Earth radii.
  int init_error = 0;  ///< Reference error code at the epoch.
};

/// Initialise a record (reference sgp4init with WGS-72 and opsmode 'i').
Sgp4Record sgp4_init(const Sgp4Elements &elements);

/// Evaluate SGP4 at @p tsince minutes from epoch; TEME km and km/s.
/// Returns the reference error code (0 success; 6 still fills r and v).
int sgp4_teme(const Sgp4Record &record, double tsince, Eigen::Vector3d &r_km,
              Eigen::Vector3d &v_km_s);

/// Evaluate SGP4 at @p tsince minutes and return GCRF metres and m/s at
/// UTC Julian date @p jd_utc (TEME rotated with the package frame model).
int sgp4_gcrf_tsince(const Sgp4Record &record, double tsince, double jd_utc,
                     Eigen::Vector3d &position_m, Eigen::Vector3d &velocity_m_s);

/// Evaluate SGP4 at UTC Julian date @p jd_utc in GCRF metres and m/s.
int sgp4_gcrf(const Sgp4Record &record, double jd_utc,
              Eigen::Vector3d &position_m, Eigen::Vector3d &velocity_m_s);

/// "SGP4 error <code>: <reason>" for a reference error code.
std::string sgp4_error_message(int code);

/// Throw std::domain_error (ValueError in Python) with sgp4_error_message when @p code is nonzero.
void throw_if_sgp4_error(int code);

/// SGP4 orbit propagator over packed states (orbit at indices 7..12).
class SGP4OrbitPropagator {
public:
  SGP4OrbitPropagator(double dt, Sgp4Record record);
  double dt() const noexcept { return dt_; }
  const Sgp4Record &record() const noexcept { return record_; }
  /// Orbit of @p state one step after UTC Julian date @p julian_date.
  Eigen::VectorXd step(const Eigen::VectorXd &state, double julian_date,
                       double residual_s = 0.0) const;
  /// Row 0 uses julian_date plus residual_s. Elapsed times start at zero.
  std::pair<std::vector<double>, Eigen::MatrixXd>
  integrate(const Eigen::VectorXd &state, double julian_date, double tf,
            int record_every = 1,
            const std::function<void(std::size_t)> &progress = {},
            double residual_s = 0.0) const;

private:
  double dt_;
  Sgp4Record record_;
};
} // namespace omni::propagation
