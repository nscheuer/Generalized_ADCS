#pragma once
// Two-line element (TLE) parsing, formatting and the SGP4 mean-element fit.
// The parse follows the reference twoline2rv of Vallado et al. (2006,
// AIAA 2006-6753); formatting, B* from drag geometry and the fixed-point fit
// follow GenADCS 0.2.2 (Orbital_State.to_TLE and SGP4Orbit), in SI units.
#include "../../helpers/earth_constants.hpp"
#include "sgp4_orbit_propagator.hpp"

#include <Eigen/Dense>
#include <string>
#include <utility>

namespace omni::propagation {
/// TT-compatible Earth GM for Cartesian conversion and fitting (m^3/s^2). SGP4 uses WGS-72.
inline constexpr double kTleEarthMu = omni::constants::EARTH_MU_M3_S2;

/// Parsed TLE: SGP4 elements plus catalogue identification.
struct TleElements {
  Sgp4Elements elements;
  int satnum = 0;
  char classification = 'U';
};

/// Fitted TLE lines, the position residual at the epoch (m) and pass count.
struct TleFit {
  std::pair<std::string, std::string> lines;
  double residual_m = 0.0;
  int passes = 0;
};

/// Modulo-10 checksum of the first 68 characters of a TLE line.
int tle_checksum(const std::string &line);
/// Parse two TLE lines (reference twoline2rv); throws std::invalid_argument.
TleElements parse_tle(const std::string &line1, const std::string &line2,
                      bool verify_checksum = true);
/// Parse and initialise; throws on malformed lines only.
Sgp4Record tle_record(const std::string &line1, const std::string &line2,
                      bool verify_checksum = true);
/// B* in the TLE's 8-character implied-decimal/exponent field.
std::string tle_bstar_field(double value);
/// Format mean elements (radians, rev/day, UTC JD) as TLE lines (0.2.2 layout).
std::pair<std::string, std::string>
format_tle(double epoch_jd, double inclination, double ascending_node,
           double eccentricity, double argument_of_periapsis,
           double mean_anomaly, double mean_motion_rev_per_day,
           double bstar = 0.0, int satellite_number = 99999,
           char classification = 'U');
/// Classical elliptic elements [a, e, i, raan, argp, nu] (0.2.2 rule).
Eigen::Matrix<double, 6, 1> classical_from_rv(const Eigen::Vector3d &r,
                                              const Eigen::Vector3d &v,
                                              double mu);
/// Mean anomaly from eccentricity and true anomaly, in [0, 2 pi).
double mean_anomaly_from_true(double e, double nu);
/// Osculating state formatted as an approximate TLE with B* = 0 (0.2.2 to_TLE).
std::pair<std::string, std::string>
osculating_tle(const Eigen::Vector3d &position, const Eigen::Vector3d &velocity,
               double julian_date, int satellite_number = 99999,
               char classification = 'U', double mu = kTleEarthMu);
/// B* = 0.5 rho0 (sum Cd A / 4) / m with rho0 = 0.15696615 kg/m^2/ER.
double average_bstar(const Eigen::VectorXd &areas,
                     const Eigen::VectorXd &drag_coefficients, double mass);
/// Fixed-point fit of SGP4 mean elements to a GCRF state (0.2.2 _fit_tle).
TleFit fit_tle(const Eigen::Vector3d &position, const Eigen::Vector3d &velocity,
               double julian_date, double bstar = 0.0, int fit_iterations = 20,
               double fit_tol_m = 20.0, double mu = kTleEarthMu,
               double residual_s = 0.0);
} // namespace omni::propagation
