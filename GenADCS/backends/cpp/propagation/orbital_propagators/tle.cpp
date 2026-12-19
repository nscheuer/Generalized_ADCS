#include "tle.hpp"

#include "../../helpers/math/frames/conversions.hpp"
#include "../../helpers/math/time/conversions.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace omni::propagation {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 2.0 * kPi;
constexpr double kXpdotp = 1440.0 / kTwoPi;
constexpr double kRho0 = 0.15696615;
const std::string kAlpha5 = "ABCDEFGHJKLMNPQRSTUVWXYZ";

std::string rstrip(const std::string &text) {
  std::size_t end = text.size();
  while (end > 0 && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
  return text.substr(0, end);
}

std::string trim(const std::string &text) {
  std::size_t start = 0;
  while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start]))) ++start;
  return rstrip(text.substr(start));
}

double parse_double(const std::string &field) {
  const std::string text = trim(field);
  if (text.empty()) throw std::invalid_argument("TLE field is not a number: '" + field + "'");
  char *end = nullptr;
  errno = 0;
  const double value = std::strtod(text.c_str(), &end);
  if (end != text.c_str() + text.size() || errno == ERANGE)
    throw std::invalid_argument("TLE field is not a number: '" + field + "'");
  return value;
}

int parse_int(const std::string &field) {
  const std::string text = trim(field);
  if (text.empty()) throw std::invalid_argument("TLE field is not a number: '" + field + "'");
  char *end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (end != text.c_str() + text.size())
    throw std::invalid_argument("TLE field is not a number: '" + field + "'");
  return static_cast<int>(value);
}

// Parse " 12345-3" style fields as 0.12345e-3.
double implied_decimal(const std::string &field) {
  const double sign = field[0] == '-' ? -1.0 : 1.0;
  std::string digits = field.substr(1, 5);
  for (char &c : digits)
    if (c == ' ') c = '0';
  const double mantissa = parse_double("0." + digits);
  return sign * mantissa * std::pow(10.0, parse_int(field.substr(6, 2)));
}

int satnum_from_field(const std::string &field) {
  const std::string text = trim(field);
  if (!text.empty() && std::isalpha(static_cast<unsigned char>(text[0]))) {
    const auto index = kAlpha5.find(text[0]);
    if (index == std::string::npos)
      throw std::invalid_argument("invalid Alpha-5 satellite number");
    return static_cast<int>((10 + index) * 10000) + parse_int(text.substr(1));
  }
  return parse_int(text);
}

double jd_of_year_start(int year) {
  return 367.0 * year - std::floor(7.0 * year * 0.25) + std::floor(275.0 / 9.0) +
         1721013.5;
}

int calendar_year(double jd) {
  const double z = std::floor(jd + 0.5);
  const double alpha = std::floor((z - 1867216.25) / 36524.25);
  const double a = z + 1 + alpha - std::floor(alpha / 4);
  const double b = a + 1524;
  const double c = std::floor((b - 122.1) / 365.25);
  const double d = std::floor(365.25 * c);
  const double e = std::floor((b - d) / 30.6001);
  const double month = e < 14 ? e - 1 : e - 13;
  return static_cast<int>(month > 2 ? c - 4716 : c - 4715);
}

// Python-style floor modulo for degrees.
double mod360(double value) {
  double out = std::fmod(value, 360.0);
  if (out != 0.0 && out < 0.0) out += 360.0;
  return out;
}

double py_mod(double value, double modulus) {
  double out = std::fmod(value, modulus);
  if (out != 0.0 && (out < 0.0) != (modulus < 0.0)) out += modulus;
  return out;
}

std::string format(const char *pattern, double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof buffer, pattern, value);
  return buffer;
}

std::string format_int(const char *pattern, long long value) {
  char buffer[64];
  std::snprintf(buffer, sizeof buffer, pattern, value);
  return buffer;
}

double wrap_angle(double x) {
  const double y = py_mod(x, kTwoPi);
  return (kTwoPi - y) < 1e-9 ? 0.0 : y;
}

using Vector6 = Eigen::Matrix<double, 6, 1>;

Vector6 equinoctial_from_rv(const Eigen::Vector3d &r, const Eigen::Vector3d &v,
                            double mu) {
  const Vector6 c = classical_from_rv(r, v, mu);
  const double a = c[0], e = c[1], inc = c[2], raan = c[3], argp = c[4];
  const double mean = mean_anomaly_from_true(e, c[5]);
  const double lon_peri = raan + argp;
  const double t = std::tan(inc / 2.0);
  Vector6 out;
  out << a, e * std::cos(lon_peri), e * std::sin(lon_peri), t * std::cos(raan),
      t * std::sin(raan), lon_peri + mean;
  return out;
}

Vector6 classical_from_equinoctial(const Vector6 &q) {
  const double a = q[0], f = q[1], g = q[2], h = q[3], k = q[4], lon = q[5];
  const double e = std::hypot(f, g);
  const double inc = 2.0 * std::atan(std::hypot(h, k));
  const double raan = std::hypot(h, k) > 1e-12 ? std::atan2(k, h) : 0.0;
  const double lon_peri = e > 1e-12 ? std::atan2(g, f) : raan;
  const double argp = lon_peri - raan;
  Vector6 out;
  out << a, e, inc, py_mod(raan, kTwoPi), py_mod(argp, kTwoPi),
      py_mod(lon - lon_peri, kTwoPi);
  return out;
}
} // namespace

int tle_checksum(const std::string &line) {
  int sum = 0;
  for (std::size_t i = 0; i < line.size() && i < 68; ++i) {
    const char c = line[i];
    if (std::isdigit(static_cast<unsigned char>(c))) sum += c - '0';
    else if (c == '-') sum += 1;
  }
  return sum % 10;
}

TleElements parse_tle(const std::string &line1, const std::string &line2,
                      bool verify_checksum) {
  const std::string l1 = rstrip(line1), l2 = rstrip(line2);
  for (const std::string *line : {&l1, &l2})
    for (char c : *line)
      if (static_cast<unsigned char>(c) > 127)
        throw std::invalid_argument("TLE lines must be ASCII");
  if (!(l1.size() >= 64 && l1.compare(0, 2, "1 ") == 0 && l1[8] == ' ' &&
        l1[23] == '.' && l1[32] == ' ' && l1[34] == '.' && l1[43] == ' ' &&
        l1[52] == ' ' && l1[61] == ' ' && l1[63] == ' '))
    throw std::invalid_argument("TLE line 1 is not in the standard column layout");
  if (!(l2.size() >= 63 && l2.compare(0, 2, "2 ") == 0 && l2[7] == ' ' &&
        l2[11] == '.' && l2[16] == ' ' && l2[20] == '.' && l2[25] == ' ' &&
        l2[33] == ' ' && l2[37] == '.' && l2[42] == ' ' && l2[46] == '.' &&
        l2[51] == ' '))
    throw std::invalid_argument("TLE line 2 is not in the standard column layout");
  if (l1.substr(2, 5) != l2.substr(2, 5))
    throw std::invalid_argument("TLE satellite numbers in lines 1 and 2 do not match");
  if (verify_checksum) {
    int number = 1;
    for (const std::string *line : {&l1, &l2}) {
      if (line->size() >= 69 && std::isdigit(static_cast<unsigned char>((*line)[68])) &&
          (*line)[68] - '0' != tle_checksum(*line))
        throw std::invalid_argument("TLE line " + std::to_string(number) +
                                    " checksum does not match");
      ++number;
    }
  }
  TleElements out;
  const int two_digit_year = parse_int(l1.substr(18, 2));
  const double epoch_days = parse_double(l1.substr(20, 12));
  const double ndot = parse_double(l1.substr(33, 10));
  const double nddot = implied_decimal(l1.substr(44, 8));
  const double bstar = implied_decimal(l1.substr(53, 8));
  const double inclo = parse_double(l2.substr(8, 8));
  const double nodeo = parse_double(l2.substr(17, 8));
  std::string ecc = l2.substr(26, 7);
  for (char &c : ecc)
    if (c == ' ') c = '0';
  const double ecco = parse_double("0." + ecc);
  const double argpo = parse_double(l2.substr(34, 8));
  const double mo = parse_double(l2.substr(43, 8));
  const double no_revday = parse_double(l2.substr(52, 11));
  out.satnum = satnum_from_field(l1.substr(2, 5));
  out.classification = l1[7] == ' ' ? 'U' : l1[7];
  const int year = two_digit_year + (two_digit_year < 57 ? 2000 : 1900);
  constexpr double deg = kPi / 180.0;
  Sgp4Elements &e = out.elements;
  e.epoch_jd = jd_of_year_start(year) + epoch_days;
  e.bstar = bstar;
  e.ndot = ndot / (kXpdotp * 1440.0);
  e.nddot = nddot / (kXpdotp * 1440.0 * 1440.0);
  e.ecco = ecco;
  e.argpo = argpo * deg;
  e.inclo = inclo * deg;
  e.mo = mo * deg;
  e.no_kozai = no_revday / kXpdotp;
  e.nodeo = nodeo * deg;
  return out;
}

Sgp4Record tle_record(const std::string &line1, const std::string &line2,
                      bool verify_checksum) {
  return sgp4_init(parse_tle(line1, line2, verify_checksum).elements);
}

std::string tle_bstar_field(double value) {
  if (!std::isfinite(value)) throw std::invalid_argument("bstar must be finite");
  if (value == 0.0) return " 00000-0";
  // At exponent -9 leading zeros are allowed. Scale directly in
  // units of 1e-14 to round halfway cases only once.
  int exponent = std::max(-9, static_cast<int>(std::floor(std::log10(std::fabs(value)))) + 1);
  const double scaled =
      exponent == -9 ? std::fabs(value) * 1e14 : std::fabs(value) / std::pow(10.0, exponent) * 1e5;
  long long mantissa = static_cast<long long>(std::nearbyint(scaled));
  if (mantissa >= 100000) {
    mantissa /= 10;
    exponent += 1;
  }
  if (mantissa == 0 || exponent > 9)
    throw std::invalid_argument("bstar magnitude cannot be represented in a TLE");
  return std::string(value < 0 ? "-" : " ") + format_int("%05lld", mantissa) +
         (exponent >= 0 ? "+" : "-") + std::to_string(std::abs(exponent));
}

std::pair<std::string, std::string>
format_tle(double epoch_jd, double inclination, double ascending_node,
           double eccentricity, double argument_of_periapsis,
           double mean_anomaly, double mean_motion_rev_per_day, double bstar,
           int satellite_number, char classification) {
  if (satellite_number < 0 || satellite_number > 99999)
    throw std::invalid_argument("satellite_number must be between 0 and 99999");
  if (classification != 'U' && classification != 'C' && classification != 'S')
    throw std::invalid_argument("classification must be 'U', 'C', or 'S'");
  if (!(eccentricity >= 0.0 && eccentricity < 1.0))
    throw std::invalid_argument("a TLE needs 0 <= e < 1");
  const int year = calendar_year(epoch_jd);
  if (year < 1957 || year > 2056)
    throw std::invalid_argument("TLE epochs must lie between 1957 and 2056");
  const double epoch_day = epoch_jd - jd_of_year_start(year);
  constexpr double rad = 180.0 / kPi;
  const double inc = inclination * rad;
  const double raan = mod360(ascending_node * rad);
  const double argp = mod360(argument_of_periapsis * rad);
  const double ma = mod360(mean_anomaly * rad);
  const long long e7 = static_cast<long long>(std::nearbyint(eccentricity * 1e7));
  if (e7 >= 10000000)
    throw std::invalid_argument("eccentricity cannot be represented in a TLE");
  // Check the rounded field, since even a value below 100 can need 12 columns.
  const std::string motion = format("%11.8f", mean_motion_rev_per_day);
  if (!std::isfinite(mean_motion_rev_per_day) || mean_motion_rev_per_day <= 0.0 ||
      motion.size() != 11 || motion == " 0.00000000")
    throw std::invalid_argument("mean motion cannot be represented in a TLE");
  std::string line1 = "1 " + format_int("%05lld", satellite_number) +
                      classification + " 00000A   " +
                      format_int("%02lld", year % 100) +
                      format("%012.8f", epoch_day) + "  .00000000  00000-0 " +
                      tle_bstar_field(bstar) + " 0  999";
  std::string line2 = "2 " + format_int("%05lld", satellite_number) + " " +
                      format("%8.4f", inc) + " " + format("%8.4f", raan) + " " +
                      format_int("%07lld", e7) + " " + format("%8.4f", argp) +
                      " " + format("%8.4f", ma) + " " +
                      motion + "00000";
  line1 += std::to_string(tle_checksum(line1));
  line2 += std::to_string(tle_checksum(line2));
  return {line1, line2};
}

Eigen::Matrix<double, 6, 1> classical_from_rv(const Eigen::Vector3d &r,
                                              const Eigen::Vector3d &v,
                                              double mu) {
  const double rn = r.norm(), vn = v.norm();
  if (!std::isfinite(mu) || mu <= 0.0 || rn == 0.0)
    throw std::invalid_argument(
        "mu must be finite and positive and position must be nonzero");
  const Eigen::Vector3d h = r.cross(v);
  const double hn = h.norm();
  if (hn == 0.0)
    throw std::invalid_argument("Keplerian elements are undefined for a radial state");
  const Eigen::Vector3d evec = v.cross(h) / mu - r / rn;
  const double e = evec.norm();
  const double potential = mu / rn;
  const double energy = vn * vn / 2.0 - potential;
  // Near escape speed the two terms can cancel to either sign.
  if (!std::isfinite(energy) ||
      energy >= -8.0 * std::numeric_limits<double>::epsilon() * potential)
    throw std::invalid_argument("classical elliptic elements require a bound orbit");
  const double a = -mu / (2.0 * energy);
  const double inc = std::acos(std::clamp(h[2] / hn, -1.0, 1.0));
  const Eigen::Vector3d nvec(-h[1], h[0], 0.0);
  const double nn = nvec.norm();
  constexpr double tol = 1e-12;
  const double sign_hz = h[2] > 0 ? 1.0 : (h[2] < 0 ? -1.0 : 0.0);
  const double raan = nn > tol ? py_mod(std::atan2(nvec[1], nvec[0]), kTwoPi) : 0.0;
  double argp = 0.0, nu = 0.0;
  if (e > tol) {
    if (nn > tol)
      argp = py_mod(std::atan2(nvec.cross(evec).dot(h) / (nn * e * hn),
                               nvec.dot(evec) / (nn * e)),
                    kTwoPi);
    else
      argp = py_mod(std::atan2(sign_hz * evec[1], evec[0]), kTwoPi);
    nu = py_mod(std::atan2(evec.cross(r).dot(h) / (e * rn * hn),
                           evec.dot(r) / (e * rn)),
                kTwoPi);
  } else if (nn > tol) {
    nu = py_mod(std::atan2(nvec.cross(r).dot(h) / (nn * rn * hn),
                           nvec.dot(r) / (nn * rn)),
                kTwoPi);
  } else {
    nu = py_mod(std::atan2(sign_hz * r[1], r[0]), kTwoPi);
  }
  Eigen::Matrix<double, 6, 1> out;
  out << a, e, inc, wrap_angle(raan), wrap_angle(argp), wrap_angle(nu);
  return out;
}

double mean_anomaly_from_true(double e, double nu) {
  const double big_e = 2.0 * std::atan2(std::sqrt(1.0 - e) * std::sin(nu / 2.0),
                                        std::sqrt(1.0 + e) * std::cos(nu / 2.0));
  return py_mod(big_e - e * std::sin(big_e), kTwoPi);
}

std::pair<std::string, std::string>
osculating_tle(const Eigen::Vector3d &position, const Eigen::Vector3d &velocity,
               double julian_date, int satellite_number, char classification,
               double mu) {
  // Invert the SGP4 import rotation for both quasi-inertial vectors.
  const double jd_tt = omni::time::utc_jd_to_tt_jd(julian_date);
  const auto to_teme = omni::frames::gcrf_to_teme_matrix(jd_tt);
  const auto c = classical_from_rv(to_teme * position, to_teme * velocity, mu);
  const double mean_motion = std::sqrt(mu / (c[0] * c[0] * c[0])) * 86400.0 / kTwoPi;
  return format_tle(julian_date, c[2], c[3], c[1], c[4],
                    mean_anomaly_from_true(c[1], c[5]), mean_motion, 0.0,
                    satellite_number, classification);
}

double average_bstar(const Eigen::VectorXd &areas,
                     const Eigen::VectorXd &drag_coefficients, double mass) {
  if (!(mass > 0.0))
    throw std::invalid_argument("satellite mass must be positive to derive B*");
  if (areas.size() != drag_coefficients.size())
    throw std::invalid_argument("panel arrays must have matching sizes");
  double total = 0.0;
  for (Eigen::Index i = 0; i < areas.size(); ++i)
    total += drag_coefficients[i] * areas[i];
  const double value = 0.5 * kRho0 * (total / 4.0) / mass;
  if (!std::isfinite(value)) throw std::invalid_argument("bstar must be finite");
  return value;
}

TleFit fit_tle(const Eigen::Vector3d &position, const Eigen::Vector3d &velocity,
               double julian_date, double bstar, int fit_iterations,
               double fit_tol_m, double mu, double residual_s) {
  if (!std::isfinite(bstar)) throw std::invalid_argument("bstar must be finite");
  if (fit_iterations < 1)
    throw std::invalid_argument("fit_iterations must be a positive integer");
  if (!std::isfinite(fit_tol_m) || fit_tol_m <= 0.0)
    throw std::invalid_argument("fit_tol_m must be finite and positive");
  // Corrections are differences between element sets in the TLE frame.
  // Mixing a GCRF target with TEME mean elements is ill-conditioned near 180 deg.
  const double jd_tt = omni::time::utc_jd_to_tt_jd(julian_date);
  const auto to_teme = omni::frames::gcrf_to_teme_matrix(jd_tt);
  const Eigen::Vector3d target_position = to_teme * position;
  const Vector6 target = equinoctial_from_rv(target_position, to_teme * velocity, mu);
  Vector6 mean = target;
  TleFit best;
  best.residual_m = std::numeric_limits<double>::infinity();
  bool refining = false;
  for (int k = 1; k <= fit_iterations; ++k) {
    // A failed correction does not invalidate an earlier TLE.
    try {
      const Vector6 c = classical_from_equinoctial(mean);
      if (!(std::isfinite(c[0]) && c[0] > 0 && c[1] >= 0.0 && c[1] < 1.0))
        throw std::invalid_argument(
            "SGP4 mean-element fit left the elliptic range; the orbit is not "
            "representable by a TLE");
      const double mean_motion = std::sqrt(mu / (c[0] * c[0] * c[0])) * 86400.0 / kTwoPi;
      const auto lines = format_tle(julian_date, c[2], c[3], c[1], c[4], c[5], mean_motion, bstar);
      const Sgp4Record record = tle_record(lines.first, lines.second);
      Eigen::Vector3d r, v;
      const double tsince = (julian_date - record.elements.epoch_jd) * 1440.0 + residual_s / 60.0;
      const int code = sgp4_teme(record, tsince, r, v);
      if (code != 0)
        throw std::invalid_argument("TLE fit failed: " + sgp4_error_message(code));
      r *= 1000.0;
      v *= 1000.0;
      const double residual = (r - target_position).norm();
      if (!std::isfinite(residual) || !v.allFinite())
        throw std::invalid_argument("TLE fit failed: non-finite SGP4 state");
      if (residual < best.residual_m) {
        best.lines = lines;
        best.residual_m = residual;
        best.passes = k;
      }
      if (refining)
        break;
      // Try one more correction for mean-element precision, keeping the best fit.
      refining = residual < fit_tol_m;
      Vector6 delta = target - equinoctial_from_rv(r, v, mu);
      delta[5] = py_mod(delta[5] + kPi, kTwoPi) - kPi;
      mean += delta;
    } catch (const std::invalid_argument &) {
      if (best.passes == 0)
        throw;
      break;
    }
  }
  return best;
}
} // namespace omni::propagation
