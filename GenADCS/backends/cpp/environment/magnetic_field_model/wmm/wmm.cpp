#include "wmm.hpp"
#include "../../../helpers/math/time/conversions.hpp"
#include "../../native_helpers.hpp"
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
namespace omni::environment {
namespace {
// Decimal year and the length [days] of the calendar year it falls in.
std::pair<double, double> decimal_year_and_length(double jd) {
  int year = static_cast<int>(std::floor(2000.0 + (jd - 2451544.5) / 365.25));
  double start = omni::time::calendar_to_jd(year, 1, 1);
  if (jd < start) {
    --year;
    start = omni::time::calendar_to_jd(year, 1, 1);
  }
  double end = omni::time::calendar_to_jd(year + 1, 1, 1);
  if (jd >= end) {
    ++year;
    start = end;
    end = omni::time::calendar_to_jd(year + 1, 1, 1);
  }
  return {year + (jd - start) / (end - start), end - start};
}
double decimal_year(double jd) { return decimal_year_and_length(jd).first; }
} // namespace
WMM::WMM() {
  const auto path =
      environment_data_path("magnetic_field_model/wmm/WMM2025.COF");
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open magnetic coefficient file: " +
                             path.string());
  }
  std::string line, name;
  std::getline(input, line);
  std::istringstream header(line);
  header >> epoch_ >> name;
  if (!header || name != "WMM-2025") {
    throw std::runtime_error(path.string() +
                             " is not a WMM-2025 coefficient file");
  }
  g_ = Eigen::MatrixXd::Zero(13, 13);
  h_ = g_;
  g_dot_ = g_;
  h_dot_ = g_;
  std::set<std::pair<int, int>> seen;
  while (std::getline(input, line)) {
    std::istringstream row(line);
    std::string first;
    if (!(row >> first) || first.rfind("999", 0) == 0) {
      break;
    }
    int n = 0, m = 0;
    double g = 0.0, h = 0.0, g_dot = 0.0, h_dot = 0.0;
    row >> m >> g >> h >> g_dot >> h_dot;
    n = std::stoi(first);
    if (!row || n < 1 || n > 12 || m < 0 || m > n ||
        !seen.emplace(n, m).second) {
      throw std::runtime_error("invalid WMM coefficient row");
    }
    g_(n, m) = g;
    h_(n, m) = h;
    g_dot_(n, m) = g_dot;
    h_dot_(n, m) = h_dot;
  }
  if (epoch_ != 2025.0 || seen.size() != 90U) {
    throw std::runtime_error("incomplete WMM-2025 coefficient file");
  }
  const Eigen::MatrixXd scale = schmidt_table(12);
  g_ = g_.cwiseProduct(scale);
  h_ = h_.cwiseProduct(scale);
  g_dot_ = g_dot_.cwiseProduct(scale);
  h_dot_ = h_dot_.cwiseProduct(scale);
}
Eigen::Vector3d WMM::field_inertial_tesla(const Eigen::Vector3d &p,
                                          double jd) const {
  if (!p.allFinite() || !std::isfinite(jd)) {
    throw std::invalid_argument("position and epoch must be finite");
  }
  const double dt = decimal_year(jd) - epoch_;
  if (!(dt >= 0.0 && dt < 5.0)) {
    throw std::domain_error(
        "WMM2025 is valid from 2025-01-01 through 2029-12-31");
  }
  return eval_field(p, jd, g_ + dt * g_dot_, h_ + dt * h_dot_, 12);
}

std::pair<Eigen::Vector3d, Eigen::Vector3d>
WMM::field_and_rate_inertial_tesla(const Eigen::Vector3d &p, const Eigen::Vector3d &v,
                                   double jd) const {
  if (!p.allFinite() || !v.allFinite() || !std::isfinite(jd)) {
    throw std::invalid_argument("position, velocity and epoch must be finite");
  }
  const auto [year, length_days] = decimal_year_and_length(jd);
  const double dt = year - epoch_;
  if (!(dt >= 0.0 && dt < 5.0)) {
    throw std::domain_error("WMM2025 is valid from 2025-01-01 through 2029-12-31");
  }
  // Secular variation is per decimal year.
  const double per_second = 1.0 / (length_days * 86400.0);
  return eval_field_and_rate(p, v, jd, g_ + dt * g_dot_, h_ + dt * h_dot_, g_dot_ * per_second,
                             h_dot_ * per_second, 12);
}

} // namespace omni::environment
