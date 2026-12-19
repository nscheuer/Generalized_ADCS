#include "../../hardware/ADCS_subsystem/state_layout.hpp"

#include "../../helpers/math/time/time_grid.hpp"
#include "keplerian_orbit_propagator.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace omni::propagation {
namespace layout = omni::hardware::layout;
namespace {
std::pair<double, double> stumpff(double z) {
  // Avoid cancellation in both numerators. At |z| <= 0.01 the next
  // Taylor terms are smaller than 3e-19, below double precision here.
  if (std::abs(z) <= 0.01) {
    const double c = 0.5 - z * (1.0 / 24 - z * (1.0 / 720 - z * (1.0 / 40320 - z / 3628800)));
    const double s =
        1.0 / 6 - z * (1.0 / 120 - z * (1.0 / 5040 - z * (1.0 / 362880 - z / 39916800)));
    return {c, s};
  }
  const double root = std::sqrt(std::abs(z));
  if (z > 0.0) {
    const double half_sine = std::sin(0.5 * root);
    return {2.0 * half_sine * half_sine / z, (root - std::sin(root)) / (root * root * root)};
  }
  const double half_sinh = std::sinh(0.5 * root);
  return {2.0 * half_sinh * half_sinh / -z, (std::sinh(root) - root) / (root * root * root)};
}
} // namespace
Eigen::Vector3d keplerian_position_velocity_step(const Eigen::Vector3d &r, const Eigen::Vector3d &v,
                                                 double mu, double dt, Eigen::Vector3d &vout) {
  if (!std::isfinite(mu) || mu <= 0)
    throw std::invalid_argument("gravitational parameter must be finite and positive");
  const double radius = r.norm();
  if (!std::isfinite(radius) || radius <= 0)
    throw std::invalid_argument("orbital position must have positive radius");
  const double root = std::sqrt(mu), radial = r.dot(v) / radius,
               alpha = 2 / radius - v.squaredNorm() / mu;
  double chi = root * dt * (std::abs(alpha) > 1e-12 ? std::abs(alpha) : 1 / radius);
  bool converged = false;
  for (int i = 0; i < 100; ++i) {
    const double z = alpha * chi * chi;
    auto [c, s] = stumpff(z);
    const double residual = radius * radial / root * chi * chi * c +
                            (1 - alpha * radius) * chi * chi * chi * s + radius * chi - root * dt;
    const double derivative =
        radius * radial / root * chi * (1 - z * s) + (1 - alpha * radius) * chi * chi * c + radius;
    const double change = residual / derivative;
    chi -= change;
    if (std::abs(change) <= 1e-12 * std::max(1.0, std::abs(chi))) {
      converged = true;
      break;
    }
  }
  if (!converged)
    throw std::runtime_error("Keplerian universal anomaly did not converge");
  const double z = alpha * chi * chi;
  const auto [c, s] = stumpff(z);
  // Apply the increments before rounding the result. Forming f and
  // g_dot near one loses a small part of the radial correction every step.
  const double f_minus_one = -chi * chi * c / radius;
  const double g = dt - chi * chi * chi * s / root;
  const Eigen::Vector3d rout = r + (f_minus_one * r + g * v);
  const double rn = rout.norm();
  const double fd = root / (rn * radius) * (z * s - 1) * chi;
  const double g_dot_minus_one = -chi * chi * c / rn;
  vout = v + (fd * r + g_dot_minus_one * v);
  return rout;
}
KeplerianOrbitPropagator::KeplerianOrbitPropagator(double dt) : dt_(dt) {
  if (!std::isfinite(dt) || dt <= 0)
    throw std::invalid_argument("dt must be finite and positive seconds");
}
Eigen::VectorXd KeplerianOrbitPropagator::step(const Eigen::VectorXd &y, double mu) const {
  if (y.size() < layout::BASE_SIZE)
    throw std::invalid_argument("packed state must contain at least 13 values");
  Eigen::Vector3d vout;
  auto r = keplerian_position_velocity_step(y.segment<3>(layout::POSITION),
                                            y.segment<3>(layout::VELOCITY), mu, dt_, vout);
  Eigen::VectorXd out = y;
  out.segment<3>(layout::POSITION) = r;
  out.segment<3>(layout::VELOCITY) = vout;
  return out;
}
std::pair<std::vector<double>, Eigen::MatrixXd>
KeplerianOrbitPropagator::integrate(const Eigen::VectorXd &initial, double mu, double tf,
                                    int record,
                                    const std::function<void(std::size_t)> &progress) const {
  if (!std::isfinite(tf) || tf < 0)
    throw std::invalid_argument("tf must be finite and nonnegative seconds");
  if (record < 1)
    throw std::invalid_argument("record_every must be a positive integer");
  if (initial.size() < layout::BASE_SIZE)
    throw std::invalid_argument("packed state must contain at least 13 values");
  const auto [whole, rem] = split_duration(tf, dt_);
  const int full = static_cast<int>(whole);
  const int total = full + (rem > 0);
  std::vector<int> rows{0};
  for (int k = record; k <= total; k += record)
    rows.push_back(k);
  if (rows.back() != total)
    rows.push_back(total);
  std::vector<double> times;
  Eigen::MatrixXd output(rows.size(), initial.size());
  Eigen::VectorXd y = initial;
  output.row(0) = y.transpose();
  times.push_back(0);
  for (int k = 1; k <= total; ++k) {
    Eigen::Vector3d vout;
    double h = (k == full + 1 && rem > 0) ? rem : dt_;
    auto r = keplerian_position_velocity_step(y.segment<3>(layout::POSITION),
                                              y.segment<3>(layout::VELOCITY), mu, h, vout);
    y.segment<3>(layout::POSITION) = r;
    y.segment<3>(layout::VELOCITY) = vout;
    if (k % record == 0 || k == total) {
      int row = static_cast<int>(times.size());
      output.row(row) = y.transpose();
      times.push_back(k == total ? tf : std::min(k * dt_, tf));
    }
    if (progress)
      progress(1);
  }
  return {times, output};
}
} // namespace omni::propagation
