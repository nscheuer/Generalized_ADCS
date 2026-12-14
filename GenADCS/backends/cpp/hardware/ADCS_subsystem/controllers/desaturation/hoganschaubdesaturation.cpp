#include "hoganschaubdesaturation.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <limits>
#include <string>
#include <stdexcept>

namespace omni::hardware::controllers {

Eigen::VectorXd hogan_schaub_u0(
    const Eigen::Ref<const Eigen::VectorXd> &wheel_momenta, double gain,
    const Eigen::Ref<const Eigen::VectorXd> &target_momenta) {
  if (target_momenta.size() != wheel_momenta.size()) {
    throw std::invalid_argument(
        "hogan_schaub_u0: target_momenta must have one entry per wheel");
  }
  return gain * (wheel_momenta - target_momenta);
}

void hogan_schaub_mtq_dump(
    const Eigen::Ref<const Eigen::VectorXd> &wheel_momenta,
    const Eigen::Ref<const Eigen::MatrixXd> &wheel_axes, double mtq_gain,
    const Eigen::Ref<const Eigen::VectorXd> &target_momenta,
    const Eigen::Ref<const Eigen::VectorXd> &readings,
    const SensorConfig &sensor_config,
    const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    Eigen::Ref<Eigen::VectorXd> dipole_commands) {
  if (mtq_gain <= 0.0 || dipole_commands.size() == 0) {
    dipole_commands.setZero();
    return;
  }
  const auto [ok_mag, b_body] =
      read_first_sensor_body(1, readings, sensor_config);
  if (!ok_mag) {
    dipole_commands.setZero();
    return;
  }
  const double b_sq = b_body.squaredNorm();
  if (b_sq <= 1e-18) {
    dipole_commands.setZero();
    return;
  }
  Eigen::Vector3d h_err_body = Eigen::Vector3d::Zero();
  for (Eigen::Index w = 0; w < wheel_momenta.size(); ++w) {
    h_err_body +=
        wheel_axes.row(w).transpose() * (wheel_momenta[w] - target_momenta[w]);
  }
  const Eigen::Vector3d dipole_body =
      (mtq_gain / b_sq) * h_err_body.cross(b_body);
  allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
}

HoganSchaubManagement::HoganSchaubManagement(double gain,
                                             double target_momentum,
                                             double mtq_gain)
    : gain_(gain), target_momentum_(target_momentum),
      target_momenta_(Eigen::VectorXd::Constant(1, target_momentum)),
      per_wheel_(false), mtq_gain_(mtq_gain) {
  validate();
}

HoganSchaubManagement::HoganSchaubManagement(
    double gain, const Eigen::VectorXd &target_momenta, double mtq_gain)
    : gain_(gain), target_momentum_(std::numeric_limits<double>::quiet_NaN()),
      target_momenta_(target_momenta), per_wheel_(true), mtq_gain_(mtq_gain) {
  if (target_momenta_.size() == 0) {
    throw std::invalid_argument(
        "target_momentum must be a scalar or a non-empty per-wheel vector");
  }
  validate();
}

void HoganSchaubManagement::validate() const {
  if (!std::isfinite(gain_) || gain_ <= 0.0) {
    throw std::invalid_argument(
        "HoganSchaubManagement gain must be finite and positive");
  }
  if (!target_momenta_.allFinite()) {
    throw std::invalid_argument("target_momentum must be finite");
  }
  if (!std::isfinite(mtq_gain_) || mtq_gain_ < 0.0) {
    throw std::invalid_argument("mtq_gain must be finite and nonnegative");
  }
}

Eigen::VectorXd HoganSchaubManagement::to_params() const {
  Eigen::VectorXd p(3);
  p << gain_, target_momentum_, mtq_gain_;
  return p;
}

Eigen::VectorXd
HoganSchaubManagement::target_vector(Eigen::Index n_wheels) const {
  if (!per_wheel_) {
    return Eigen::VectorXd::Constant(n_wheels, target_momentum_);
  }
  if (target_momenta_.size() != n_wheels) {
    throw std::invalid_argument(
        "target_momentum has " + std::to_string(target_momenta_.size()) +
        " entries but the satellite has " + std::to_string(n_wheels) +
        " reaction wheels");
  }
  return target_momenta_;
}

} // namespace omni::hardware::controllers
