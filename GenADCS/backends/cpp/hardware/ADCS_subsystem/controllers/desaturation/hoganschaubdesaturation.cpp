#include "hoganschaubdesaturation.hpp"

#include <Eigen/Geometry>
#include <algorithm>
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

void add_leftover_mtq_dump(Eigen::Ref<Eigen::VectorXd> wheel_commands,
                           Eigen::Ref<Eigen::VectorXd> dipole_commands,
                           const Eigen::Ref<const Eigen::VectorXd> &wheel_momenta,
                           const Eigen::Ref<const Eigen::MatrixXd> &wheel_axes,
                           const Eigen::Ref<const Eigen::MatrixXd> &a_pinv, double mtq_gain,
                           const Eigen::Ref<const Eigen::VectorXd> &target_momenta,
                           const Eigen::Vector3d &b_body,
                           const Eigen::Ref<const Eigen::MatrixXd> &mtq_axes,
                           const Eigen::Ref<const Eigen::VectorXd> &wheel_max_torque,
                           const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole) {
  const double b_sq = b_body.squaredNorm();
  if (mtq_gain <= 0.0 || wheel_commands.size() == 0 || b_sq <= 1e-18) {
    return;
  }
  const Eigen::Vector3d h_err = wheel_axes.transpose() * (wheel_momenta - target_momenta);
  const Eigen::Vector3d b_hat = b_body / std::sqrt(b_sq);
  const Eigen::Vector3d tau_mtq = -mtq_gain * (h_err - h_err.dot(b_hat) * b_hat);

  // Least-squares dipoles for tau_mtq = sum_j u_j (a_j x B). Every torque is
  // perpendicular to B, so solve the 2x2 system in that plane.
  Eigen::Index k = 0;
  b_hat.cwiseAbs().minCoeff(&k);
  const Eigen::Vector3d e1 = b_hat.cross(Eigen::Vector3d::Unit(k)).normalized();
  const Eigen::Vector3d e2 = b_hat.cross(e1);
  const Eigen::Index n_m = dipole_commands.size();
  Eigen::MatrixX2d g = Eigen::MatrixX2d::Zero(n_m, 2);
  for (Eigen::Index j = 0; j < n_m; ++j) {
    if (mtq_max_dipole[j] > 0.0) {
      const Eigen::Vector3d axis = mtq_axes.row(j).transpose();
      const Eigen::Vector3d column = axis.cross(b_body);
      g(j, 0) = e1.dot(column);
      g(j, 1) = e2.dot(column);
    }
  }
  const double s11 = g.col(0).squaredNorm();
  const double s12 = g.col(0).dot(g.col(1));
  const double s22 = g.col(1).squaredNorm();
  const double largest = 0.5 * (s11 + s22) + std::hypot(0.5 * (s11 - s22), s12);
  if (largest <= 0.0) {
    return;
  }
  const double t1 = e1.dot(tau_mtq);
  const double t2 = e2.dot(tau_mtq);
  const double det = s11 * s22 - s12 * s12;
  Eigen::Vector2d x;
  if (det > 1e-12 * largest * largest) {
    x << (s22 * t1 - s12 * t2) / det, (s11 * t2 - s12 * t1) / det;
  } else {
    // The magnetorquers produce torque along one line only.
    x << (s11 * t1 + s12 * t2) / (largest * largest), (s12 * t1 + s22 * t2) / (largest * largest);
  }
  const Eigen::VectorXd d_mtq = g * x;
  const Eigen::VectorXd d_rw = -(a_pinv * tau_mtq);

  double scale = 1.0;
  const auto fit = [&scale](const auto &command, const Eigen::VectorXd &delta, const auto &limit) {
    for (Eigen::Index i = 0; i < delta.size(); ++i) {
      if (delta[i] != 0.0) {
        scale = std::min(scale, (std::copysign(limit[i], delta[i]) - command[i]) / delta[i]);
      }
    }
  };
  fit(wheel_commands, d_rw, wheel_max_torque);
  fit(dipole_commands, d_mtq, mtq_max_dipole);
  if (scale <= 0.0) {
    return;
  }
  wheel_commands =
      (wheel_commands + scale * d_rw).cwiseMax(-wheel_max_torque).cwiseMin(wheel_max_torque).eval();
  dipole_commands =
      (dipole_commands + scale * d_mtq).cwiseMax(-mtq_max_dipole).cwiseMin(mtq_max_dipole).eval();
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
