#include "magspin.hpp"

#include "helpers/math/rotations/rotation_types.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni::hardware::controllers {

Eigen::Vector3d
magspin_step(const Eigen::Vector4d &q, const Eigen::Vector3d &omega, const Eigen::Vector4d &q_goal,
             const Eigen::Matrix3d &inertia, const Eigen::Vector3d &axis, double target_momentum,
             double tol_ss, double tol_p, double k, double max_dipole,
             const Eigen::Ref<const Eigen::VectorXd> &readings, const SensorConfig &sensor_config,
             const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
             const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
             Eigen::Ref<Eigen::VectorXd> dipole_commands, const Eigen::Vector3d &goal_axis) {
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const Eigen::Vector3d nan_3 = Eigen::Vector3d::Constant(nan_val);

  const auto [ok_mag, b_body] = read_first_sensor_body(1, readings, sensor_config);
  if (!ok_mag || b_body.squaredNorm() <= 1e-18) {
    dipole_commands.setZero();
    return nan_3;
  }

  if (q_goal.array().isNaN().any()) {
    dipole_commands.setZero();
    return nan_3;
  }

  // Rotate the goal boresight directly via the relative quaternion q * conj(q_goal).
  // quaternion_to_dcm keeps the |q|^2 scaling, so a non-unit q still gives the
  // right direction after the normalisation below (as in Python and Rust).
  const Eigen::Vector4d q_rel = omni::rotations::multiply(q, omni::rotations::conjugate(q_goal));
  const Eigen::Vector3d target_body = omni::rotations::quaternion_to_dcm(q_rel) * goal_axis;
  const double target_norm = target_body.norm();
  if (target_norm <= 1e-12) {
    dipole_commands.setZero();
    return nan_3;
  }
  const Eigen::Vector3d s = target_body / target_norm;

  const Eigen::Vector3d h = inertia * omega;
  const double h_norm = h.norm();
  const Eigen::Vector3d h_bar = axis * target_momentum;

  const double e_ss = (axis - h / target_momentum).norm();
  const double e_p =
      (h_norm > 1e-12) ? (s - h / h_norm).norm() : std::numeric_limits<double>::infinity();

  Eigen::Vector3d mu_raw;
  if (e_ss > tol_ss) {
    mu_raw = b_body.cross(h_bar - h);
  } else if (e_p > tol_p) {
    mu_raw = b_body.cross(s * h_norm - h);
  } else {
    dipole_commands.setZero();
    return Eigen::Vector3d::Zero();
  }

  const double mu_raw_norm = mu_raw.norm();
  if (mu_raw_norm <= 1e-18) {
    dipole_commands.setZero();
    return Eigen::Vector3d::Zero();
  }

  double mu_limit = max_dipole;
  if (mu_limit <= 0.0) {
    for (Eigen::Index i = 0; i < mtq_max_dipole.size(); ++i) {
      if (mtq_max_dipole[i] > mu_limit) {
        mu_limit = mtq_max_dipole[i];
      }
    }
  }

  const double alpha = std::isinf(k) ? 1.0 : std::tanh(k * mu_raw_norm / target_momentum);

  const Eigen::Vector3d dipole_body = mu_limit * alpha * (mu_raw / mu_raw_norm);
  allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
  return dipole_body.cross(b_body);
}

MagSpin::MagSpin(const Eigen::Vector3d &axis, double target_momentum, double tol_ss, double tol_p,
                 double k, std::optional<double> max_dipole)
    : target_momentum_(target_momentum), tol_ss_(tol_ss), tol_p_(tol_p), k_(k),
      max_dipole_(max_dipole) {
  if (!axis.allFinite()) {
    throw std::invalid_argument("MagSpin axis must be a finite 3-vector");
  }
  const double norm = axis.norm();
  if (norm <= 0.0) {
    throw std::invalid_argument("MagSpin axis must be non-zero");
  }
  axis_unit_ = axis / norm;

  if (!std::isfinite(target_momentum_) || target_momentum_ <= 0.0) {
    throw std::invalid_argument("MagSpin target_momentum must be finite and positive");
  }
  if (!std::isfinite(tol_ss_) || tol_ss_ <= 0.0) {
    throw std::invalid_argument("MagSpin tol_ss must be finite and positive");
  }
  if (!std::isfinite(tol_p_) || tol_p_ <= 0.0) {
    throw std::invalid_argument("MagSpin tol_p must be finite and positive");
  }
  if (std::isnan(k_) || k_ <= 0.0) {
    throw std::invalid_argument("MagSpin k must be positive (or inf)");
  }
  if (max_dipole_.has_value()) {
    if (!std::isfinite(*max_dipole_) || *max_dipole_ <= 0.0) {
      throw std::invalid_argument("MagSpin max_dipole must be finite and positive");
    }
  }
}

void MagSpin::validate_sensors(const std::vector<std::string> &sensor_types) const {
  const bool has_mag =
      std::find(sensor_types.begin(), sensor_types.end(), "Magnetometer") != sensor_types.end();
  if (!has_mag) {
    throw std::invalid_argument("MagSpin controller requires a Magnetometer onboard the satellite");
  }
}

Eigen::VectorXd MagSpin::to_params() const {
  Eigen::VectorXd p(8);
  p[0] = axis_unit_[0];
  p[1] = axis_unit_[1];
  p[2] = axis_unit_[2];
  p[3] = target_momentum_;
  p[4] = tol_ss_;
  p[5] = tol_p_;
  p[6] = k_;
  p[7] = max_dipole_.has_value() ? *max_dipole_ : -1.0;
  return p;
}

} // namespace omni::hardware::controllers
