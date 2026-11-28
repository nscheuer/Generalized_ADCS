#include "wisniewski.hpp"

#include "feedback/feedback.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace omni::hardware::controllers {

Eigen::Vector3d wisniewski_step(
    const Eigen::Vector4d &q, const Eigen::Vector3d &omega,
    const Eigen::Vector4d &q_goal, const Eigen::Vector3d &w_goal,
    const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd,
    const Eigen::Ref<const Eigen::VectorXd> &readings,
    const SensorConfig &sensor_config,
    const Eigen::Ref<const Eigen::MatrixXd> &mtq_axes,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    Eigen::Ref<Eigen::VectorXd> dipole_commands) {
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const Eigen::Vector3d nan_3 = Eigen::Vector3d::Constant(nan_val);

  const auto [ok_mag, b_body] =
      read_first_sensor_body(1, readings, sensor_config);
  if (!ok_mag) {
    dipole_commands.setZero();
    return nan_3;
  }
  const double b_norm = b_body.norm();
  if (b_norm <= 1e-9) {
    dipole_commands.setZero();
    return nan_3;
  }

  const Eigen::Vector3d b_hat = b_body / b_norm;
  const auto [e_q, w_e] = magnetic_attitude_error(q, omega, q_goal, w_goal);
  const Eigen::Vector3d tau_des = -(kp * e_q) - (kd * w_e);
  const Eigen::Vector3d dipole_body = b_hat.cross(tau_des);
  allocate_dipoles(dipole_body, mtq_axes, mtq_max_dipole, dipole_commands);
  return tau_des;
}

Wisniewski::Wisniewski(const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

Wisniewski::Wisniewski(const Eigen::Vector3d &kp, const Eigen::Vector3d &kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

Wisniewski::Wisniewski(double kp, double kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

void Wisniewski::validate_sensors(
    const std::vector<std::string> &sensor_types) const {
  const bool has_mag =
      std::find(sensor_types.begin(), sensor_types.end(), "Magnetometer") !=
      sensor_types.end();
  if (!has_mag) {
    throw std::invalid_argument(
        "Wisniewski controller requires a Magnetometer onboard the satellite");
  }
}

Eigen::VectorXd Wisniewski::to_params() const {
  return Eigen::VectorXd::Zero(1);
}

} // namespace omni::hardware::controllers
