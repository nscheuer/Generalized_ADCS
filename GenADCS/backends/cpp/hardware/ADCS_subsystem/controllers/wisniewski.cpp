#include "wisniewski.hpp"

#include "feedback/feedback.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni::hardware::controllers {

Eigen::Vector3d wisniewski_step(
    const Eigen::Vector4d &q, const Eigen::Vector3d &omega, const Eigen::Vector4d &q_goal,
    const Eigen::Vector3d &w_goal, const Eigen::Matrix3d &lambda_s, const Eigen::Matrix3d &lambda_q,
    const Eigen::Matrix3d &inertia, const Eigen::Ref<const Eigen::VectorXd> &readings,
    const SensorConfig &sensor_config, const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    Eigen::Ref<Eigen::VectorXd> dipole_commands, const Eigen::Vector3d *gyro_torque) {
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const Eigen::Vector3d nan_3 = Eigen::Vector3d::Constant(nan_val);

  const auto [ok_mag, b_body] = read_first_sensor_body(1, readings, sensor_config);
  if (!ok_mag) {
    dipole_commands.setZero();
    return nan_3;
  }
  const double b_sq = b_body.dot(b_body);
  if (b_sq <= 1e-18) {
    dipole_commands.setZero();
    return nan_3;
  }

  const auto [e_q, w_e] = magnetic_attitude_error(q, omega, q_goal, w_goal);
  // Sliding surface s = J w_e + Lambda_q e_q.
  const Eigen::Vector3d surface = inertia * w_e + lambda_q * e_q;
  // Vector part of the error quaternion rate, 0.5 (e_0 I + [e_q x]) w_e.
  const double e_0 = std::sqrt(std::max(0.0, 1.0 - e_q.dot(e_q)));
  const Eigen::Vector3d e_q_dot = 0.5 * (e_0 * w_e + e_q.cross(w_e));
  Eigen::Vector3d tau_des = inertia * omega.cross(w_e) - lambda_q * e_q_dot - lambda_s * surface;
  if (gyro_torque != nullptr) {
    tau_des += *gyro_torque;
  }
  const Eigen::Vector3d dipole_body = b_body.cross(tau_des) / b_sq;
  allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
  return tau_des;
}

Wisniewski::Wisniewski(const Eigen::Matrix3d &lambda_s, const Eigen::Matrix3d &lambda_q,
                       bool gyro_compensation)
    : lambda_s_(to_gain_matrix(lambda_s, "lambda_s")),
      lambda_q_(to_gain_matrix(lambda_q, "lambda_q")), gyro_compensation_(gyro_compensation) {}

Wisniewski::Wisniewski(const Eigen::Vector3d &lambda_s, const Eigen::Vector3d &lambda_q,
                       bool gyro_compensation)
    : lambda_s_(to_gain_matrix(lambda_s, "lambda_s")),
      lambda_q_(to_gain_matrix(lambda_q, "lambda_q")), gyro_compensation_(gyro_compensation) {}

Wisniewski::Wisniewski(double lambda_s, double lambda_q, bool gyro_compensation)
    : lambda_s_(to_gain_matrix(lambda_s, "lambda_s")),
      lambda_q_(to_gain_matrix(lambda_q, "lambda_q")), gyro_compensation_(gyro_compensation) {}

void Wisniewski::validate_sensors(const std::vector<std::string> &sensor_types) const {
  const bool has_mag =
      std::find(sensor_types.begin(), sensor_types.end(), "Magnetometer") != sensor_types.end();
  if (!has_mag) {
    throw std::invalid_argument(
        "Wisniewski controller requires a Magnetometer onboard the satellite");
  }
}

Eigen::VectorXd Wisniewski::to_params() const {
  return Eigen::Vector2d(0.0, static_cast<double>(gyro_compensation_));
}

} // namespace omni::hardware::controllers
