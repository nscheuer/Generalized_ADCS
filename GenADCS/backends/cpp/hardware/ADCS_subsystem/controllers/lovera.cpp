#include "lovera.hpp"

#include "feedback/feedback.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni::hardware::controllers {

Eigen::Vector3d
lovera_step(const Eigen::Vector4d &q, const Eigen::Vector3d &omega, const Eigen::Vector4d &q_goal,
            const Eigen::Vector3d &w_goal, const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd,
            double epsilon, const Eigen::Ref<const Eigen::VectorXd> &readings,
            const SensorConfig &sensor_config, const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
            const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
            Eigen::Ref<Eigen::VectorXd> dipole_commands, const Eigen::Vector3d *gyro_torque) {
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const Eigen::Vector3d nan_3 = Eigen::Vector3d::Constant(nan_val);

  const auto [ok_mag, b_body] =
      read_first_sensor_body(1, readings, sensor_config);
  if (!ok_mag) {
    dipole_commands.setZero();
    return nan_3;
  }
  const double b_sq = b_body.squaredNorm();
  if (b_sq <= 1e-18) {
    dipole_commands.setZero();
    return nan_3;
  }

  const auto [e_q, w_e] = magnetic_attitude_error(q, omega, q_goal, w_goal);
  Eigen::Vector3d tau_des = -(epsilon * epsilon) * (kp * e_q) - epsilon * (kd * w_e);
  if (gyro_torque != nullptr) {
    tau_des += *gyro_torque;
  }
  const Eigen::Vector3d dipole_body = b_body.cross(tau_des) / b_sq;
  allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
  return tau_des;
}

Lovera::Lovera(const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd, double epsilon,
               bool gyro_compensation)
    : kp_(to_gain_matrix(kp, "kp", true)), kd_(to_gain_matrix(kd, "kd", false)), epsilon_(epsilon),
      gyro_compensation_(gyro_compensation) {
  if (!std::isfinite(epsilon_) || epsilon_ <= 0.0) {
    throw std::invalid_argument("Lovera epsilon must be finite and positive");
  }
}

Lovera::Lovera(const Eigen::Vector3d &kp, const Eigen::Vector3d &kd, double epsilon,
               bool gyro_compensation)
    : kp_(to_gain_matrix(kp, "kp", true)), kd_(to_gain_matrix(kd, "kd", false)), epsilon_(epsilon),
      gyro_compensation_(gyro_compensation) {
  if (!std::isfinite(epsilon_) || epsilon_ <= 0.0) {
    throw std::invalid_argument("Lovera epsilon must be finite and positive");
  }
}

Lovera::Lovera(double kp, double kd, double epsilon, bool gyro_compensation)
    : kp_(to_gain_matrix(kp, "kp", true)), kd_(to_gain_matrix(kd, "kd", false)), epsilon_(epsilon),
      gyro_compensation_(gyro_compensation) {
  if (!std::isfinite(epsilon_) || epsilon_ <= 0.0) {
    throw std::invalid_argument("Lovera epsilon must be finite and positive");
  }
}

void Lovera::validate_sensors(
    const std::vector<std::string> &sensor_types) const {
  const bool has_mag =
      std::find(sensor_types.begin(), sensor_types.end(), "Magnetometer") !=
      sensor_types.end();
  if (!has_mag) {
    throw std::invalid_argument(
        "Lovera controller requires a Magnetometer onboard the satellite");
  }
}

Eigen::VectorXd Lovera::to_params() const {
  Eigen::VectorXd p(2);
  p[0] = epsilon_;
  p[1] = gyro_compensation_;
  return p;
}

} // namespace omni::hardware::controllers
