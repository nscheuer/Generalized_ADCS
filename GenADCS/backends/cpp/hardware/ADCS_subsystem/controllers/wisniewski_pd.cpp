#include "wisniewski_pd.hpp"

#include "feedback/feedback.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace omni::hardware::controllers {

Eigen::Vector3d wisniewski_pd_step(const Eigen::Vector4d &q, const Eigen::Vector3d &omega,
                                   const Eigen::Vector4d &q_goal, const Eigen::Vector3d &w_goal,
                                   const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd,
                                   const Eigen::Ref<const Eigen::VectorXd> &readings,
                                   const SensorConfig &sensor_config,
                                   const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
                                   const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
                                   Eigen::Ref<Eigen::VectorXd> dipole_commands,
                                   const Eigen::Vector3d *gyro_torque) {
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  const Eigen::Vector3d nan_3 = Eigen::Vector3d::Constant(nan_val);

  const auto [ok_mag, b_body] = read_first_sensor_body(1, readings, sensor_config);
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
  Eigen::Vector3d feedback = -(kp * e_q) - (kd * w_e);
  if (gyro_torque != nullptr) {
    feedback += *gyro_torque / b_norm;
  }
  const Eigen::Vector3d dipole_body = b_hat.cross(feedback);
  allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
  // The unit-field cross product takes A m². Report the full request in N m.
  return b_norm * feedback;
}

WisniewskiPD::WisniewskiPD(const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd,
                           bool gyro_compensation)
    : kp_(to_gain_matrix(kp, "kp")), kd_(to_gain_matrix(kd, "kd")),
      gyro_compensation_(gyro_compensation) {}

WisniewskiPD::WisniewskiPD(const Eigen::Vector3d &kp, const Eigen::Vector3d &kd,
                           bool gyro_compensation)
    : kp_(to_gain_matrix(kp, "kp")), kd_(to_gain_matrix(kd, "kd")),
      gyro_compensation_(gyro_compensation) {}

WisniewskiPD::WisniewskiPD(double kp, double kd, bool gyro_compensation)
    : kp_(to_gain_matrix(kp, "kp")), kd_(to_gain_matrix(kd, "kd")),
      gyro_compensation_(gyro_compensation) {}

void WisniewskiPD::validate_sensors(const std::vector<std::string> &sensor_types) const {
  const bool has_mag =
      std::find(sensor_types.begin(), sensor_types.end(), "Magnetometer") != sensor_types.end();
  if (!has_mag) {
    throw std::invalid_argument(
        "WisniewskiPD controller requires a Magnetometer onboard the satellite");
  }
}

Eigen::VectorXd WisniewskiPD::to_params() const {
  return Eigen::Vector2d(0.0, static_cast<double>(gyro_compensation_));
}

} // namespace omni::hardware::controllers
