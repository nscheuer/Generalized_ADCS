#include "quaternionpd.hpp"
#include "../controller.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <stdexcept>

namespace omni::hardware::controllers {

namespace {

Eigen::Vector4d conjugate_quaternion(const Eigen::Vector4d &q) {
  return Eigen::Vector4d(q[0], -q[1], -q[2], -q[3]);
}

Eigen::Vector4d multiply_quaternions(const Eigen::Vector4d &p,
                                     const Eigen::Vector4d &q) {
  Eigen::Vector4d result;
  result[0] = p[0] * q[0] - p.tail<3>().dot(q.tail<3>());
  result[1] = p[0] * q[1] + q[0] * p[1] + p[2] * q[3] - p[3] * q[2];
  result[2] = p[0] * q[2] + q[0] * p[2] + p[3] * q[1] - p[1] * q[3];
  result[3] = p[0] * q[3] + q[0] * p[3] + p[1] * q[2] - p[2] * q[1];
  return result;
}

} // namespace

Eigen::Vector3d quaternion_pd_step(
    const Eigen::Vector4d &q, const Eigen::Vector3d &omega,
    const Eigen::Vector4d &q_d, const Eigen::Vector3d &omega_d,
    const Eigen::Vector3d &ff_torque,
    const Eigen::Ref<const Eigen::VectorXd> &wheel_momenta,
    const Eigen::Matrix3d &total_inertia,
    const Eigen::Ref<const Eigen::MatrixXd> &wheel_axes,
    const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd) {
  Eigen::Vector4d q_err = multiply_quaternions(q_d, conjugate_quaternion(q));
  const double norm = q_err.norm();
  if (norm == 0.0 || !std::isfinite(norm)) {
    throw std::invalid_argument("quaternion must be finite and nonzero");
  }
  q_err /= norm;
  if (q_err[0] < 0.0) {
    q_err = -q_err;
  }
  Eigen::Vector3d q_e = q_err.tail<3>();
  if (q_err[0] == 0.0)
    q_e = half_turn_axis(q_e);
  const Eigen::Vector3d omega_e = omega - omega_d;

  Eigen::Vector3d angular_momentum = total_inertia * omega;
  for (Eigen::Index w = 0; w < wheel_axes.rows(); ++w) {
    angular_momentum += wheel_axes.row(w).transpose() * wheel_momenta[w];
  }

  return -(kp * q_e) - (kd * omega_e) + omega.cross(angular_momentum) +
         ff_torque;
}

QuaternionPD::QuaternionPD(double kp, double kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

QuaternionPD::QuaternionPD(double kp, const Eigen::Vector3d &kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

QuaternionPD::QuaternionPD(double kp, const Eigen::Matrix3d &kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

QuaternionPD::QuaternionPD(const Eigen::Vector3d &kp, double kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

QuaternionPD::QuaternionPD(const Eigen::Vector3d &kp, const Eigen::Vector3d &kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

QuaternionPD::QuaternionPD(const Eigen::Vector3d &kp, const Eigen::Matrix3d &kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

QuaternionPD::QuaternionPD(const Eigen::Matrix3d &kp, double kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

QuaternionPD::QuaternionPD(const Eigen::Matrix3d &kp, const Eigen::Vector3d &kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

QuaternionPD::QuaternionPD(const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd)
    : kp_(to_gain_matrix(kp, "kp", true)),
      kd_(to_gain_matrix(kd, "kd", false)) {}

} // namespace omni::hardware::controllers
