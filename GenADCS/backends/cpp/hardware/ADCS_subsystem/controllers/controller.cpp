#include "controller.hpp"

#include "helpers/math/rotations/rotation_types.hpp"

#include <cmath>

namespace omni::hardware::controllers {

std::pair<Eigen::Vector3d, Eigen::Vector3d>
magnetic_attitude_error(const Eigen::Vector4d &q,
                        const Eigen::Vector3d &omega,
                        const Eigen::Vector4d &q_goal,
                        const Eigen::Vector3d &w_goal) {
  Eigen::Vector3d e_q;
  if (q_goal.array().isNaN().any()) {
    e_q.setZero();
  } else {
    Eigen::Vector4d q_err =
        omni::rotations::multiply(q, omni::rotations::conjugate(q_goal));
    if (q_err[0] < 0.0) {
      q_err = -q_err;
    }
    e_q = -q_err.tail<3>();
    if (q_err[0] == 0.0)
      e_q = half_turn_axis(e_q);
  }

  Eigen::Vector3d w_e;
  if (w_goal.array().isNaN().any()) {
    w_e = omega;
  } else {
    w_e = omega - w_goal;
  }
  return {e_q, w_e};
}

std::pair<bool, Eigen::Vector3d>
read_first_sensor_body(int target_code,
                       const Eigen::Ref<const Eigen::VectorXd> &readings,
                       const SensorConfig &sensor_config) {
  for (const auto &entry : sensor_config) {
    if (entry.code == target_code && entry.enabled &&
        entry.offset >= 0 && entry.offset + 3 <= readings.size()) {
      const Eigen::Vector3d raw = readings.segment<3>(entry.offset);
      if (raw.allFinite()) {
        const Eigen::Matrix3d dcm =
            omni::rotations::quaternion_to_dcm(entry.orientation);
        return {true, dcm.transpose() * raw};
      }
    }
  }
  return {false, Eigen::Vector3d::Zero()};
}

void allocate_dipoles(const Eigen::Vector3d &dipole_body,
                      const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
                      const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
                      Eigen::Ref<Eigen::VectorXd> dipole_commands) {
  for (Eigen::Index i = 0; i < dipole_commands.size(); ++i) {
    double cmd = mtq_pinv(i, 0) * dipole_body[0] +
                 mtq_pinv(i, 1) * dipole_body[1] +
                 mtq_pinv(i, 2) * dipole_body[2];
    const double limit = mtq_max_dipole[i];
    if (cmd > limit) {
      cmd = limit;
    } else if (cmd < -limit) {
      cmd = -limit;
    }
    dipole_commands[i] = cmd;
  }
}

} // namespace omni::hardware::controllers
