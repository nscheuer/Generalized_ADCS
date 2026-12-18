#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_WISNIEWSKI_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_WISNIEWSKI_HPP

#include "controller.hpp"

#include <Eigen/Core>
#include <string>
#include <vector>

namespace omni::hardware::controllers {

// Wisniewski (1998) sliding-mode law of GenADCS 0.2.2: s = J w_e + Lq e_q,
// tau = J (w x w_e) - Lq de_q/dt - Ls s, m = (B x tau) / |B|^2.
Eigen::Vector3d wisniewski_step(
    const Eigen::Vector4d &q, const Eigen::Vector3d &omega, const Eigen::Vector4d &q_goal,
    const Eigen::Vector3d &w_goal, const Eigen::Matrix3d &lambda_s, const Eigen::Matrix3d &lambda_q,
    const Eigen::Matrix3d &inertia, const Eigen::Ref<const Eigen::VectorXd> &readings,
    const SensorConfig &sensor_config, const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    Eigen::Ref<Eigen::VectorXd> dipole_commands, const Eigen::Vector3d *gyro_torque = nullptr);

class Wisniewski final : public Controller {
public:
  Wisniewski(const Eigen::Matrix3d &lambda_s, const Eigen::Matrix3d &lambda_q,
             bool gyro_compensation = false);
  Wisniewski(const Eigen::Vector3d &lambda_s, const Eigen::Vector3d &lambda_q,
             bool gyro_compensation = false);
  Wisniewski(double lambda_s, double lambda_q, bool gyro_compensation = false);

  int kind() const override { return CTRL_WISNIEWSKI; }
  void validate_sensors(const std::vector<std::string> &sensor_types) const override;
  Eigen::VectorXd to_params() const override;

  const Eigen::Matrix3d &lambda_s() const { return lambda_s_; }
  const Eigen::Matrix3d &lambda_q() const { return lambda_q_; }

  bool gyro_compensation() const { return gyro_compensation_; }

private:
  Eigen::Matrix3d lambda_s_;
  Eigen::Matrix3d lambda_q_;
  bool gyro_compensation_;
};

} // namespace omni::hardware::controllers

#endif
