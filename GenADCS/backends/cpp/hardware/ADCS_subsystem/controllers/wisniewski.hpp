#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_WISNIEWSKI_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_WISNIEWSKI_HPP

#include "controller.hpp"

#include <Eigen/Core>
#include <string>
#include <vector>

namespace omni::hardware::controllers {

Eigen::Vector3d wisniewski_step(
    const Eigen::Vector4d &q, const Eigen::Vector3d &omega,
    const Eigen::Vector4d &q_goal, const Eigen::Vector3d &w_goal,
    const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd,
    const Eigen::Ref<const Eigen::VectorXd> &readings,
    const SensorConfig &sensor_config,
    const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    Eigen::Ref<Eigen::VectorXd> dipole_commands);

class Wisniewski final : public Controller {
public:
  Wisniewski(const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd);
  Wisniewski(const Eigen::Vector3d &kp, const Eigen::Vector3d &kd);
  Wisniewski(double kp, double kd);

  int kind() const override { return CTRL_WISNIEWSKI; }
  void
  validate_sensors(const std::vector<std::string> &sensor_types) const override;
  Eigen::VectorXd to_params() const override;

  const Eigen::Matrix3d &kp() const { return kp_; }
  const Eigen::Matrix3d &kd() const { return kd_; }

private:
  Eigen::Matrix3d kp_;
  Eigen::Matrix3d kd_;
};

} // namespace omni::hardware::controllers

#endif
