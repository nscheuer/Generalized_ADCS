#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_WISNIEWSKI_PD_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_WISNIEWSKI_PD_HPP

#include "controller.hpp"

#include <Eigen/Core>
#include <string>
#include <vector>

namespace omni::hardware::controllers {

Eigen::Vector3d wisniewski_pd_step(const Eigen::Vector4d &q, const Eigen::Vector3d &omega,
                                   const Eigen::Vector4d &q_goal, const Eigen::Vector3d &w_goal,
                                   const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd,
                                   const Eigen::Ref<const Eigen::VectorXd> &readings,
                                   const SensorConfig &sensor_config,
                                   const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
                                   const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
                                   Eigen::Ref<Eigen::VectorXd> dipole_commands,
                                   const Eigen::Vector3d *gyro_torque = nullptr);

class WisniewskiPD final : public Controller {
public:
  WisniewskiPD(const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd,
               bool gyro_compensation = false);
  WisniewskiPD(const Eigen::Vector3d &kp, const Eigen::Vector3d &kd,
               bool gyro_compensation = false);
  WisniewskiPD(double kp, double kd, bool gyro_compensation = false);

  int kind() const override { return CTRL_WISNIEWSKI_PD; }
  void validate_sensors(const std::vector<std::string> &sensor_types) const override;
  Eigen::VectorXd to_params() const override;

  const Eigen::Matrix3d &kp() const { return kp_; }
  const Eigen::Matrix3d &kd() const { return kd_; }

  bool gyro_compensation() const { return gyro_compensation_; }

private:
  Eigen::Matrix3d kp_;
  Eigen::Matrix3d kd_;
  bool gyro_compensation_;
};

} // namespace omni::hardware::controllers

#endif
