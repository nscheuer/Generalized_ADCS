#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_LOVERA_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_LOVERA_HPP

#include "controller.hpp"

#include <Eigen/Core>
#include <string>
#include <vector>

namespace omni::hardware::controllers {

Eigen::Vector3d lovera_step(const Eigen::Vector4d &q, const Eigen::Vector3d &omega,
                            const Eigen::Vector4d &q_goal, const Eigen::Vector3d &w_goal,
                            const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd, double epsilon,
                            const Eigen::Ref<const Eigen::VectorXd> &readings,
                            const SensorConfig &sensor_config,
                            const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
                            const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
                            Eigen::Ref<Eigen::VectorXd> dipole_commands,
                            const Eigen::Vector3d *gyro_torque = nullptr);

class Lovera final : public Controller {
public:
  Lovera(const Eigen::Matrix3d &kp, const Eigen::Matrix3d &kd, double epsilon = 1.0,
         bool gyro_compensation = false);
  Lovera(const Eigen::Vector3d &kp, const Eigen::Vector3d &kd, double epsilon = 1.0,
         bool gyro_compensation = false);
  Lovera(double kp, double kd, double epsilon = 1.0, bool gyro_compensation = false);

  int kind() const override { return CTRL_LOVERA; }
  void
  validate_sensors(const std::vector<std::string> &sensor_types) const override;
  Eigen::VectorXd to_params() const override;

  const Eigen::Matrix3d &kp() const { return kp_; }
  const Eigen::Matrix3d &kd() const { return kd_; }
  double epsilon() const { return epsilon_; }

  bool gyro_compensation() const { return gyro_compensation_; }

private:
  Eigen::Matrix3d kp_;
  Eigen::Matrix3d kd_;
  double epsilon_;
  bool gyro_compensation_;
};

} // namespace omni::hardware::controllers

#endif
