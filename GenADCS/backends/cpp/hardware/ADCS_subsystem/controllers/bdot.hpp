#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_BDOT_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_BDOT_HPP

#include "controller.hpp"

#include <Eigen/Core>
#include <string>
#include <vector>

namespace omni::hardware::controllers {

// Mutable views of the controller workspace, reset together on a switch.
struct BDotMemory {
  static constexpr int width = 4;
  Eigen::Ref<Eigen::Vector3d> previous_field;
  double &initialised;

  explicit BDotMemory(Eigen::Ref<Eigen::VectorXd> work)
      : previous_field(work.head<3>()), initialised(work[3]) {}
};

void bdot_step(double gain, double dt_ctrl,
               const Eigen::Ref<const Eigen::VectorXd> &readings,
               const SensorConfig &sensor_config,
               const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
               const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
               Eigen::Ref<Eigen::VectorXd> ctrl_work,
               Eigen::Ref<Eigen::VectorXd> dipole_commands);

class BDot final : public Controller {
public:
  explicit BDot(double gain);

  int kind() const override { return CTRL_BDOT; }
  void
  validate_sensors(const std::vector<std::string> &sensor_types) const override;
  Eigen::VectorXd to_params() const override;

  double gain() const { return gain_; }

private:
  double gain_;
};

} // namespace omni::hardware::controllers

#endif
