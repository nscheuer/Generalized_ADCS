#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_MAGSPIN_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_MAGSPIN_HPP

#include "controller.hpp"

#include <Eigen/Core>
#include <optional>
#include <string>
#include <vector>

namespace omni::hardware::controllers {

Eigen::Vector3d magspin_step(const Eigen::Vector4d &q, const Eigen::Vector3d &omega,
                             const Eigen::Vector4d &q_goal, const Eigen::Matrix3d &inertia,
                             const Eigen::Vector3d &axis, double target_momentum, double tol_ss,
                             double tol_p, double k, double max_dipole,
                             const Eigen::Ref<const Eigen::VectorXd> &readings,
                             const SensorConfig &sensor_config,
                             const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
                             const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
                             Eigen::Ref<Eigen::VectorXd> dipole_commands,
                             const Eigen::Vector3d &goal_axis = Eigen::Vector3d::UnitZ());

class MagSpin final : public Controller {
public:
  explicit MagSpin(const Eigen::Vector3d &axis = Eigen::Vector3d(0.0, 0.0, 1.0),
                   double target_momentum = 7e-4, double tol_ss = 0.26,
                   double tol_p = 0.15, double k = 1e5,
                   std::optional<double> max_dipole = std::nullopt);

  int kind() const override { return CTRL_MAGSPIN; }
  void
  validate_sensors(const std::vector<std::string> &sensor_types) const override;
  Eigen::VectorXd to_params() const override;

  const Eigen::Vector3d &axis() const { return axis_unit_; }
  double target_momentum() const { return target_momentum_; }
  double tol_ss() const { return tol_ss_; }
  double tol_p() const { return tol_p_; }
  double k() const { return k_; }
  std::optional<double> max_dipole() const { return max_dipole_; }

private:
  Eigen::Vector3d axis_unit_;
  double target_momentum_;
  double tol_ss_;
  double tol_p_;
  double k_;
  std::optional<double> max_dipole_;
};

} // namespace omni::hardware::controllers

#endif
