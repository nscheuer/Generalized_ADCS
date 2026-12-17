#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_DESATURATION_HOGANSCHAUBDESATURATION_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_DESATURATION_HOGANSCHAUBDESATURATION_HPP

#include "../controller.hpp"
#include "desaturation.hpp"

#include <Eigen/Core>

// Hogan & Schaub continuous momentum management, JGCD 38(10) 1865-1871, 2015,
// doi:10.2514/1.G000812. Targets are per wheel: u_0 = k (h - h*).

namespace omni::hardware::controllers {

Eigen::VectorXd hogan_schaub_u0(
    const Eigen::Ref<const Eigen::VectorXd> &wheel_momenta, double gain,
    const Eigen::Ref<const Eigen::VectorXd> &target_momenta);

void hogan_schaub_mtq_dump(
    const Eigen::Ref<const Eigen::VectorXd> &wheel_momenta,
    const Eigen::Ref<const Eigen::MatrixXd> &wheel_axes, double mtq_gain,
    const Eigen::Ref<const Eigen::VectorXd> &target_momenta,
    const Eigen::Ref<const Eigen::VectorXd> &readings,
    const SensorConfig &sensor_config,
    const Eigen::Ref<const Eigen::MatrixXd> &mtq_pinv,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    Eigen::Ref<Eigen::VectorXd> dipole_commands);

// Dump wheel momentum with the capacity an LP or QP allocation left over.
// Adds equal and opposite wheel and magnetorquer torques to the commands, with
// one factor in [0, 1] that keeps every actuator within its limit. One or two
// wheels generally cannot cancel the magnetic torque and leave a net torque.
void add_leftover_mtq_dump(Eigen::Ref<Eigen::VectorXd> wheel_commands,
                           Eigen::Ref<Eigen::VectorXd> dipole_commands,
                           const Eigen::Ref<const Eigen::VectorXd> &wheel_momenta,
                           const Eigen::Ref<const Eigen::MatrixXd> &wheel_axes,
                           const Eigen::Ref<const Eigen::MatrixXd> &a_pinv, double mtq_gain,
                           const Eigen::Ref<const Eigen::VectorXd> &target_momenta,
                           const Eigen::Vector3d &b_body,
                           const Eigen::Ref<const Eigen::MatrixXd> &mtq_axes,
                           const Eigen::Ref<const Eigen::VectorXd> &wheel_max_torque,
                           const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole);

class HoganSchaubManagement final : public Desaturation {
public:
  // Scalar target, broadcast to every wheel.
  explicit HoganSchaubManagement(double gain, double target_momentum = 0.0,
                                 double mtq_gain = 0.0);
  // One target per reaction wheel.
  HoganSchaubManagement(double gain, const Eigen::VectorXd &target_momenta,
                        double mtq_gain = 0.0);

  int kind() const override { return DESAT_HOGAN_SCHAUB; }
  // [gain, target, mtq_gain]; the target slot is NaN for per-wheel targets.
  Eigen::VectorXd to_params() const override;
  // Throws std::invalid_argument when a per-wheel target has the wrong length.
  Eigen::VectorXd target_vector(Eigen::Index n_wheels) const override;

  double gain() const { return gain_; }
  // Scalar target (NaN for per-wheel targets).
  double target_momentum() const { return target_momentum_; }
  bool per_wheel() const { return per_wheel_; }
  const Eigen::VectorXd &target_momenta() const { return target_momenta_; }
  double mtq_gain() const { return mtq_gain_; }

private:
  void validate() const;

  double gain_;
  double target_momentum_;
  Eigen::VectorXd target_momenta_;
  bool per_wheel_ = false;
  double mtq_gain_;
};

} // namespace omni::hardware::controllers

#endif
