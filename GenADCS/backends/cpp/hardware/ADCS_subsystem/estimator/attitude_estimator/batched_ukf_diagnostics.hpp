#pragma once

#include "attitude_batched_ukf.hpp"
#include "ukf_diagnostics.hpp"

namespace omni::hardware::estimator::detail {

struct BatchedUKFDiagnostics : UKFDiagnostics {
  using UKFDiagnostics::UKFDiagnostics;

  void update_sample(State &current, const Eigen::Matrix3d &acceleration_psd,
                     double dt, const Eigen::VectorXd &truth,
                     const Eigen::VectorXd &readings,
                     const std::vector<Sensor> &sensors, Eigen::Index row,
                     double alpha, double beta, double kappa,
                     const ProcessModel *model = nullptr,
                     const ProcessInputs *inputs = nullptr) const;
};

} // namespace omni::hardware::estimator::detail
