#pragma once

#include "attitude_batched_ukf.hpp"

namespace omni::hardware::estimator::detail {

// Non-owning view of a single run's requested fields. Rebind before using
// a different output map or after erasing any of its estimator fields.
struct BatchedUKFDiagnostics {
  using Rows = std::map<std::string, Eigen::MatrixXd>;
  using Field = Rows::value_type;
  Field *innovation, *innovation_covariance, *nis, *residual, *gain;
  Field *attitude, *rate, *covariance, *attitude_covariance, *rate_covariance;
  Field *nees;

  explicit BatchedUKFDiagnostics(Rows &output);

  void update_sample(State &current, const Eigen::Matrix3d &acceleration_psd,
                     double dt, const Eigen::VectorXd &truth,
                     const Eigen::VectorXd &readings,
                     const std::vector<Sensor> &sensors, Eigen::Index row,
                     double alpha, double beta, double kappa,
                     const ProcessModel *model = nullptr,
                     const ProcessInputs *inputs = nullptr) const;
};

} // namespace omni::hardware::estimator::detail
