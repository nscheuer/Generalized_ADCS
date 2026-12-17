#pragma once

#include <Eigen/Dense>

#include <map>
#include <string>

namespace omni::hardware::estimator::detail {

// Non-owning view of a single run's requested fields, null if not requested.
// Rebind before using a different output map or after erasing any of its
// estimator fields.
struct UKFDiagnostics {
  using Rows = std::map<std::string, Eigen::MatrixXd>;
  using Field = Rows::value_type;
  Field *innovation, *innovation_covariance, *nis, *residual, *gain;
  Field *attitude, *rate, *covariance, *attitude_covariance, *rate_covariance;
  Field *nees;

  explicit UKFDiagnostics(Rows &output);
};

} // namespace omni::hardware::estimator::detail
