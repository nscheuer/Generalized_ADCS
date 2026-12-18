#pragma once
#include "process_model.hpp"
#include <Eigen/Dense>
#include <set>
#include <stdexcept>
#include <string>

namespace omni::hardware::estimator {
using Vector6 = Eigen::Matrix<double, 6, 1>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
using Vector7 = Eigen::Matrix<double, 7, 1>;
using Matrix7 = Eigen::Matrix<double, 7, 7>;
// A terminal numerical fault can trigger an explicit mission recovery.
// Configuration errors still propagate to the caller.
struct EstimatorFailure : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

struct State {
  Eigen::Vector4d quaternion;
  Eigen::Vector3d rate;
  Eigen::MatrixXd covariance;
};
/// Reject a zero quaternion passed to a filter step function, as Python's
/// quaternion normalization does.
inline void require_nonzero_quaternion(const Eigen::Vector4d &q) {
  if (q.norm() == 0.0) {
    throw std::invalid_argument("quaternion must have nonzero norm");
  }
}
class AttitudeEstimator {
public:
  AttitudeEstimator(Eigen::Vector4d quaternion, Eigen::Vector3d rate,
                    Eigen::MatrixXd covariance,
                    Eigen::Matrix3d acceleration_psd,
                    std::set<std::string> record = {},
                    PropagationOptions options = {});
  virtual ~AttitudeEstimator() = default;
  State prepare() const;
  const Eigen::Vector4d quaternion;
  const Eigen::Vector3d rate;
  const Eigen::MatrixXd covariance;
  const Eigen::Matrix3d acceleration_psd;
  const std::set<std::string> record;
  /// Mean propagation of the plain filters (default: rigid-body dynamics).
  const PropagationOptions options;

protected:
  AttitudeEstimator(Eigen::Vector4d quaternion, Eigen::Vector3d rate,
                    Eigen::MatrixXd covariance,
                    Eigen::Matrix3d acceleration_psd,
                    std::set<std::string> record,
                    bool allow_variable_covariance,
                    PropagationOptions options = {});
};
} // namespace omni::hardware::estimator
