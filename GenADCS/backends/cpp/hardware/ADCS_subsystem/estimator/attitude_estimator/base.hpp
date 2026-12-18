#pragma once
#include "../../runtime_codes.hpp"
#include "process_model.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <optional>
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
/// Measurement handling belongs to the estimator, independent of the sensor.
struct SaturationSettings {
  std::string name = "discard";
  int code = SATURATION_DISCARD;
  std::optional<double> inflation;

  SaturationSettings() = default;
  SaturationSettings(const std::string &policy, std::optional<double> factor)
      : name(policy), inflation(factor) {
    if (policy == "as_reported")
      code = SATURATION_AS_REPORTED;
    else if (policy == "censored")
      code = SATURATION_CENSORED;
    else if (policy == "inflate")
      code = SATURATION_INFLATE;
    else if (policy != "discard")
      throw std::invalid_argument(
          "saturation_policy must be one of ('as_reported', 'discard', 'censored', 'inflate')");
    if (policy == "inflate") {
      if (!factor || !std::isfinite(*factor) || *factor <= 1.0)
        throw std::invalid_argument(
            "saturation_inflation must be finite and greater than 1 for inflate");
    } else if (factor) {
      throw std::invalid_argument("saturation_inflation requires saturation_policy='inflate'");
    }
  }
};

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
  SaturationSettings saturation;

protected:
  AttitudeEstimator(Eigen::Vector4d quaternion, Eigen::Vector3d rate,
                    Eigen::MatrixXd covariance,
                    Eigen::Matrix3d acceleration_psd,
                    std::set<std::string> record,
                    bool allow_variable_covariance,
                    PropagationOptions options = {});
};
} // namespace omni::hardware::estimator
