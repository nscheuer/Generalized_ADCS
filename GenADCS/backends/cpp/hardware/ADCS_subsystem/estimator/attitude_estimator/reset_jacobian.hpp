#pragma once

#include <Eigen/Dense>
#include <cmath>

namespace omni::hardware::estimator::detail {

/// SO(3) left Jacobian J_l(v) = I + a [v x] + b [v x]^2 with
/// a = (1 - cos t) / t^2, b = (t - sin t) / t^3 and t = |v|.
///
/// Covariance reset of the unscented filters: with q_true = Exp(e) q_hat and
/// the estimate moved by Exp(delta), the error about the new estimate is
/// J_l(delta) (e - delta) to first order in (e - delta), for any size of delta.
inline Eigen::Matrix3d so3_left_jacobian(const Eigen::Vector3d &v) {
  const double angle = v.norm();
  Eigen::Matrix3d k;
  k << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  double a = 0.0;
  double b = 0.0;
  if (angle < 1e-5) {
    a = 0.5 - angle * angle / 24.0;
    b = 1.0 / 6.0 - angle * angle / 120.0;
  } else {
    a = (1.0 - std::cos(angle)) / (angle * angle);
    b = (angle - std::sin(angle)) / (angle * angle * angle);
  }
  return Eigen::Matrix3d::Identity() + a * k + b * (k * k);
}

} // namespace omni::hardware::estimator::detail
