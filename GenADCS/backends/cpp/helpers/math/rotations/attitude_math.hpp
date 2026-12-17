// Scalar-first Hamilton quaternions. Attitude maps GCRF to body.
// See docs/source/CONVENTIONS.md for composition and frame direction.
#pragma once

#include "../vector.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <cmath>

namespace omni::math {

/// Eigen quaternion from [w, x, y, z], without normalizing.
inline Eigen::Quaterniond quat(const Eigen::Vector4d &q) {
  return Eigen::Quaterniond(q[0], q[1], q[2], q[3]);
}

/// Normalized quaternion as [w, x, y, z].
inline Eigen::Vector4d vec(Eigen::Quaterniond q) {
  q.normalize();
  return {q.w(), q.x(), q.y(), q.z()};
}

/// Unit quaternion of the rotation vector @p v (rad).
inline Eigen::Quaterniond expmap(const Eigen::Vector3d &v) {
  const double angle = v.norm();
  if (angle == 0.0) {
    return Eigen::Quaterniond(1.0, 0.0, 0.0, 0.0);
  }
  if (angle < 1e-12) {
    return Eigen::Quaterniond(1.0, 0.5 * v.x(), 0.5 * v.y(), 0.5 * v.z())
        .normalized();
  }
  const double half = 0.5 * angle;
  const double scale = std::sin(half) / angle;
  return Eigen::Quaterniond(std::cos(half), v.x() * scale, v.y() * scale,
                            v.z() * scale);
}

/// Rotation vector (rad, at most pi long) of @p q.
inline Eigen::Vector3d logmap(Eigen::Quaterniond q) {
  q.normalize();
  if (q.w() < 0.0) {
    q.coeffs() *= -1.0;
  }
  const double n = q.vec().norm();
  if (n == 0.0) {
    return Eigen::Vector3d::Zero();
  }
  if (n < 1e-12) {
    return 2.0 * q.vec();
  }
  return (2.0 * std::atan2(n, q.w()) / n) * q.vec();
}

/// SO(3) left Jacobian J_l(v) = I + a [v x] + b [v x]^2 with
/// a = (1 - cos t) / t^2, b = (t - sin t) / t^3 and t = |v|. Below 1e-5 rad
/// the series is used: its error is under 1e-22, while 1 - cos t would keep
/// only about six correct digits.
///
/// Covariance reset of the attitude filters: with q_true = Exp(e) q_hat and
/// the estimate moved by Exp(delta), the error about the new estimate is
/// J_l(delta) (e - delta) to first order in (e - delta), for any size of delta.
inline Eigen::Matrix3d so3_left_jacobian(const Eigen::Vector3d &v) {
  const double angle = v.norm();
  const Eigen::Matrix3d k = skew(v);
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

} // namespace omni::math
