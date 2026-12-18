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

/// Inverse of so3_left_jacobian: I - [v x] / 2 + c [v x]^2 with
/// c = 1 / t^2 - (1 + cos t) / (2 t sin t) and t = |v|. It is the derivative
/// of Log under a left perturbation: Log(Exp(d) Exp(v)) = v + J_l(v)^-1 d to
/// first order; the right form is J_r(v)^-1 = J_l(-v)^-1. Below 1e-2 rad the
/// series 1/12 + t^2/720 + t^4/30240 is used (next term under 1e-18), where
/// the closed form cancels. Finite up to pi, as far as Log goes.
inline Eigen::Matrix3d so3_left_jacobian_inverse(const Eigen::Vector3d &v) {
  const double angle = v.norm();
  const Eigen::Matrix3d k = skew(v);
  double c = 0.0;
  if (angle < 1e-2) {
    const double square = angle * angle;
    c = 1.0 / 12.0 + square / 720.0 + square * square / 30240.0;
  } else {
    c = 1.0 / (angle * angle) - (1.0 + std::cos(angle)) / (2.0 * angle * std::sin(angle));
  }
  return Eigen::Matrix3d::Identity() - 0.5 * k + c * (k * k);
}

/// Left rotation vector of a change in the four raw components of q: the 3x4
/// matrix 2 [-v | w I + [v x]] / |q| of the unit quaternion (w, v) = q / |q|.
/// A change dq normalises to Exp(e) q / |q| with e this matrix times dq, to
/// first order. It annihilates q, so it includes the normalisation.
inline Eigen::Matrix<double, 3, 4> quaternion_error_jacobian(const Eigen::Vector4d &q) {
  const double norm = q.norm();
  const Eigen::Vector4d unit = q / norm;
  Eigen::Matrix<double, 3, 4> result;
  result.col(0) = -2.0 * unit.tail<3>() / norm;
  result.rightCols<3>() =
      2.0 * (unit[0] * Eigen::Matrix3d::Identity() + skew(unit.tail<3>())) / norm;
  return result;
}

} // namespace omni::math
