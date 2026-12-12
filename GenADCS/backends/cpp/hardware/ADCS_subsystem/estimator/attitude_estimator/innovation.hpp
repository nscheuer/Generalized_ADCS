#pragma once
// Innovation-covariance solve and singularity test shared by every attitude
// filter. Python (innovation.py) and Rust (innovation.rs) implement the same
// functions with the same loops, so all backends accept and reject the same
// innovation covariances.
//
// Singularity test: S is equilibrated, S_hat = D S D with D = diag(S)^(-1/2),
// so the test does not depend on the units of stacked measurements. S_hat has
// a unit diagonal and its (unpivoted) Cholesky pivots lie in (0, 1]. S is
// singular when it is non-finite, has a non-positive diagonal entry, or has a
// pivot at or below kInnovationPivotTolerance (1e-12, about 4500 machine
// epsilons).
//
// Null-direction term: a width-3 direction reading (a magnetometer) cannot see
// a rotation about the measured vector, so H has a left null vector u. With a
// precise sensor S = H P H^T + R is then numerically singular along u. The
// gain on the observable axes does not depend on the variance along u when R
// is isotropic (the QUEST measurement model of Shuster and Oh 1981; Shuster
// 1990; Markley and Crassidis 2014), so the filters add 0.5 tr(H P H^T) u u^T to the S used
// for the gain and keep the true R in the covariance update.
#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <optional>

namespace omni::hardware::estimator {
inline constexpr double kInnovationPivotTolerance = 1e-12;
inline constexpr double kNullDirectionTolerance = 1e-6;

// Solve S X = B. Returns std::nullopt when S fails the shared test.
inline std::optional<Eigen::MatrixXd>
innovation_solve(const Eigen::Ref<const Eigen::MatrixXd> &s,
                 const Eigen::Ref<const Eigen::MatrixXd> &b) {
  const Eigen::Index n = s.rows();
  const Eigen::Index cols = b.cols();
  if (!s.allFinite())
    return std::nullopt;
  Eigen::VectorXd scale(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    if (!(s(i, i) > 0.0))
      return std::nullopt;
    scale[i] = 1.0 / std::sqrt(s(i, i));
  }
  Eigen::MatrixXd lower = Eigen::MatrixXd::Zero(n, n);
  for (Eigen::Index j = 0; j < n; ++j) {
    double pivot = 1.0;
    for (Eigen::Index k = 0; k < j; ++k)
      pivot -= lower(j, k) * lower(j, k);
    if (!(pivot > kInnovationPivotTolerance))
      return std::nullopt;
    lower(j, j) = std::sqrt(pivot);
    for (Eigen::Index i = j + 1; i < n; ++i) {
      double value = 0.5 * (s(i, j) + s(j, i)) * scale[i] * scale[j];
      for (Eigen::Index k = 0; k < j; ++k)
        value -= lower(i, k) * lower(j, k);
      lower(i, j) = value / lower(j, j);
    }
  }
  Eigen::MatrixXd x = Eigen::MatrixXd::Zero(n, cols);
  Eigen::VectorXd y(n);
  for (Eigen::Index c = 0; c < cols; ++c) {
    for (Eigen::Index i = 0; i < n; ++i) {
      double value = scale[i] * b(i, c);
      for (Eigen::Index k = 0; k < i; ++k)
        value -= lower(i, k) * y[k];
      y[i] = value / lower(i, i);
    }
    for (Eigen::Index i = n - 1; i >= 0; --i) {
      double value = y[i];
      for (Eigen::Index k = i + 1; k < n; ++k)
        value -= lower(k, i) * x(k, c);
      x(i, c) = value / lower(i, i);
    }
    for (Eigen::Index i = 0; i < n; ++i)
      x(i, c) *= scale[i];
  }
  return x;
}

// residual^T S^-1 residual, or NaN when S fails the shared test.
inline double innovation_nis(const Eigen::Ref<const Eigen::MatrixXd> &s,
                             const Eigen::Ref<const Eigen::VectorXd> &residual) {
  const auto x = innovation_solve(s, residual);
  if (!x)
    return std::numeric_limits<double>::quiet_NaN();
  // Plain loop: Eigen's packet dot on a 1- or 2-element residual trips GCC's
  // -Warray-bounds once inlined (a false positive, fatal under -Werror).
  double nis = 0.0;
  for (Eigen::Index i = 0; i < residual.size(); ++i)
    nis += residual[i] * (*x)(i, 0);
  return nis;
}

// Shared test for S = s_z s_z^T given its lower-triangular factor s_z:
// s_z(i, i)^2 / S(i, i) is the equilibrated pivot innovation_solve tests.
inline bool sqrt_factor_singular(const Eigen::Ref<const Eigen::MatrixXd> &s_z) {
  const Eigen::Index m = s_z.rows();
  for (Eigen::Index i = 0; i < m; ++i) {
    double diagonal = 0.0;
    for (Eigen::Index j = 0; j <= i; ++j) {
      if (!std::isfinite(s_z(i, j)))
        return true;
      diagonal += s_z(i, j) * s_z(i, j);
    }
    if (!(diagonal > 0.0))
      return true;
    if (!(s_z(i, i) * s_z(i, i) / diagonal > kInnovationPivotTolerance))
      return true;
  }
  return false;
}

// Unit left null vector u of the 3 x n matrix H, if it has one: the
// normalised largest cross product of two columns of H, counted only when
// |H^T u| <= kNullDirectionTolerance |H|_F.
inline std::optional<Eigen::Vector3d>
null_direction(const Eigen::Ref<const Eigen::MatrixXd> &h) {
  const Eigen::Index n = h.cols();
  double best = 0.0;
  Eigen::Vector3d u = Eigen::Vector3d::Zero();
  for (Eigen::Index j = 0; j < n; ++j) {
    for (Eigen::Index k = j + 1; k < n; ++k) {
      const double c0 = h(1, j) * h(2, k) - h(2, j) * h(1, k);
      const double c1 = h(2, j) * h(0, k) - h(0, j) * h(2, k);
      const double c2 = h(0, j) * h(1, k) - h(1, j) * h(0, k);
      const double norm = std::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
      if (norm > best) {
        best = norm;
        u << c0, c1, c2;
      }
    }
  }
  if (!(best > 0.0) || !std::isfinite(best))
    return std::nullopt;
  u /= best;
  double h_norm = 0.0;
  double projection = 0.0;
  for (Eigen::Index j = 0; j < n; ++j) {
    const double column = u[0] * h(0, j) + u[1] * h(1, j) + u[2] * h(2, j);
    projection += column * column;
    h_norm += h(0, j) * h(0, j) + h(1, j) * h(1, j) + h(2, j) * h(2, j);
  }
  if (std::sqrt(projection) <= kNullDirectionTolerance * std::sqrt(h_norm))
    return u;
  return std::nullopt;
}

// S plus 0.5 tr(H P H^T) u u^T when the width-3 Jacobian H has a left null
// vector u (see null_direction); otherwise S unchanged.
inline Eigen::MatrixXd
null_direction_covariance(const Eigen::Ref<const Eigen::MatrixXd> &s,
                          const Eigen::Ref<const Eigen::MatrixXd> &h,
                          const Eigen::Ref<const Eigen::MatrixXd> &p) {
  if (h.rows() != 3)
    return s;
  const auto u = null_direction(h);
  if (!u)
    return s;
  const Eigen::Matrix3d hph = h * p * h.transpose();
  return s + 0.5 * hph.trace() * (*u) * u->transpose();
}

} // namespace omni::hardware::estimator
