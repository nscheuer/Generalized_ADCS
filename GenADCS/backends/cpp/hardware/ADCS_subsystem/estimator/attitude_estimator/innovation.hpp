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
#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <optional>

namespace omni::hardware::estimator {
inline constexpr double kInnovationPivotTolerance = 1e-12;

// Six-state NEES. Test relative pivots as for innovations, then whiten once.
inline double attitude_nees(const Eigen::Ref<const Eigen::MatrixXd> &p,
                            const Eigen::Matrix<double, 6, 1> &error) {
  Eigen::Matrix<double, 6, 6> lower;
  Eigen::Matrix<double, 6, 1> z;
  double score = 0.0;
  for (int i = 0; i < 6; ++i) {
    if (!std::isfinite(p(i, i)) || p(i, i) <= 0.0)
      return std::numeric_limits<double>::quiet_NaN();
    double value = error[i];
    for (int j = 0; j <= i; ++j) {
      double pivot = i == j ? p(i, i) : 0.5 * p(i, j) + 0.5 * p(j, i);
      for (int k = 0; k < j; ++k)
        pivot -= lower(i, k) * lower(j, k);
      if (i == j) {
        if (!(pivot / p(i, i) > kInnovationPivotTolerance))
          return std::numeric_limits<double>::quiet_NaN();
        lower(i, i) = std::sqrt(pivot);
      } else {
        lower(i, j) = pivot / lower(j, j);
        value -= lower(i, j) * z[j];
      }
    }
    z[i] = value / lower(i, i);
    score += z[i] * z[i];
  }
  return score;
}

namespace detail {
template <int MaxRows>
inline std::optional<Eigen::MatrixXd> solve_innovation(const Eigen::Ref<const Eigen::MatrixXd> &s,
                                                       const Eigen::Ref<const Eigen::MatrixXd> &b) {
  using Vector = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, MaxRows>;
  using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, MaxRows, MaxRows>;
  const Eigen::Index n = s.rows();
  const Eigen::Index cols = b.cols();
  if (!s.allFinite())
    return std::nullopt;
  Vector scale(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    if (!(s(i, i) > 0.0))
      return std::nullopt;
    scale[i] = 1.0 / std::sqrt(s(i, i));
  }
  Matrix lower(n, n);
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
  Vector y(n);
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

} // namespace detail

// Solve S X = B. Keep the three work arrays inline for small measurements.
// Batched observations can be larger and use the same solve with dynamic storage.
inline std::optional<Eigen::MatrixXd> innovation_solve(const Eigen::Ref<const Eigen::MatrixXd> &s,
                                                       const Eigen::Ref<const Eigen::MatrixXd> &b) {
  constexpr int kInlineRows = 6;
  if (s.rows() <= kInlineRows)
    return detail::solve_innovation<kInlineRows>(s, b);
  return detail::solve_innovation<Eigen::Dynamic>(s, b);
}

// With no right-hand sides the solve performs only the relative pivot
// test. Run it before a covariance fallback can add diagonal jitter.
inline bool innovation_singular(const Eigen::Ref<const Eigen::MatrixXd> &s) {
  return !innovation_solve(s, Eigen::MatrixXd(s.rows(), 0));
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
} // namespace omni::hardware::estimator
