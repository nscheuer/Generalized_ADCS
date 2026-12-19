#pragma once

#include <Eigen/Core>
#include <cmath>

namespace omni::hardware::estimator {
// The correlation diagonal is one. Gershgorin bounds the least eigenvalue
// by one minus the largest off-diagonal row sum. Keep a wide margin above
// the 1e-12 repair threshold and use the eigensolver when inconclusive.
template <class Matrix> bool correlation_is_well_conditioned(const Matrix &c) {
  for (Eigen::Index i = 0; i < c.rows(); ++i) {
    double radius = 0.0;
    for (Eigen::Index j = 0; j < c.cols(); ++j)
      if (i != j)
        radius += std::abs(c(i, j));
    if (!(radius < 1.0 - 1.0e-8))
      return false;
  }
  return true;
}
} // namespace omni::hardware::estimator
