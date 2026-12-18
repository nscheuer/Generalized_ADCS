#pragma once

#include <Eigen/Core>
#include <array>
#include <cmath>

namespace omni::hardware::estimator::detail {
// Radians. Keep the sigma quaternion vector norm <= 0.95, away from
// the half-turn where the rotation vector changes branch.
inline const double kChartLimitRad = 2.0 * std::asin(0.95);

// kg m^2. Keep the estimated diagonal moments away from zero in the
// rate dynamics. This componentwise floor cannot ensure a positive
// definite tensor when the products of inertia are large.
inline constexpr double kInertiaFloor = 1e-5;

template <typename Derived>
inline void clamp_inertia_augmented(Eigen::MatrixBase<Derived> &state,
                                    const std::array<Eigen::Index, 8> &meta) {
  if (meta[1] == 1) {
    for (Eigen::Index i = meta[2]; i < meta[2] + 3; ++i) {
      if (state[i] < kInertiaFloor)
        state[i] = kInertiaFloor;
    }
  }
}
} // namespace omni::hardware::estimator::detail
