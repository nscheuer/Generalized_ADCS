#pragma once

#include <Eigen/Core>
#include <array>

namespace omni::hardware::estimator {

// Only the Python boundary uses the packed eight-slot ABI. Keep flags as
// integers until validation so that an out-of-range value cannot become true.
struct AugmentedLayout {
  using Packed = std::array<Eigen::Index, 8>;
  Eigen::Index n_bias = 0;
  Eigen::Index estimate_inertia = 0;
  Eigen::Index idx_inertia = 0;
  Eigen::Index estimate_residual_dipole = 0;
  Eigen::Index idx_dipole = 0;
  Eigen::Index estimate_external_torque = 0;
  Eigen::Index idx_torque = 0;
  Eigen::Index n_aug = 0;

  AugmentedLayout() = default;
  // Preserve callers passing the packed layout into low-level filter steps.
  AugmentedLayout(const Packed &p)
      : n_bias(p[0]), estimate_inertia(p[1]), idx_inertia(p[2]), estimate_residual_dipole(p[3]),
        idx_dipole(p[4]), estimate_external_torque(p[5]), idx_torque(p[6]), n_aug(p[7]) {}

  Packed packed() const {
    return {n_bias,     estimate_inertia,         idx_inertia, estimate_residual_dipole,
            idx_dipole, estimate_external_torque, idx_torque,  n_aug};
  }

  bool operator!=(const AugmentedLayout &other) const { return packed() != other.packed(); }
};
} // namespace omni::hardware::estimator
