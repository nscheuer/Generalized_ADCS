#include "magnetorquer.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace omni::hardware {
Magnetorquer::Magnetorquer(V position_value, V orientation_value,
                           double max_dipole_value, V misalignment_value,
                           double noise_value, double bias_value,
                           bool enabled_value)
    : position(std::move(position_value)),
      orientation(std::move(orientation_value)), max_dipole(max_dipole_value),
      misalignment(std::move(misalignment_value)), noise(noise_value),
      bias(bias_value), enabled(enabled_value) {
  if (!std::isfinite(max_dipole) || max_dipole <= 0.0) {
    throw std::invalid_argument("max_dipole must be finite and positive");
  }
  if (!std::isfinite(noise) || noise < 0.0) {
    throw std::invalid_argument("noise must be finite and nonnegative");
  }
  if (!std::isfinite(bias)) {
    throw std::invalid_argument("bias must be finite");
  }
}

Magnetorquer::V magnetorquer_axis(const Magnetorquer::V &orientation) {
  const double xx = orientation[0] * orientation[0];
  const double yy = orientation[1] * orientation[1];
  const double zz = orientation[2] * orientation[2];
  const double norm = std::sqrt(xx + yy + zz);
  if (!std::isfinite(norm) || norm <= 0.0) {
    throw std::invalid_argument(
        "magnetorquer orientation must be a nonzero finite vector");
  }
  return {
      {orientation[0] / norm, orientation[1] / norm, orientation[2] / norm}};
}
} // namespace omni::hardware
