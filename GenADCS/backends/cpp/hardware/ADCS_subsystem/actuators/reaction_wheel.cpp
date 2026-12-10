#include "reaction_wheel.hpp"

#include <cmath>
#include <stdexcept>

namespace omni::hardware {
ReactionWheel::ReactionWheel(Vector3 position_value, Vector3 orientation_value,
                             double rotational_inertia_value,
                             double max_torque_value, double max_momentum_value,
                             Vector3 misalignment_value, double noise_value,
                             double bias_value, bool enabled_value)
    : position(position_value), orientation(orientation_value),
      rotational_inertia(rotational_inertia_value),
      max_torque(max_torque_value), max_momentum(max_momentum_value),
      misalignment(misalignment_value), noise(noise_value), bias(bias_value),
      enabled(enabled_value) {
  if (!std::isfinite(rotational_inertia) || rotational_inertia <= 0.0) {
    throw std::invalid_argument(
        "rotational_inertia must be finite and positive");
  }
  if (!std::isfinite(max_torque) || max_torque <= 0.0) {
    throw std::invalid_argument("max_torque must be finite and positive");
  }
  if (!std::isfinite(max_momentum) || max_momentum <= 0.0) {
    throw std::invalid_argument("max_momentum must be finite and positive");
  }
  if (!std::isfinite(noise) || noise < 0.0) {
    throw std::invalid_argument("noise must be finite and nonnegative");
  }
  if (!std::isfinite(bias)) {
    throw std::invalid_argument("bias must be finite");
  }
}

ReactionWheel::Vector3
reaction_wheel_axis(const ReactionWheel::Vector3 &orientation) {
  const double xx = orientation[0] * orientation[0];
  const double yy = orientation[1] * orientation[1];
  const double zz = orientation[2] * orientation[2];
  const double norm = std::sqrt(xx + yy + zz);
  if (!std::isfinite(norm) || norm <= 0.0) {
    throw std::invalid_argument(
        "reaction wheel orientation must be a nonzero finite vector");
  }
  return {
      {orientation[0] / norm, orientation[1] / norm, orientation[2] / norm}};
}
} // namespace omni::hardware
