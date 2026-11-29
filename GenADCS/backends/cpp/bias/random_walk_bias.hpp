#pragma once

#include "bias.hpp"

namespace omni::bias {
/// Additive random-walk sensor bias model.
struct RandomWalkBias : Bias {
  /// Construct a random-walk bias model with diffusion rate and initial value.
  explicit RandomWalkBias(double standard_deviation, double initial_value = 0.0)
      : Bias({initial_value}, {standard_deviation}),
        standard_deviation(standard_deviation), initial_value(initial_value) {}

  /// Random-walk diffusion rate per sqrt(s).
  double standard_deviation;

  /// Initial scalar bias value.
  double initial_value;
};
} // namespace omni::bias
