#pragma once

#include "bias.hpp"

namespace omni::bias {
/// Constant additive sensor bias model.
struct FixedBias : Bias {
  /// Construct a fixed bias model with a constant scalar value.
  explicit FixedBias(double value) : Bias({value}), value(value) {}

  /// Constant scalar bias value.
  double value;
};
} // namespace omni::bias
