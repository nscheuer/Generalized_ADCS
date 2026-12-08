#pragma once

#include "bias.hpp"

namespace omni::bias {
/// Additive sensor bias that grows linearly with time:
/// initial_value + rate * elapsed seconds.
struct LinearDrift : Bias {
  /// Construct a drifting bias model with a rate per second and initial value.
  explicit LinearDrift(double rate, double initial_value = 0.0)
      : Bias({initial_value}), rate(rate), initial_value(initial_value) {
    set_drift_rate({rate});
  }

  /// Drift rate in sensor output units per second.
  double rate;

  /// Initial scalar bias value.
  double initial_value;
};
} // namespace omni::bias
