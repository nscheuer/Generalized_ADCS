#pragma once

#include "bias.hpp"

namespace omni::bias {
/// Fractional gain error: a sensor that owns this model reads
/// (1 + fraction) times the ideal value.
struct ScaleFactorError : Bias {
  /// Construct a scale-factor model (0.01 is a 1 % gain error).
  explicit ScaleFactorError(double fraction) : Bias(), fraction(fraction) {
    set_scale_factor_error({fraction});
  }

  /// Fractional scale-factor error.
  double fraction;
};
} // namespace omni::bias
