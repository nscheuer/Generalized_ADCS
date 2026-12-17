#ifndef GENADCS_HARDWARE_SENSORS_BIAS_MODEL_HPP
#define GENADCS_HARDWARE_SENSORS_BIAS_MODEL_HPP

#include "../../../bias/bias.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

// Shared glue between the fixed-size sensors and their bias model. The
// sensor's own `bias` member is always the current bias value; the model holds
// the drift rate, random-walk rate, bounds and scale-factor error.
namespace omni::hardware::sensors::sensor_bias {
/// Saturation limit used to evaluate the ideal value a scale factor acts on.
inline constexpr double UNSATURATED = std::numeric_limits<double>::infinity();

/// Fixed model for a sensor constructed with a constant bias.
template <std::size_t N>
omni::bias::Bias constant(const std::array<double, N> &bias) {
  return omni::bias::Bias(std::vector<double>(bias.begin(), bias.end()));
}

/// Size @p model for an N-output sensor (a scalar model is repeated per
/// axis, any other length throws naming @p owner) and write its current value
/// to @p bias.
template <std::size_t N>
omni::bias::Bias adopt(const omni::bias::Bias &model,
                       std::array<double, N> &bias, const char *owner) {
  omni::bias::Bias owned = model.broadcast_to(N, owner);
  for (std::size_t i = 0; i < N; ++i) {
    bias[i] = owned.bias()[i];
  }
  return owned;
}

/// Advance @p bias by the model's drift and random walk. A null @p draw uses
/// the sensor's Philox bias stream with @p seed.
template <std::size_t N>
void advance(omni::bias::Bias &model, std::array<double, N> &bias,
             double elapsed_seconds, const std::vector<double> *draw,
             std::uint64_t seed, std::uint32_t measurement_stream = 0) {
  model.set_bias(std::vector<double>(bias.begin(), bias.end()));
  if (draw != nullptr) {
    model.advance(elapsed_seconds, *draw);
  } else {
    model.advance(elapsed_seconds, seed,
                  measurement_stream | omni::bias::BIAS_STREAM);
  }
  for (std::size_t i = 0; i < N; ++i) {
    bias[i] = model.bias()[i];
  }
}

/// Current bias plus the scale-factor error of the unsaturated ideal value
/// returned by @p ideal, so that the reading is (1 + f) h + b.
template <std::size_t N, typename Ideal>
std::array<double, N> effective(const omni::bias::Bias &model,
                                const std::array<double, N> &bias,
                                Ideal &&ideal) {
  const auto &scale = model.scale_factor_error();
  bool scaled = false;
  for (double value : scale) {
    scaled = scaled || value != 0.0;
  }
  if (!scaled) {
    return bias;
  }
  const std::array<double, N> value = ideal();
  std::array<double, N> result = bias;
  for (std::size_t i = 0; i < N; ++i) {
    result[i] += scale[i] * value[i];
  }
  return result;
}
} // namespace omni::hardware::sensors::sensor_bias

#endif
