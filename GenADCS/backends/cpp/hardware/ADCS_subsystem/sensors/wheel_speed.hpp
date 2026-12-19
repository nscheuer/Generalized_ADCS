#pragma once

#include <cstdint>
#include <limits>

namespace omni::hardware::sensors {

/// A signed shaft speed encoder, independent of its motor's enable flag.
/// Noise, resolution and bias are in rad/s. Walk is in (rad/s)/sqrt(s).
struct WheelSpeedSensor {
  bool enabled = true;
  double bias = 0.0;
  double drift = 0.0;
  double walk = 0.0;
  double noise_std = 0.0;
  double resolution = 0.0;
  double scale_error = 0.0;
  double lower = -std::numeric_limits<double>::infinity();
  double upper = std::numeric_limits<double>::infinity();

  void validate() const;
  double sample(double speed, double dt, std::uint64_t seed, std::uint64_t tick,
                std::uint32_t wheel);
};

} // namespace omni::hardware::sensors
