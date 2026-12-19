#include "wheel_speed.hpp"
#include "../../../bias/bias.hpp"
#include "../../../helpers/random/philox.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace omni::hardware::sensors {

void WheelSpeedSensor::validate() const {
  if (!std::isfinite(bias) || !(lower <= bias && bias <= upper) || !std::isfinite(drift) ||
      !std::isfinite(walk) || walk < 0.0 || !std::isfinite(noise_std) || noise_std < 0.0 ||
      !std::isfinite(resolution) || resolution < 0.0 || !std::isfinite(scale_error) ||
      scale_error <= -1.0)
    throw std::invalid_argument("invalid wheel speed sensor");
}

double WheelSpeedSensor::sample(double speed, double dt, std::uint64_t seed, std::uint64_t tick,
                                std::uint32_t wheel) {
  constexpr std::uint32_t noise_stream = 0x20000000U;
  constexpr std::uint32_t walk_stream = noise_stream + omni::bias::BIAS_STREAM;
  const auto normal = [&](std::uint32_t stream) {
    return omni::helpers::random::standard_normals(seed, tick, stream + wheel, 1)[0];
  };
  // The same bounded random walk as a gyro, including while readout is off.
  if (tick > 0) {
    bias += drift * dt;
    if (walk > 0.0)
      bias += walk * std::sqrt(dt) * normal(walk_stream);
    bias = std::clamp(bias, lower, upper);
  }
  if (!enabled)
    return std::numeric_limits<double>::quiet_NaN();
  double reading = (1.0 + scale_error) * speed + bias;
  if (noise_std > 0.0)
    reading += noise_std * normal(noise_stream);
  if (resolution > 0.0) {
    const double counts = reading / resolution;
    // Above 2^52 the original speed already has no fractional counts.
    if (std::abs(counts) < 0x1p52)
      reading = resolution * std::round(counts);
  }
  if (!std::isfinite(reading))
    throw std::invalid_argument("non-finite wheel speed reading");
  return reading;
}

} // namespace omni::hardware::sensors
