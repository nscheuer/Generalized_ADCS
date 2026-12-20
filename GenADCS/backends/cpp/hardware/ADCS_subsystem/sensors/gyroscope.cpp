#include "gyroscope.hpp"
#include "kernels.hpp"
#include "philox.hpp"

#include <limits>
#include <stdexcept>

namespace omni::hardware::sensors {
Gyroscope::Gyroscope(V p, QuatArray q, QuatArray mis, double saturation, M covariance, V b,
                     bool est_bias)
    : position(p), orientation(kernels::normalize(q)), misalignment(kernels::normalize(mis)),
      saturation_value(saturation), noise(covariance),
      noise_cholesky(kernels::cholesky(kernels::checked_symmetric(noise))), bias(b),
      estimate_bias(est_bias) {
  bias_model = sensor_bias::constant(bias);
  if (!(saturation_value > 0.0)) {
    throw std::invalid_argument("saturation_value must be positive");
  }
}

void Gyroscope::set_bias_model(const omni::bias::Bias &model) {
  bias_model = sensor_bias::adopt(model, bias, "Gyroscope");
}
void Gyroscope::advance_bias(
    double elapsed_seconds, const std::vector<double> *standard_normal_draw) {
  sensor_bias::advance(bias_model, bias, elapsed_seconds, standard_normal_draw,
                       seed, random_stream);
}

Gyroscope::V Gyroscope::measure(const V &rate, bool with_bias,
                                bool with_noise) {
  V draw{};
  if (with_noise) {
    const auto values = omni::helpers::random::standard_normals(
        seed, random_tick++, random_stream, 3);
    for (std::size_t i = 0; i < draw.size(); ++i) {
      draw[i] = values[i];
    }
  }
  V applied = bias;
  if (with_bias) {
    applied = sensor_bias::effective(bias_model, bias, [&] {
      return kernels::rate_measurement(
          rate, orientation, misalignment, bias, noise_cholesky,
          sensor_bias::UNSATURATED, false, false, nullptr);
    });
  }
  return kernels::rate_measurement(rate, orientation, misalignment, applied,
                                   noise_cholesky, saturation_value, with_bias,
                                   with_noise, with_noise ? &draw : nullptr);
}

Gyroscope::V Gyroscope::noiseless_biasfree_measurement(const V &rate) const {
  return const_cast<Gyroscope *>(this)->measure(rate, false, false);
}
Gyroscope::V Gyroscope::noiseless_biased_measurement(const V &rate) const {
  return const_cast<Gyroscope *>(this)->measure(rate, true, false);
}
Gyroscope::V Gyroscope::noisy_biasfree_measurement(const V &rate) {
  return measure(rate, false, true);
}
Gyroscope::V Gyroscope::noisy_biased_measurement(const V &rate) {
  return measure(rate, true, true);
}

Gyroscope::M Gyroscope::jacobian_angular_velocity() const {
  return kernels::mounting_dcm(orientation, misalignment);
}
Gyroscope::M Gyroscope::jacobian_bias() const {
  return kernels::identity();
}
bool Gyroscope::availability() const { return enabled; }
} // namespace omni::hardware::sensors
