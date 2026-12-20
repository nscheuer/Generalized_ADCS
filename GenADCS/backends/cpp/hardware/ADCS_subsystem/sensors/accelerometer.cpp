#include "accelerometer.hpp"
#include "kernels.hpp"
#include "philox.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni::hardware::sensors {
Accelerometer::Accelerometer(V p, QuatArray q, QuatArray m, double saturation, M covariance, V b,
                             bool est_bias)
    : position(p), orientation(kernels::normalize(q)), misalignment(kernels::normalize(m)),
      saturation_value(saturation), noise(covariance),
      noise_cholesky(kernels::cholesky(kernels::checked_symmetric(noise))), bias(b),
      estimate_bias(est_bias) {
  bias_model = sensor_bias::constant(bias);
  if (!(saturation_value > 0.0)) {
    throw std::invalid_argument("saturation_value must be positive");
  }
}

Accelerometer::V Accelerometer::specific_force(const V &acceleration,
                                               const V &gravity) const {
  V force{};
  for (std::size_t i = 0; i < force.size(); ++i) {
    force[i] = acceleration[i] - gravity[i];
  }
  return force;
}

void Accelerometer::set_bias_model(const omni::bias::Bias &model) {
  bias_model = sensor_bias::adopt(model, bias, "Accelerometer");
}
void Accelerometer::advance_bias(
    double elapsed_seconds, const std::vector<double> *standard_normal_draw) {
  sensor_bias::advance(bias_model, bias, elapsed_seconds, standard_normal_draw,
                       seed, random_stream);
}

Accelerometer::V Accelerometer::measure(const V &acceleration, const V &gravity,
                                        const QuatArray &attitude, bool with_bias,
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
      return kernels::accelerometer_measurement(
          acceleration, gravity, attitude, orientation, misalignment, bias,
          noise_cholesky, sensor_bias::UNSATURATED, false, false, nullptr);
    });
  }
  return kernels::accelerometer_measurement(
      acceleration, gravity, attitude, orientation, misalignment, applied,
      noise_cholesky, saturation_value, with_bias, with_noise,
      with_noise ? &draw : nullptr);
}

Accelerometer::V Accelerometer::noiseless_biasfree_measurement(const V &a, const V &g,
                                                               const QuatArray &q) const {
  return const_cast<Accelerometer *>(this)->measure(a, g, q, false, false);
}
Accelerometer::V Accelerometer::noiseless_biased_measurement(const V &a,
                                                             const V &g,
                                                             const QuatArray &q) const {
  return const_cast<Accelerometer *>(this)->measure(a, g, q, true, false);
}
Accelerometer::V Accelerometer::noisy_biasfree_measurement(const V &a, const V &g,
                                                           const QuatArray &q) {
  return measure(a, g, q, false, true);
}
Accelerometer::V Accelerometer::noisy_biased_measurement(const V &a, const V &g,
                                                         const QuatArray &q) {
  return measure(a, g, q, true, true);
}

Accelerometer::V Accelerometer::body_force(const V &a, const V &g, const QuatArray &q) const {
  return kernels::multiply(kernels::quaternion_matrix(kernels::normalize(q)), specific_force(a, g));
}

// The attitude Jacobians are for a body-frame attitude error: the reading is
// M R(delta) R(q) f, so the mounting M multiplies the body-frame Jacobian.
Accelerometer::M Accelerometer::mounted(const M &body_jacobian) const {
  return kernels::multiply(
      kernels::quaternion_matrix(kernels::multiply(misalignment, orientation)),
      body_jacobian);
}

Accelerometer::M Accelerometer::jacobian_relative_quaternion(const V &a, const V &g,
                                                             const QuatArray &q,
                                                             const QuatArray &delta) const {
  return mounted(kernels::attitude_vector_jacobian_quaternion(body_force(a, g, q), delta));
}
Accelerometer::M Accelerometer::jacobian_relative_mrp(const V &a, const V &g, const QuatArray &q,
                                                      const V &delta) const {
  return mounted(
      kernels::attitude_vector_jacobian_mrp(body_force(a, g, q), delta));
}
Accelerometer::M Accelerometer::jacobian_relative_angle_vector(const V &a, const V &g,
                                                               const QuatArray &q,
                                                               const V &delta) const {
  return mounted(kernels::attitude_vector_jacobian_angle(body_force(a, g, q), delta));
}
Accelerometer::M Accelerometer::jacobian_bias() const {
  return kernels::identity();
}
bool Accelerometer::availability() const { return enabled; }
} // namespace omni::hardware::sensors
