#include "coarse_sun_sensor_pair.hpp"
#include "kernels.hpp"
#include "philox.hpp"

#include <cmath>
#include <stdexcept>

namespace omni::hardware::sensors {
CoarseSunSensorPair::CoarseSunSensorPair(V p, Q q, Q m, V a, Gains sens,
                                         double var, double b, bool est_bias)
    : position(p), axis(a), orientation(kernels::normalize(q)),
      misalignment(kernels::normalize(m)), sensitivity(sens),
      noise_variance(var), noise_std(std::sqrt(var)), bias(b),
      estimate_bias(est_bias) {
  const double norm =
      std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
  if (!std::isfinite(norm) || norm == 0) {
    throw std::invalid_argument("axis must have nonzero finite norm");
  }
  for (double gain : sensitivity) {
    if (!std::isfinite(gain) || gain <= 0) {
      throw std::invalid_argument("sensitivity must be finite and positive");
    }
  }
  if (!std::isfinite(noise_variance) || noise_variance <= 0) {
    throw std::invalid_argument("noise variance must be finite and positive");
  }
  for (double &x : axis) {
    x /= norm;
  }
  bias_model = sensor_bias::constant(std::array<double, 1>{bias});
}
CoarseSunSensorPair::CoarseSunSensorPair(V p, Q q, Q m, V a, double sens,
                                         double var, double b, bool est_bias)
    : CoarseSunSensorPair(p, q, m, a, Gains{{sens, sens}}, var, b, est_bias) {}

void CoarseSunSensorPair::set_bias_model(const omni::bias::Bias &model) {
  std::array<double, 1> value{bias};
  bias_model = sensor_bias::adopt(model, value, "CoarseSunSensorPair");
  bias = value[0];
}
void CoarseSunSensorPair::advance_bias(
    double elapsed_seconds, const std::vector<double> *standard_normal_draw) {
  std::array<double, 1> value{bias};
  sensor_bias::advance(bias_model, value, elapsed_seconds, standard_normal_draw,
                       seed);
  bias = value[0];
}

double CoarseSunSensorPair::measure(const V &sun, const Q &attitude,
                                    bool with_bias, bool with_noise) {
  double draw = 0;
  if (with_noise) {
    const auto values = omni::helpers::random::standard_normals(
        seed, random_tick++, random_stream, 1);
    draw = values[0];
  }
  double applied = bias;
  if (with_bias) {
    applied =
        sensor_bias::effective(bias_model, std::array<double, 1>{bias}, [&] {
          return std::array<double, 1>{kernels::sun_pair_measurement(
              sun, attitude, orientation, misalignment, axis, sensitivity[0],
              sensitivity[1], bias, noise_std, false, false, 0.0)};
        })[0];
  }
  return kernels::sun_pair_measurement(
      sun, attitude, orientation, misalignment, axis, sensitivity[0],
      sensitivity[1], applied, noise_std, with_bias, with_noise, draw);
}

double CoarseSunSensorPair::noiseless_biasfree_measurement(const V &s,
                                                           const Q &q) const {
  return const_cast<CoarseSunSensorPair *>(this)->measure(s, q, false, false);
}
double CoarseSunSensorPair::noiseless_biased_measurement(const V &s,
                                                         const Q &q) const {
  return const_cast<CoarseSunSensorPair *>(this)->measure(s, q, true, false);
}
double CoarseSunSensorPair::noisy_biasfree_measurement(const V &s, const Q &q) {
  return measure(s, q, false, true);
}
double CoarseSunSensorPair::noisy_biased_measurement(const V &s, const Q &q) {
  return measure(s, q, true, true);
}
double CoarseSunSensorPair::jacobian_bias() const { return 1.0; }

CoarseSunSensorPair::V
CoarseSunSensorPair::jacobian_relative_quaternion(const V &s, const Q &q,
                                                  const Q &d) const {
  return kernels::sun_pair_attitude_jacobian(s, q, orientation, misalignment,
                                             axis, sensitivity[0],
                                             sensitivity[1], d, 0);
}
CoarseSunSensorPair::V
CoarseSunSensorPair::jacobian_relative_mrp(const V &s, const Q &q,
                                           const V &d) const {
  return kernels::sun_pair_attitude_jacobian(s, q, orientation, misalignment,
                                             axis, sensitivity[0],
                                             sensitivity[1], d, 1);
}
CoarseSunSensorPair::V
CoarseSunSensorPair::jacobian_relative_angle_vector(const V &s, const Q &q,
                                                    const V &d) const {
  return kernels::sun_pair_attitude_jacobian(s, q, orientation, misalignment,
                                             axis, sensitivity[0],
                                             sensitivity[1], d, 2);
}
bool CoarseSunSensorPair::availability(const V &s, const Q &,
                                       bool visible) const {
  return kernels::sun_pair_available(s, enabled, visible);
}
CoarseSunSensorPair::M
CoarseSunSensorPair::fisher_information_matrix(const V &s, const Q &q,
                                               bool visible) const {
  if (availability(s, q, visible)) {
    return kernels::sun_pair_information(s, q, orientation, misalignment, axis,
                                         sensitivity[0], sensitivity[1],
                                         noise_variance);
  }
  return {};
}
} // namespace omni::hardware::sensors
