#include "coarse_sun_sensor.hpp"
#include "kernels.hpp"
#include "philox.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni::hardware::sensors {
CoarseSunSensor::CoarseSunSensor(V p, QuatArray q, QuatArray m, V n, double sens, double sat,
                                 double var, double b, double fov,
                                 bool est_bias, double albedo_value,
                                 double radius)
    : position(p), normal(n), orientation(kernels::normalize(q)),
      misalignment(kernels::normalize(m)), sensitivity(sens),
      saturation_value(sat), noise_variance(var), noise_std(std::sqrt(var)),
      bias(b), fov_half_angle(fov), estimate_bias(est_bias) {
  const double norm = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] +
                                normal[2] * normal[2]);
  if (norm == 0) {
    throw std::invalid_argument("normal must be nonzero");
  }
  if (sensitivity <= 0) {
    throw std::invalid_argument("sensitivity must be positive");
  }
  if (saturation_value <= 0) {
    throw std::invalid_argument("saturation_value must be positive");
  }
  if (noise_variance <= 0) {
    throw std::invalid_argument("noise_variance must be positive");
  }
  if (fov_half_angle <= 0 || fov_half_angle > std::acos(-1.0) / 2) {
    throw std::invalid_argument("fov_half_angle must be in (0, pi/2]");
  }
  for (double &x : normal) {
    x /= norm;
  }
  set_earthshine(albedo_value, radius);
  bias_model = sensor_bias::constant(std::array<double, 1>{bias});
}

void CoarseSunSensor::set_earthshine(double albedo_value, double radius) {
  if (!std::isfinite(albedo_value) || albedo_value < 0) {
    throw std::invalid_argument("albedo must be finite and non-negative");
  }
  if (!std::isfinite(radius) || radius <= 0) {
    throw std::invalid_argument("earth_radius must be finite and positive");
  }
  albedo = albedo_value;
  earth_radius = radius;
}

CoarseSunSensor::V CoarseSunSensor::sun_from_earth(const V &s,
                                                   const V &p) const {
  if (s[0] * s[0] + s[1] * s[1] + s[2] * s[2] <=
      p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) {
    throw std::invalid_argument(
        "with position, sun must be the satellite-to-Sun vector in metres");
  }
  return {{s[0] + p[0], s[1] + p[1], s[2] + p[2]}};
}

double CoarseSunSensor::earthshine_measurement(const V &s, const QuatArray &q, const V &p) const {
  if (albedo == 0.0) {
    return 0.0;
  }
  return kernels::earthshine_measurement(sun_from_earth(s, p), p, q, orientation, misalignment,
                                         normal, sensitivity, albedo, earth_radius, fov_half_angle);
}

void CoarseSunSensor::set_bias_model(const omni::bias::Bias &model) {
  std::array<double, 1> value{bias};
  bias_model = sensor_bias::adopt(model, value, "CoarseSunSensor");
  bias = value[0];
}
void CoarseSunSensor::advance_bias(
    double elapsed_seconds, const std::vector<double> *standard_normal_draw) {
  std::array<double, 1> value{bias};
  sensor_bias::advance(bias_model, value, elapsed_seconds, standard_normal_draw,
                       seed, random_stream);
  bias = value[0];
}

double CoarseSunSensor::measure(const V &sun, const QuatArray &attitude, bool with_bias,
                                bool with_noise, double earthshine) {
  double draw = 0;
  if (with_noise) {
    const auto values = omni::helpers::random::standard_normals(
        seed, random_tick++, random_stream, 1);
    draw = values[0];
  }
  double applied = bias;
  if (with_bias) {
    applied = sensor_bias::effective(bias_model, std::array<double, 1>{bias}, [&] {
      return std::array<double, 1>{kernels::scalar_sun_measurement(
          sun, attitude, orientation, misalignment, normal, sensitivity, bias, noise_std,
          sensor_bias::UNSATURATED, false, false, 0.0, earthshine, fov_half_angle)};
    })[0];
  }
  return kernels::scalar_sun_measurement(sun, attitude, orientation, misalignment, normal,
                                         sensitivity, applied, noise_std, saturation_value,
                                         with_bias, with_noise, draw, earthshine, fov_half_angle);
}

double CoarseSunSensor::noiseless_biasfree_measurement(const V &s, const QuatArray &q) const {
  return const_cast<CoarseSunSensor *>(this)->measure(s, q, false, false);
}
double CoarseSunSensor::noiseless_biased_measurement(const V &s, const QuatArray &q) const {
  return const_cast<CoarseSunSensor *>(this)->measure(s, q, true, false);
}
double CoarseSunSensor::noisy_biasfree_measurement(const V &s, const QuatArray &q) {
  return measure(s, q, false, true);
}
double CoarseSunSensor::noisy_biased_measurement(const V &s, const QuatArray &q) {
  return measure(s, q, true, true);
}
double CoarseSunSensor::noiseless_biasfree_measurement(const V &s, const QuatArray &q,
                                                       const V &p) const {
  return const_cast<CoarseSunSensor *>(this)->measure(
      s, q, false, false, earthshine_measurement(s, q, p));
}
double CoarseSunSensor::noiseless_biased_measurement(const V &s, const QuatArray &q,
                                                     const V &p) const {
  return const_cast<CoarseSunSensor *>(this)->measure(
      s, q, true, false, earthshine_measurement(s, q, p));
}
double CoarseSunSensor::noisy_biasfree_measurement(const V &s, const QuatArray &q, const V &p) {
  return measure(s, q, false, true, earthshine_measurement(s, q, p));
}
double CoarseSunSensor::noisy_biased_measurement(const V &s, const QuatArray &q, const V &p) {
  return measure(s, q, true, true, earthshine_measurement(s, q, p));
}
double CoarseSunSensor::jacobian_bias() const { return 1.0; }

template <typename Delta>
CoarseSunSensor::V CoarseSunSensor::earthshine_jacobian(const V &s, const QuatArray &q,
                                                        const Delta &d, int kind,
                                                        const V &p) const {
  V row = kernels::coarse_sun_attitude_jacobian(s, q, orientation, misalignment, normal,
                                                sensitivity, d, kind, fov_half_angle);
  if (albedo == 0.0) {
    return row;
  }
  const V extra = kernels::earthshine_attitude_jacobian(sun_from_earth(s, p), p, q, orientation,
                                                        misalignment, normal, sensitivity, albedo,
                                                        earth_radius, d, kind, fov_half_angle);
  for (std::size_t i = 0; i < 3; ++i) {
    row[i] += extra[i];
  }
  return row;
}
CoarseSunSensor::V CoarseSunSensor::jacobian_relative_quaternion(const V &s, const QuatArray &q,
                                                                 const QuatArray &d,
                                                                 const V &p) const {
  return earthshine_jacobian(s, q, d, 0, p);
}
CoarseSunSensor::V CoarseSunSensor::jacobian_relative_mrp(const V &s, const QuatArray &q,
                                                          const V &d, const V &p) const {
  return earthshine_jacobian(s, q, d, 1, p);
}
CoarseSunSensor::V CoarseSunSensor::jacobian_relative_angle_vector(const V &s, const QuatArray &q,
                                                                   const V &d, const V &p) const {
  return earthshine_jacobian(s, q, d, 2, p);
}

CoarseSunSensor::V CoarseSunSensor::jacobian_relative_quaternion(const V &s, const QuatArray &q,
                                                                 const QuatArray &d) const {
  return kernels::coarse_sun_attitude_jacobian(s, q, orientation, misalignment, normal, sensitivity,
                                               d, 0, fov_half_angle);
}
CoarseSunSensor::V CoarseSunSensor::jacobian_relative_mrp(const V &s, const QuatArray &q,
                                                          const V &d) const {
  return kernels::coarse_sun_attitude_jacobian(s, q, orientation, misalignment, normal, sensitivity,
                                               d, 1, fov_half_angle);
}
CoarseSunSensor::V CoarseSunSensor::jacobian_relative_angle_vector(const V &s, const QuatArray &q,
                                                                   const V &d) const {
  return kernels::coarse_sun_attitude_jacobian(s, q, orientation, misalignment, normal, sensitivity,
                                               d, 2, fov_half_angle);
}
bool CoarseSunSensor::availability(const V &s, const QuatArray &q, bool visible) const {
  return kernels::coarse_sun_available(s, q, orientation, misalignment, normal,
                                       fov_half_angle, enabled, visible);
}
CoarseSunSensor::M CoarseSunSensor::fisher_information_matrix(const V &s, const QuatArray &q,
                                                              bool visible) const {
  if (availability(s, q, visible)) {
    return kernels::coarse_sun_information(s, q, orientation, misalignment,
                                           normal, sensitivity, noise_variance);
  }
  return {};
}
} // namespace omni::hardware::sensors
