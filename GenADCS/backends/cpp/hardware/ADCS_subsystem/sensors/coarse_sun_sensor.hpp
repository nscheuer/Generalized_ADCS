#ifndef GENADCS_HARDWARE_SENSORS_COARSE_SUN_SENSOR_HPP
#define GENADCS_HARDWARE_SENSORS_COARSE_SUN_SENSOR_HPP

#include "../../../helpers/earth_constants.hpp"
#include "bias_model.hpp"
#include "sensor_stream.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace omni::hardware::sensors {
/// WGS84 equatorial radius in metres, the Earth radius used across GenADCS.
inline constexpr double EARTH_RADIUS_M = omni::constants::EARTH_EQUATORIAL_RADIUS_M;

/// One photodiode. With `albedo` > 0 the reading also sees earthshine,
/// a (R/|r|)^2 max(r_hat . s_hat_earth, 0) times the cosine law towards
/// nadir: a Lambertian Earth seen as a point at the sub-satellite point,
/// as in GenADCS 0.2.2 (full model: Bhanderi and Bak, AIAA GNC 2005,
/// doi:10.2514/6.2005-6465; global albedo about 0.3: Stephens et al.,
/// Rev. Geophys. 2015, doi:10.1002/2014RG000449). The overloads taking
/// `position` (satellite, inertial, m) add it; `sun` must then be the full
/// satellite-to-Sun vector in metres. `albedo` = 0 (the default) is the
/// plain cosine law.
struct CoarseSunSensor {
  using V = std::array<double, 3>;
  using QuatArray = std::array<double, 4>;
  using M = std::array<std::array<double, 3>, 3>;

  CoarseSunSensor(V position, QuatArray orientation, QuatArray misalignment, V normal,
                  double sensitivity, double saturation, double noise_variance,
                  double bias, double fov_half_angle,
                  bool estimate_bias = false, double albedo = 0.0,
                  double earth_radius = EARTH_RADIUS_M);
  /// Validated setter: albedo finite and >= 0, earth_radius finite and > 0.
  void set_earthshine(double albedo, double earth_radius);
  /// Bias- and noise-free earthshine term alone, ignoring eclipse.
  double earthshine_measurement(const V &sun, const QuatArray &attitude, const V &position) const;
  double noiseless_biasfree_measurement(const V &sun, const QuatArray &attitude,
                                        const V &position) const;
  double noiseless_biased_measurement(const V &sun, const QuatArray &attitude,
                                      const V &position) const;
  double noisy_biasfree_measurement(const V &sun, const QuatArray &attitude, const V &position);
  double noisy_biased_measurement(const V &sun, const QuatArray &attitude, const V &position);
  V jacobian_relative_quaternion(const V &sun, const QuatArray &attitude, const QuatArray &delta,
                                 const V &position) const;
  V jacobian_relative_mrp(const V &sun, const QuatArray &attitude, const V &delta,
                          const V &position) const;
  V jacobian_relative_angle_vector(const V &sun, const QuatArray &attitude, const V &delta,
                                   const V &position) const;
  double noiseless_biasfree_measurement(const V &sun, const QuatArray &attitude) const;
  double noiseless_biased_measurement(const V &sun, const QuatArray &attitude) const;
  double noisy_biasfree_measurement(const V &sun, const QuatArray &attitude);
  double noisy_biased_measurement(const V &sun, const QuatArray &attitude);
  /// Replace the constant bias by a model (drift, random walk, bounds, scale
  /// factor). A scalar model is repeated per axis; `bias` becomes its value.
  void set_bias_model(const omni::bias::Bias &model);
  /// Advance `bias` by the model over @p elapsed_seconds. A null draw uses
  /// the sensor's Philox bias stream.
  void advance_bias(double elapsed_seconds,
                    const std::vector<double> *standard_normal_draw = nullptr);
  double jacobian_bias() const;
  V jacobian_relative_quaternion(const V &sun, const QuatArray &attitude,
                                 const QuatArray &delta) const;
  V jacobian_relative_mrp(const V &sun, const QuatArray &attitude, const V &delta) const;
  V jacobian_relative_angle_vector(const V &sun, const QuatArray &attitude, const V &delta) const;
  bool availability(const V &sun, const QuatArray &attitude, bool visible = true) const;
  M fisher_information_matrix(const V &sun, const QuatArray &attitude, bool visible = true) const;

  V position{}, normal{};
  QuatArray orientation{}, misalignment{};
  double sensitivity, saturation_value, noise_variance, noise_std, bias,
      fov_half_angle;
  double albedo = 0.0, earth_radius = EARTH_RADIUS_M;
  bool enabled = true;
  bool estimate_bias = false;
  // Philox counter word for the noise draw; simulate() sets it to the
  // sensor's list position.
  std::uint32_t random_stream = standalone::coarse_sun_sensor;
  std::uint64_t seed = 0, random_tick = 0;
  omni::bias::Bias bias_model;

private:
  double measure(const V &sun, const QuatArray &attitude, bool with_bias, bool with_noise,
                 double earthshine = 0.0);
  V sun_from_earth(const V &sun, const V &position) const;
  template <typename Delta>
  V earthshine_jacobian(const V &sun, const QuatArray &attitude, const Delta &delta, int kind,
                        const V &position) const;
};
} // namespace omni::hardware::sensors
#endif
