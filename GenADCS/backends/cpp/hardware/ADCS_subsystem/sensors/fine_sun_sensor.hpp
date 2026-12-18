#ifndef GENADCS_HARDWARE_SENSORS_FINE_SUN_SENSOR_HPP
#define GENADCS_HARDWARE_SENSORS_FINE_SUN_SENSOR_HPP

#include "bias_model.hpp"
#include "sensor_stream.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace omni::hardware::sensors {
struct FineSunSensor {
  using V = std::array<double, 3>;
  using QuatArray = std::array<double, 4>;
  using V2 = std::array<double, 2>;
  using M2 = std::array<std::array<double, 2>, 2>;
  using M23 = std::array<std::array<double, 3>, 2>;
  using M3 = std::array<std::array<double, 3>, 3>;

  FineSunSensor(V position, QuatArray orientation, QuatArray misalignment, M2 noise, V2 bias,
                V2 fov_half_angles, bool estimate_bias = false);
  V2 noiseless_biasfree_measurement(const V &sun, const QuatArray &attitude) const;
  V2 noiseless_biased_measurement(const V &sun, const QuatArray &attitude) const;
  V2 noisy_biasfree_measurement(const V &sun, const QuatArray &attitude);
  V2 noisy_biased_measurement(const V &sun, const QuatArray &attitude);
  /// Replace the constant bias by a model (drift, random walk, bounds, scale
  /// factor). A scalar model is repeated per axis; `bias` becomes its value.
  /// @p owner names the sensor in a size-mismatch error.
  void set_bias_model(const omni::bias::Bias &model,
                      const char *owner = "FineSunSensor");
  /// Advance `bias` by the model over @p elapsed_seconds. A null draw uses
  /// the sensor's Philox bias stream.
  void advance_bias(double elapsed_seconds,
                    const std::vector<double> *standard_normal_draw = nullptr);
  M2 jacobian_bias() const;
  M23 jacobian_relative_quaternion(const V &sun, const QuatArray &attitude,
                                   const QuatArray &delta) const;
  M23 jacobian_relative_mrp(const V &sun, const QuatArray &attitude, const V &delta) const;
  M23 jacobian_relative_angle_vector(const V &sun, const QuatArray &attitude, const V &delta) const;
  bool availability(const V &sun, const QuatArray &attitude, bool visible = true) const;
  M3 fisher_information_matrix(const V &sun, const QuatArray &attitude, bool visible = true) const;

  V position{};
  QuatArray orientation{}, misalignment{};
  M2 noise{}, noise_cholesky{};
  V2 bias{}, fov_half_angles{};
  bool enabled = true;
  bool estimate_bias = false;
  // Philox counter word for the noise draw; simulate() sets it to the
  // sensor's list position.
  std::uint32_t random_stream = standalone::fine_sun_sensor;
  std::uint64_t seed = 0, random_tick = 0;
  omni::bias::Bias bias_model;

private:
  V2 measure(const V &sun, const QuatArray &attitude, bool with_bias, bool with_noise);
};
} // namespace omni::hardware::sensors
#endif
