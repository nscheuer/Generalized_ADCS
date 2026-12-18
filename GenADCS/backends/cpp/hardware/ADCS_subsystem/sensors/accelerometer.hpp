#ifndef GENADCS_HARDWARE_SENSORS_ACCELEROMETER_HPP
#define GENADCS_HARDWARE_SENSORS_ACCELEROMETER_HPP

#include "bias_model.hpp"
#include "sensor_stream.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace omni::hardware::sensors {
struct Accelerometer {
  using V = std::array<double, 3>;
  using QuatArray = std::array<double, 4>;
  using M = std::array<std::array<double, 3>, 3>;

  Accelerometer(V position, QuatArray orientation, QuatArray misalignment, double saturation,
                M noise, V bias, bool estimate_bias = false);
  V noiseless_biasfree_measurement(const V &acceleration, const V &gravity,
                                   const QuatArray &attitude) const;
  V noiseless_biased_measurement(const V &acceleration, const V &gravity,
                                 const QuatArray &attitude) const;
  V noisy_biasfree_measurement(const V &acceleration, const V &gravity, const QuatArray &attitude);
  V noisy_biased_measurement(const V &acceleration, const V &gravity, const QuatArray &attitude);
  /// Replace the constant bias by a model (drift, random walk, bounds, scale
  /// factor). A scalar model is repeated per axis; `bias` becomes its value.
  void set_bias_model(const omni::bias::Bias &model);
  /// Advance `bias` by the model over @p elapsed_seconds. A null draw uses
  /// the sensor's Philox bias stream.
  void advance_bias(double elapsed_seconds,
                    const std::vector<double> *standard_normal_draw = nullptr);
  M jacobian_relative_quaternion(const V &acceleration, const V &gravity, const QuatArray &attitude,
                                 const QuatArray &delta) const;
  M jacobian_relative_mrp(const V &acceleration, const V &gravity, const QuatArray &attitude,
                          const V &delta) const;
  M jacobian_relative_angle_vector(const V &acceleration, const V &gravity,
                                   const QuatArray &attitude, const V &delta) const;
  M jacobian_bias() const;
  bool availability() const;

  V position{};
  QuatArray orientation{};
  QuatArray misalignment{};
  double saturation_value;
  M noise{};
  M noise_cholesky{};
  V bias{};
  bool enabled = true;
  bool estimate_bias = false;
  // Philox counter word for the noise draw; simulate() sets it to the
  // sensor's list position.
  std::uint32_t random_stream = standalone::accelerometer;
  std::uint64_t seed = 0;
  std::uint64_t random_tick = 0;
  omni::bias::Bias bias_model;

private:
  V measure(const V &acceleration, const V &gravity, const QuatArray &attitude, bool with_bias,
            bool with_noise);
  V specific_force(const V &acceleration, const V &gravity) const;
  V body_force(const V &acceleration, const V &gravity, const QuatArray &attitude) const;
  M mounted(const M &body_jacobian) const;
};
} // namespace omni::hardware::sensors

#endif
