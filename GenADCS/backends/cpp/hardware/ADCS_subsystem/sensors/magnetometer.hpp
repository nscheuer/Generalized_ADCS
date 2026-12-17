#ifndef GENADCS_HARDWARE_SENSORS_MAGNETOMETER_HPP
#define GENADCS_HARDWARE_SENSORS_MAGNETOMETER_HPP

#include "bias_model.hpp"
#include "sensor_stream.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace omni::hardware::sensors {
struct Magnetometer {
  using V = std::array<double, 3>;
  using Q = std::array<double, 4>;
  using M = std::array<std::array<double, 3>, 3>;

  Magnetometer(V position, Q orientation, Q misalignment,
               double saturation_value, M noise, V bias,
               bool estimate_bias = false);
  V noiseless_biasfree_measurement(const V &field, const Q &attitude) const;
  V noiseless_biased_measurement(const V &field, const Q &attitude) const;
  V noisy_biasfree_measurement(const V &field, const Q &attitude);
  V noisy_biased_measurement(const V &field, const Q &attitude);
  /// Replace the constant bias by a model (drift, random walk, bounds, scale
  /// factor). A scalar model is repeated per axis; `bias` becomes its value.
  void set_bias_model(const omni::bias::Bias &model);
  /// Advance `bias` by the model over @p elapsed_seconds. A null draw uses
  /// the sensor's Philox bias stream.
  void advance_bias(double elapsed_seconds,
                    const std::vector<double> *standard_normal_draw = nullptr);
  M jacobian_bias() const;
  M jacobian_relative_quaternion(const V &field, const Q &attitude,
                                 const Q &delta) const;
  M jacobian_relative_mrp(const V &field, const Q &attitude,
                          const V &delta) const;
  M jacobian_relative_angle_vector(const V &field, const Q &attitude,
                                   const V &delta) const;
  bool availability() const;
  M fisher_information_matrix(const V &field, const Q &attitude,
                              const M &field_covariance) const;

  V position{};
  Q orientation{}, misalignment{};
  double saturation_value;
  M noise{}, noise_cholesky{};
  V bias{};
  bool enabled = true;
  bool estimate_bias = false;
  // Philox counter word for the noise draw; simulate() sets it to the
  // sensor's list position.
  std::uint32_t random_stream = standalone::magnetometer;
  std::uint64_t seed = 0, random_tick = 0;
  omni::bias::Bias bias_model;

private:
  V measure(const V &field, const Q &attitude, bool with_bias, bool with_noise);
  V body_field(const V &field, const Q &attitude) const;
  M mounted(const M &body_jacobian) const;
};
} // namespace omni::hardware::sensors

#endif
