#ifndef GENADCS_HARDWARE_SENSORS_GNSS_HPP
#define GENADCS_HARDWARE_SENSORS_GNSS_HPP

#include "bias_model.hpp"
#include "sensor_stream.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace omni::hardware::sensors {
struct GNSS {
  using V = std::array<double, 3>;
  using V6 = std::array<double, 6>;
  using M3 = std::array<std::array<double, 3>, 3>;
  using M6 = std::array<std::array<double, 6>, 6>;
  using M63 = std::array<std::array<double, 3>, 6>;

  GNSS(M6 noise, V6 bias, bool estimate_bias = false);
  V6 noiseless_biasfree_measurement(const V &position_inertial,
                                    const V &velocity_inertial) const;
  V6 noiseless_biased_measurement(const V &position_inertial,
                                  const V &velocity_inertial) const;
  V6 noisy_biasfree_measurement(const V &position_inertial,
                                const V &velocity_inertial);
  V6 noisy_biased_measurement(const V &position_inertial,
                              const V &velocity_inertial);
  /// Replace the constant bias by a model (drift, random walk, bounds, scale
  /// factor). A scalar model is repeated per axis; `bias` becomes its value.
  void set_bias_model(const omni::bias::Bias &model);
  /// Advance `bias` by the model over @p elapsed_seconds. A null draw uses
  /// the sensor's Philox bias stream.
  void advance_bias(double elapsed_seconds,
                    const std::vector<double> *standard_normal_draw = nullptr);
  M63 jacobian_relative_quaternion() const;
  M63 jacobian_relative_mrp() const;
  M63 jacobian_relative_angle_vector() const;
  M63 jacobian_position() const;
  M63 jacobian_velocity() const;
  M6 jacobian_bias() const;
  bool availability() const;

  M6 noise{}, noise_cholesky{};
  V6 bias{};
  bool enabled = true;
  bool estimate_bias = false;
  // Philox counter word for the noise draw; simulate() sets it to the
  // sensor's list position.
  std::uint32_t random_stream = standalone::gnss;
  std::uint64_t seed = 0, random_tick = 0;
  omni::bias::Bias bias_model;

private:
  V6 measure(const V &position_inertial, const V &velocity_inertial,
             bool with_bias, bool with_noise);
};
} // namespace omni::hardware::sensors
#endif
