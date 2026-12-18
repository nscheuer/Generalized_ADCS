// Sensors with a bias model read (1 + f) h + b and advance b in closed form.
#include "hardware/ADCS_subsystem/sensors/accelerometer.hpp"
#include "hardware/ADCS_subsystem/sensors/coarse_sun_sensor.hpp"
#include "hardware/ADCS_subsystem/sensors/fine_earth_sensor.hpp"
#include "hardware/ADCS_subsystem/sensors/fine_sun_sensor.hpp"
#include "hardware/ADCS_subsystem/sensors/gnss.hpp"
#include "hardware/ADCS_subsystem/sensors/gyroscope.hpp"
#include "hardware/ADCS_subsystem/sensors/magnetometer.hpp"
#include "bias/fixed_bias.hpp"
#include "bias/linear_drift.hpp"
#include "bias/random_walk_bias.hpp"
#include "bias/scale_factor_error.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omni::hardware::sensors;
using omni::bias::Bias;

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)

namespace {
using V = std::array<double, 3>;
using QuatArray = std::array<double, 4>;
using M = std::array<std::array<double, 3>, 3>;
const QuatArray identity{{1, 0, 0, 0}};
const M noise{{{{1e-8, 0, 0}}, {{0, 1e-8, 0}}, {{0, 0, 1e-8}}}};

bool close(double a, double b, double relative = 1e-14) {
  return std::abs(a - b) <= relative * std::max(1.0, std::abs(b));
}
Gyroscope gyroscope(double limit = 100.0) {
  return {{{0, 0, 0}}, identity, identity, limit, noise, {{0, 0, 0}}};
}

void gyroscope_reads_scaled_rate_plus_bias() {
  const V rate{{0.1, -0.2, 0.3}}, offset{{0.01, -0.02, 0.03}},
      gain{{0.01, 0.0, -0.02}};
  Bias model({offset[0], offset[1], offset[2]});
  model.set_scale_factor_error({gain[0], gain[1], gain[2]});
  auto sensor = gyroscope();
  sensor.set_bias_model(model);
  const V biased = sensor.noiseless_biased_measurement(rate);
  const V clean = sensor.noiseless_biasfree_measurement(rate);
  for (int i = 0; i < 3; ++i) {
    CHECK(close(biased[i], (1.0 + gain[i]) * rate[i] + offset[i]));
    CHECK(clean[i] == rate[i]);
    CHECK(sensor.bias[i] == offset[i]);
  }

  // Saturation applies to the scaled value: 1.1 * 0.24 = 0.264 > 0.25.
  auto limited = gyroscope(0.25);
  limited.set_bias_model(omni::bias::ScaleFactorError(0.1));
  const V saturated =
      limited.noiseless_biased_measurement({{0.24, -0.24, 0.1}});
  CHECK(saturated[0] == 0.25 && saturated[1] == -0.25);
  CHECK(close(saturated[2], 0.11));
  CHECK(limited.noiseless_biasfree_measurement({{0.24, -0.24, 0.1}})[0] ==
        0.24);
}

void advance_bias_is_drift_plus_scaled_draw() {
  Bias model({1e-3, 2e-3, 3e-3}, {1e-5, 2e-5, 0.0});
  model.set_drift_rate({0.0, 1e-6, -2e-6});
  auto sensor = gyroscope();
  sensor.set_bias_model(model);
  const std::vector<double> draw{0.5, -1.5, 3.0};
  sensor.advance_bias(4.0, &draw);
  const V expected{{1e-3 + 1e-5 * 2.0 * 0.5,
                    2e-3 + 1e-6 * 4.0 + 2e-5 * 2.0 * -1.5,
                    3e-3 - 2e-6 * 4.0}};
  const V reading = sensor.noiseless_biased_measurement({{0, 0, 0}});
  for (int i = 0; i < 3; ++i) {
    CHECK(close(sensor.bias[i], expected[i]));
    CHECK(close(reading[i], expected[i]));
  }
  CHECK(model.bias()[0] == 1e-3); // the sensor owns a copy

  Magnetometer magnetometer({{0, 0, 0}}, identity, identity, 1.0, noise,
                            {{0, 0, 0}});
  magnetometer.set_bias_model(omni::bias::LinearDrift(2e-9, 1e-7));
  for (int k = 0; k < 100; ++k) {
    magnetometer.advance_bias(0.5);
  }
  for (double value : magnetometer.bias) {
    CHECK(std::abs(value - (1e-7 + 2e-9 * 50.0)) < 1e-18);
  }

  Accelerometer accelerometer({{0, 0, 0}}, identity, identity, 100.0, noise,
                              {{0, 0, 0}});
  accelerometer.set_bias_model(omni::bias::RandomWalkBias(1e-4, 5e-3));
  const std::vector<double> normals{1.0, 0.0, -2.0};
  accelerometer.advance_bias(9.0, &normals);
  for (int i = 0; i < 3; ++i) {
    CHECK(close(accelerometer.bias[i], 5e-3 + 1e-4 * 3.0 * normals[i]));
  }
}

void constant_vector_and_fixed_bias_are_identical() {
  const V rate{{0.1, -0.2, 0.3}};
  Gyroscope vector({{0, 0, 0}}, identity, identity, 100.0, noise,
                   {{1e-3, 1e-3, 1e-3}});
  auto fixed = gyroscope();
  fixed.set_bias_model(omni::bias::FixedBias(1e-3));
  CHECK(vector.noiseless_biased_measurement(rate) ==
        fixed.noiseless_biased_measurement(rate));
  CHECK(vector.noisy_biased_measurement(rate) ==
        fixed.noisy_biased_measurement(rate));
  vector.advance_bias(10.0);
  CHECK(vector.bias == (V{{1e-3, 1e-3, 1e-3}}));
}

void vector_sensors_scale_the_sensor_frame_value() {
  const V field{{2e-5, -1e-5, 3e-5}};
  Bias model({1e-7, 2e-7, -3e-7});
  model.set_scale_factor_error({0.02});
  Magnetometer magnetometer({{0, 0, 0}}, identity, identity, 1.0, noise,
                            {{0, 0, 0}});
  magnetometer.set_bias_model(model);
  const V measured = magnetometer.noiseless_biased_measurement(field, identity);
  for (int i = 0; i < 3; ++i) {
    CHECK(close(measured[i], 1.02 * field[i] + model.bias()[i]));
  }

  const V acceleration{{0.1, 0.2, -9.0}}, gravity{{0.0, 0.0, -9.8}};
  Bias offset({0.01});
  offset.set_scale_factor_error({-0.05});
  Accelerometer accelerometer({{0, 0, 0}}, identity, identity, 100.0, noise,
                              {{0, 0, 0}});
  accelerometer.set_bias_model(offset);
  const V force = accelerometer.noiseless_biased_measurement(
      acceleration, gravity, identity);
  for (int i = 0; i < 3; ++i) {
    CHECK(close(force[i], 0.95 * (acceleration[i] - gravity[i]) + 0.01));
  }
}

void coarse_sun_sensor_scales_the_cosine_response() {
  const V sun{{0.5, 0.0, std::sqrt(3.0) / 2.0}}; // 30 deg off the +Z normal
  const double ideal = 2.0 * std::sqrt(3.0) / 2.0;
  auto make = [](double saturation) {
    return CoarseSunSensor({{0, 0, 0}}, identity, identity, {{0, 0, 1}}, 2.0,
                           saturation, 1e-8, 0.0, std::acos(-1.0) / 2);
  };
  Bias model({0.05});
  model.set_scale_factor_error({0.1});
  auto sensor = make(10.0);
  sensor.set_bias_model(model);
  CHECK(sensor.bias == 0.05);
  CHECK(close(sensor.noiseless_biasfree_measurement(sun, identity), ideal));
  CHECK(close(sensor.noiseless_biased_measurement(sun, identity),
              1.1 * ideal + 0.05));
  auto limited = make(1.8);
  limited.set_bias_model(omni::bias::ScaleFactorError(0.1));
  CHECK(limited.noiseless_biased_measurement(sun, identity) == 1.8);
  auto drifting = make(10.0);
  drifting.set_bias_model(omni::bias::LinearDrift(0.01, 0.05));
  drifting.advance_bias(4.0);
  CHECK(close(drifting.bias, 0.09));
}

template <typename Fine> void fine_direction_sensor_scales_both_angles() {
  const std::array<std::array<double, 2>, 2> covariance{
      {{{1e-10, 0}}, {{0, 1e-10}}}};
  Fine sensor({{0, 0, 0}}, identity, identity, covariance, {{0, 0}},
              {{1.0, 1.0}});
  const V direction{{0.1, -0.2, 1.0}};
  const auto ideal = sensor.noiseless_biasfree_measurement(direction, identity);
  CHECK(std::abs(ideal[0]) > 0.05 && std::abs(ideal[1]) > 0.05);
  Bias model({1e-3, -2e-3});
  model.set_scale_factor_error({0.01, -0.03});
  sensor.set_bias_model(model);
  const auto biased = sensor.noiseless_biased_measurement(direction, identity);
  CHECK(close(biased[0], 1.01 * ideal[0] + 1e-3));
  CHECK(close(biased[1], 0.97 * ideal[1] - 2e-3));
}

void gnss_scales_position_and_velocity() {
  GNSS::M6 covariance{};
  for (int i = 0; i < 6; ++i) {
    covariance[i][i] = 1.0;
  }
  GNSS sensor(covariance, {{0, 0, 0, 0, 0, 0}});
  const std::vector<double> offset{5.0, -5.0, 2.0, 0.01, 0.02, -0.03};
  Bias model(offset);
  model.set_drift_rate({1e-3});
  model.set_scale_factor_error({1e-6});
  sensor.set_bias_model(model);
  const V position{{7.0e6, -1.0e5, 2.0e5}}, velocity{{10.0, 7.5e3, -20.0}};
  const auto reading = sensor.noiseless_biased_measurement(position, velocity);
  for (int i = 0; i < 6; ++i) {
    const double ideal = i < 3 ? position[i] : velocity[i - 3];
    CHECK(close(reading[i], (1.0 + 1e-6) * ideal + offset[i]));
  }
  const std::vector<double> zeros(6, 0.0);
  sensor.advance_bias(100.0, &zeros);
  for (int i = 0; i < 6; ++i) {
    CHECK(close(sensor.bias[i], offset[i] + 0.1));
  }
}

void models_are_sized_when_adopted() {
  auto sensor = gyroscope();
  sensor.set_bias_model(omni::bias::LinearDrift(1e-6));
  CHECK(sensor.bias_model.drift_rate().size() == 3);
  std::string message;
  try {
    sensor.set_bias_model(Bias({1.0, 2.0}));
  } catch (const std::invalid_argument &error) {
    message = error.what();
  }
  CHECK(message == "Gyroscope bias model has 2 entries for a 3-output sensor");
  const std::array<std::array<double, 2>, 2> covariance{
      {{{1e-10, 0}}, {{0, 1e-10}}}};
  FineEarthSensor earth({{0, 0, 0}}, identity, identity, covariance, {{0, 0}},
                        {{1.0, 1.0}});
  message.clear();
  try {
    earth.set_bias_model(Bias({1.0, 2.0, 3.0}));
  } catch (const std::invalid_argument &error) {
    message = error.what();
  }
  CHECK(message ==
        "FineEarthSensor bias model has 3 entries for a 2-output sensor");
}
} // namespace

int main() {
  gyroscope_reads_scaled_rate_plus_bias();
  advance_bias_is_drift_plus_scaled_draw();
  constant_vector_and_fixed_bias_are_identical();
  vector_sensors_scale_the_sensor_frame_value();
  coarse_sun_sensor_scales_the_cosine_response();
  fine_direction_sensor_scales_both_angles<FineSunSensor>();
  fine_direction_sensor_scales_both_angles<FineEarthSensor>();
  gnss_scales_position_and_velocity();
  models_are_sized_when_adopted();
}
