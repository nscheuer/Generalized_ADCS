// Native tests of the coarse Sun sensor pair (GenADCS 0.2.2's SunPair).
// Expected values are the signed cosine law k (a . s) worked by hand, with
// k = 0.3 on the +axis hemisphere and 0.2 on the -axis one.
#include "coarse_sun_sensor_pair.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

using omni::hardware::sensors::CoarseSunSensorPair;
using V = CoarseSunSensorPair::V;
using Q = CoarseSunSensorPair::Q;

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)

namespace {
const Q identity{{1, 0, 0, 0}};
const double half = std::sqrt(0.5);
// 90 degrees about z. Its matrix maps x to y (checked against the coarse Sun
// sensor tests), so a sensor x axis is body -y and the inertial -y is body x.
const Q turn_z{{half, 0, 0, half}};

CoarseSunSensorPair pair_sensor(double bias = 0.0, double variance = 1e-4,
                              Q misalignment = identity) {
  return {{{0, 0, 0}}, identity, misalignment, {{2, 0, 0}},
          {{0.3, 0.2}}, variance, bias};
}
bool close(double a, double b, double tol = 1e-12) {
  return std::abs(a - b) < tol;
}

void hand_table() {
  auto s = pair_sensor();
  CHECK(close(s.axis[0], 1.0)); // normalised
  const double c60 = 0.5, s60 = std::sqrt(0.75);
  CHECK(close(s.noiseless_biasfree_measurement({{7, 0, 0}}, identity), 0.3));
  CHECK(close(s.noiseless_biasfree_measurement({{-7, 0, 0}}, identity), -0.2));
  CHECK(close(s.noiseless_biasfree_measurement({{0, 7, 0}}, identity), 0.0));
  CHECK(close(s.noiseless_biasfree_measurement({{c60, s60, 0}}, identity),
              0.15));
  CHECK(close(s.noiseless_biasfree_measurement({{-c60, s60, 0}}, identity),
              -0.1));
  // No Sun vector gives no signal rather than NaN.
  CHECK(s.noiseless_biasfree_measurement({{0, 0, 0}}, identity) == 0.0);
  // Attitude: the inertial -y is body +x under a 90 degree turn about z.
  CHECK(close(s.noiseless_biasfree_measurement({{0, -1, 0}}, turn_z), 0.3));
  // Misalignment: the sensor x axis is body -y.
  auto mis = pair_sensor(0.0, 1e-4, turn_z);
  CHECK(close(mis.noiseless_biasfree_measurement({{0, -1, 0}}, identity),
              0.3));
  CHECK(close(mis.noiseless_biasfree_measurement({{0, 1, 0}}, identity),
              -0.2));
}

void bias_and_scale_factor() {
  auto s = pair_sensor(0.01);
  CHECK(close(s.noiseless_biased_measurement({{1, 0, 0}}, identity), 0.31));
  // A negative reading stays negative: no clipping at zero.
  CHECK(close(s.noiseless_biased_measurement({{-1, 0, 0}}, identity), -0.19));
  CHECK(close(s.noiseless_biasfree_measurement({{1, 0, 0}}, identity), 0.3));
  omni::bias::Bias model({0.01});
  model.set_scale_factor_error({0.1});
  s.set_bias_model(model);
  // (1 + f) h + b with h = 0.15 at 60 degrees.
  CHECK(close(s.noiseless_biased_measurement({{0.5, std::sqrt(0.75), 0}},
                                             identity),
              1.1 * 0.15 + 0.01));
  CHECK(close(s.noiseless_biased_measurement({{-1, 0, 0}}, identity),
              1.1 * -0.2 + 0.01));
  CHECK(s.jacobian_bias() == 1.0);
}

void noise_is_not_clipped() {
  auto s = pair_sensor(0.0, 1e-2);
  s.seed = 11;
  int negative = 0, n = 2000;
  double sum = 0, sum2 = 0;
  for (int i = 0; i < n; ++i) {
    const double value = s.noisy_biased_measurement({{0, 1, 0}}, identity);
    negative += value < 0;
    sum += value;
    sum2 += value * value;
  }
  const double mean = sum / n, std = std::sqrt(sum2 / n - mean * mean);
  CHECK(std::abs(mean) < 5 * 0.1 / std::sqrt(n));
  CHECK(std::abs(std / 0.1 - 1) < 0.05);
  CHECK(negative > 0.45 * n && negative < 0.55 * n);
}

void jacobians_availability_and_information() {
  auto s = pair_sensor();
  // Closed form at zero error: -k a^T [s x].
  const V lit{{0.6, 0, 0.8}}, dark{{-0.6, 0, 0.8}};
  const auto ja = s.jacobian_relative_angle_vector(lit, identity, {{0, 0, 0}});
  const auto jq = s.jacobian_relative_quaternion(lit, identity, identity);
  const auto jm = s.jacobian_relative_mrp(lit, identity, {{0, 0, 0}});
  const double expected[] = {0, 0.3 * 0.8, 0};
  for (int i = 0; i < 3; ++i) {
    CHECK(close(ja[i], expected[i]));
    CHECK(close(jq[i], 2 * expected[i]));
    CHECK(close(jm[i], 4 * expected[i]));
  }
  const auto jd = s.jacobian_relative_angle_vector(dark, identity, {{0, 0, 0}});
  CHECK(close(jd[0], 0) && close(jd[1], 0.2 * 0.8) && close(jd[2], 0));
  CHECK(s.availability(lit, identity, true));
  CHECK(!s.availability(lit, identity, false));
  CHECK(!s.availability({{0, 0, 0}}, identity, true));
  s.enabled = false;
  CHECK(!s.availability(lit, identity, true));
  s.enabled = true;
  // k^2 / var (a x s)(a x s)^T with a x s = (0, -0.8, 0).
  const auto info = s.fisher_information_matrix(lit, identity);
  CHECK(close(info[1][1], 0.09 / 1e-4 * 0.64, 1e-9));
  CHECK(close(info[0][0], 0) && close(info[2][2], 0) && close(info[0][1], 0));
  const auto info_dark = s.fisher_information_matrix(dark, identity);
  CHECK(close(info_dark[1][1], 0.04 / 1e-4 * 0.64, 1e-9));
  CHECK(s.fisher_information_matrix(lit, identity, false)[1][1] == 0.0);
}

void constructor_validation() {
  auto rejects = [](auto make) {
    try {
      make();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  CHECK(rejects([] {
    return CoarseSunSensorPair({{0, 0, 0}}, identity, identity, {{0, 0, 0}},
                               0.3, 1e-4, 0.0);
  }));
  CHECK(rejects([] {
    return CoarseSunSensorPair({{0, 0, 0}}, identity, identity, {{1, 0, 0}},
                               CoarseSunSensorPair::Gains{{0.3, 0.0}}, 1e-4,
                               0.0);
  }));
  CHECK(rejects([] {
    return CoarseSunSensorPair({{0, 0, 0}}, identity, identity, {{1, 0, 0}},
                               0.3, 0.0, 0.0);
  }));
  const CoarseSunSensorPair scalar({{0, 0, 0}}, identity, identity,
                                   {{1, 0, 0}}, 0.3, 1e-4, 0.0);
  CHECK(scalar.sensitivity[0] == 0.3 && scalar.sensitivity[1] == 0.3);
  CHECK(close(scalar.noise_std, 1e-2));
}
} // namespace

int main() {
  hand_table();
  bias_and_scale_factor();
  noise_is_not_clipped();
  jacobians_availability_and_information();
  constructor_validation();
  return 0;
}
