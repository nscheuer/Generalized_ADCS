#include "bias.hpp"
#include "fixed_bias.hpp"
#include "linear_drift.hpp"
#include "random_walk_bias.hpp"
#include "scale_factor_error.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      std::cerr << "CHECK failed at " << __FILE__ << ':' << __LINE__           \
                << ": " #condition << '\n';                                    \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

using omni::bias::Bias;
using omni::bias::Vector;

namespace {
constexpr std::size_t STREAMS = 4000; // independent components per test

double mean(const Vector &x) {
  double sum = 0.0;
  for (double value : x) {
    sum += value;
  }
  return sum / static_cast<double>(x.size());
}
double variance(const Vector &x) {
  const double m = mean(x);
  double sum = 0.0;
  for (double value : x) {
    sum += (value - m) * (value - m);
  }
  return sum / static_cast<double>(x.size() - 1);
}
Vector walk_end(double sigma, double dt, int steps, std::uint64_t seed) {
  Bias model(Vector(STREAMS, 0.0), {sigma});
  for (int k = 0; k < steps; ++k) {
    model.advance(dt, seed);
  }
  return model.bias();
}

// Drift, random walk, bounds and scale factor against closed-form values.
void bias_model_record() {
  const omni::bias::FixedBias fixed(1e-3);
  CHECK(fixed.bias()[0] == 1e-3 && fixed.std_bias()[0] == 0.0);
  CHECK(fixed.drift_rate()[0] == 0.0 && fixed.scale_factor_error()[0] == 0.0);
  const omni::bias::LinearDrift drift(2e-6, 5e-4);
  CHECK(drift.bias()[0] == 5e-4 && drift.drift_rate()[0] == 2e-6);
  CHECK(drift.std_bias()[0] == 0.0 && drift.scale_factor_error()[0] == 0.0);
  const omni::bias::RandomWalkBias random_walk(3e-5, -1e-3);
  CHECK(random_walk.bias()[0] == -1e-3 && random_walk.std_bias()[0] == 3e-5);
  CHECK(random_walk.drift_rate()[0] == 0.0);
  const omni::bias::ScaleFactorError scale(0.02);
  CHECK(scale.scale_factor_error()[0] == 0.02 && scale.bias()[0] == 0.0);
  CHECK(static_cast<bool>(fixed) && static_cast<bool>(drift));
  CHECK(static_cast<bool>(random_walk) && static_cast<bool>(scale));
  CHECK(!static_cast<bool>(Bias()));
  CHECK(!fixed.varies() && !scale.varies());
  CHECK(drift.varies() && random_walk.varies());

  // 1 + 0.25*4 + 0.5*2*1 = 3; -2 + 2*2*(-1) = -6 -> clamped to -3;
  // 0.5 - 1*4 = -3.5.
  const Vector advanced = omni::bias::advance_bias(
      {1.0, -2.0, 0.5}, {0.25, 0.0, -1.0}, {0.5, 2.0, 0.0},
      {-10.0, -3.0, -10.0}, {10.0, 10.0, 10.0}, 4.0, {1.0, -1.0, 7.0});
  CHECK(std::abs(advanced[0] - 3.0) < 1e-15);
  CHECK(advanced[1] == -3.0);
  CHECK(std::abs(advanced[2] + 3.5) < 1e-15);

  // Linear drift after K steps is initial + rate * K * dt.
  omni::bias::LinearDrift stepped(2e-6, 1e-3);
  for (int k = 0; k < 1000; ++k) {
    stepped.advance(0.25);
  }
  CHECK(std::abs(stepped.bias()[0] - (1e-3 + 2e-6 * 250.0)) < 1e-12);
  stepped.advance(0.0);
  stepped.advance(-1.0);
  CHECK(std::abs(stepped.bias()[0] - (1e-3 + 2e-6 * 250.0)) < 1e-12);

  // Random walk: mean 0 and variance sigma^2 t, at t/2 and t, for two steps.
  const double sigma = 3e-5, total = 80.0;
  const double tolerance = 5.0 * std::sqrt(2.0 / (STREAMS - 1));
  const Vector half = walk_end(sigma, 2.0, 20, 11);
  const Vector full = walk_end(sigma, 2.0, 40, 11);
  const Vector fine = walk_end(sigma, 0.5, 160, 22);
  CHECK(std::abs(variance(half) / (sigma * sigma * total / 2) - 1) < tolerance);
  CHECK(std::abs(variance(full) / (sigma * sigma * total) - 1) < tolerance);
  CHECK(std::abs(variance(fine) / (sigma * sigma * total) - 1) < tolerance);
  CHECK(std::abs(mean(full)) < 5.0 * sigma * std::sqrt(total / STREAMS));

  // Successive increments are uncorrelated.
  Bias pair(Vector(STREAMS, 0.0), {1.0});
  pair.advance(1.0, 31);
  const Vector first = pair.bias();
  pair.advance(1.0, 31);
  Vector second(STREAMS);
  double covariance = 0.0;
  for (std::size_t i = 0; i < STREAMS; ++i) {
    second[i] = pair.bias()[i] - first[i];
  }
  const double m1 = mean(first), m2 = mean(second);
  for (std::size_t i = 0; i < STREAMS; ++i) {
    covariance += (first[i] - m1) * (second[i] - m2);
  }
  covariance /= static_cast<double>(STREAMS - 1);
  CHECK(std::abs(covariance / std::sqrt(variance(first) * variance(second))) <
        5.0 / std::sqrt(static_cast<double>(STREAMS)));

  // Bounds are never exceeded, and both are reached by this walk.
  Bias bounded(Vector(STREAMS, 0.0), {1.0}, {-0.5}, {0.75});
  bounded.set_drift_rate({0.05});
  double low = 0.0, high = 0.0;
  for (int k = 0; k < 50; ++k) {
    bounded.advance(1.0, 41);
    for (double value : bounded.bias()) {
      CHECK(value >= -0.5 && value <= 0.75);
      low = std::min(low, value);
      high = std::max(high, value);
    }
  }
  CHECK(low == -0.5 && high == 0.75);

  // Broadcasting carries every field; apply is (1 + f) value + bias.
  Bias model({1.0}, {2.0}, {-3.0}, {4.0});
  model.set_drift_rate({5.0});
  model.set_scale_factor_error({6.0});
  const Bias wide = model.broadcast_to(3);
  CHECK(wide.bias().size() == 3 && wide.bias()[2] == 1.0);
  CHECK(wide.std_bias()[2] == 2.0 && wide.lower_bounds()[2] == -3.0);
  CHECK(wide.upper_bounds()[2] == 4.0 && wide.drift_rate()[2] == 5.0);
  CHECK(wide.scale_factor_error()[2] == 6.0);
  Bias gain({0.1, -0.2});
  gain.set_scale_factor_error({0.01, -0.02});
  const Vector applied = gain.apply({10.0, 20.0});
  CHECK(std::abs(applied[0] - (1.01 * 10.0 + 0.1)) < 1e-14);
  CHECK(std::abs(applied[1] - (0.98 * 20.0 - 0.2)) < 1e-14);
}
} // namespace

int main() {
  bias_model_record();
  Bias bias({1.0, -2.0}, {0.5, 2.0}, {-1.0, -3.0}, {2.0, 3.0});
  CHECK(static_cast<bool>(bias));
  const auto covariance = bias.process_covariance(4.0);
  CHECK(covariance.size() == 2 && covariance[0].size() == 2);
  CHECK(covariance[0][0] == 1.0 && covariance[1][1] == 16.0);
  CHECK(covariance[0][1] == 0.0);
  const auto applied = bias.apply({2.0, 5.0});
  CHECK(applied[0] == 3.0 && applied[1] == 3.0);

  bias.set_last_bias_time(10.0);
  bias.update(11.0, 4.0, {1.0, -1.0});
  CHECK(bias.bias()[0] == 2.0);
  CHECK(bias.bias()[1] == -3.0); // Clamped to the configured lower bound.
  CHECK(bias.last_bias_time() == 11.0);
  bias.update(11.0, 4.0, {-1.0, 1.0});
  CHECK(bias.bias()[0] == 2.0); // Duplicate timestamps do not advance the walk.

  const auto broadcast = Bias({0.25}).broadcast_to(3);
  CHECK(broadcast.bias().size() == 3 && broadcast.bias()[2] == 0.25);
  bool rejected = false;
  try {
    (void)Bias({1.0, 2.0}).broadcast_to(3);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    (void)bias.process_covariance(-1.0);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    (void)bias.apply({1.0});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  CHECK(std::abs(bias.process_psd()[1][1] - 4.0) < 1e-12);

  // 0.2.2 rejected a sensor gain 1 + f that is not positive and finite.
  for (double fraction : {-1.0, -1.5, std::nan(""), HUGE_VAL}) {
    rejected = false;
    try {
      bias.set_scale_factor_error({0.0, fraction});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    CHECK(rejected);
    rejected = false;
    try {
      (void)omni::bias::ScaleFactorError(fraction);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    CHECK(rejected);
  }
  CHECK(omni::bias::ScaleFactorError(-0.999).scale_factor_error()[0] == -0.999);
  for (double rate : {std::nan(""), HUGE_VAL, -HUGE_VAL}) {
    rejected = false;
    try {
      (void)omni::bias::LinearDrift(rate);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    CHECK(rejected);
  }
}
