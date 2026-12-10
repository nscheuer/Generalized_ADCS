// The simulation sampler advances each sensor's truth bias once per tick.
#include "propagation/coupled_propagators/sensor_sampling.hpp"
#include "bias/linear_drift.hpp"
#include "bias/random_walk_bias.hpp"
#include "bias/scale_factor_error.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omni::propagation;
using omni::hardware::sensors::GNSS;
using omni::hardware::sensors::Gyroscope;

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)

namespace {
constexpr int WALKS = 400; // random-walk gyroscopes, three axes each
constexpr int TICKS = 50;
constexpr double INTERVAL = 0.5, SIGMA = 1e-5, RATE = 2e-6, START = 1e-3,
                 GAIN = 0.01;

Gyroscope gyroscope() {
  // Noise of 1e-12 rad/s (1 sigma) is far below every checked tolerance.
  return {{{0, 0, 0}},
          {{1, 0, 0, 0}},
          {{1, 0, 0, 0}},
          100.0,
          {{{{1e-24, 0, 0}}, {{0, 1e-24, 0}}, {{0, 0, 1e-24}}}},
          {{0, 0, 0}}};
}

std::vector<omni::hardware::Sensor> devices(bool with_gnss) {
  std::vector<omni::hardware::Sensor> sensors;
  auto drifting = gyroscope();
  drifting.set_bias_model(omni::bias::LinearDrift(RATE, START));
  sensors.emplace_back(drifting);
  auto scaled = gyroscope();
  scaled.set_bias_model(omni::bias::ScaleFactorError(GAIN));
  sensors.emplace_back(scaled);
  for (int i = 0; i < WALKS; ++i) {
    auto walking = gyroscope();
    walking.set_bias_model(omni::bias::RandomWalkBias(SIGMA));
    sensors.emplace_back(walking);
  }
  if (with_gnss) {
    GNSS::M6 covariance{};
    for (int i = 0; i < 6; ++i) {
      covariance[i][i] = 1.0;
    }
    GNSS gnss(covariance, {{0, 0, 0, 0, 0, 0}});
    gnss.set_bias_model(omni::bias::RandomWalkBias(1.0));
    sensors.emplace_back(gnss);
  }
  return sensors;
}

// Error rows (reading minus clean) of every gyroscope at every tick.
std::vector<Eigen::MatrixXd> run(std::uint64_t seed, bool with_gnss,
                                 bool disable_drifting = false) {
  Runtime runtime;
  SensorSampler sampler(runtime, devices(with_gnss), 2461000.5, seed);
  if (disable_drifting) {
    sampler.set_enabled({false});
  }
  Vector state = Vector::Zero(13);
  state[0] = 1.0;
  state.segment<3>(4) << 0.01, -0.02, 0.03;
  state[7] = 7.0e6;
  state[11] = 7500.0;
  std::vector<Eigen::MatrixXd> errors;
  for (int tick = 0; tick <= TICKS; ++tick) {
    auto rows = sampler.allocate(1);
    if (disable_drifting && tick == TICKS) {
      sampler.set_enabled({true});
    }
    sampler.sample(state, tick * INTERVAL, static_cast<std::uint64_t>(tick),
                   rows, 0);
    errors.push_back(rows["gyroscope_reading"] - rows["gyroscope_clean"]);
  }
  return errors;
}
} // namespace

int main() {
  const auto errors = run(7, false);
  // Linear drift: initial value at the first sample, then rate * time.
  for (int tick = 0; tick <= TICKS; ++tick) {
    for (int axis = 0; axis < 3; ++axis) {
      CHECK(std::abs(errors[tick](0, axis) -
                     (START + RATE * tick * INTERVAL)) < 1e-10);
    }
  }
  // Scale factor: reading - clean = f * rate on a rotating spacecraft.
  const double rate[3] = {0.01, -0.02, 0.03};
  for (int axis = 0; axis < 3; ++axis) {
    CHECK(std::abs(errors[TICKS](0, 3 + axis) - GAIN * rate[axis]) < 1e-10);
  }
  // Random walk: the first sample is the initial bias, per-tick increments
  // have variance sigma^2 * interval and the end value sigma^2 * T.
  const int count = 3 * WALKS;
  double increments = 0.0, end = 0.0;
  for (int k = 0; k < count; ++k) {
    CHECK(std::abs(errors[0](0, 6 + k)) < 1e-10);
    end += errors[TICKS](0, 6 + k) * errors[TICKS](0, 6 + k);
    for (int tick = 1; tick <= TICKS; ++tick) {
      const double step = errors[tick](0, 6 + k) - errors[tick - 1](0, 6 + k);
      increments += step * step;
    }
  }
  const double step_variance = increments / (count * TICKS);
  const double end_variance = end / count;
  CHECK(std::abs(step_variance / (SIGMA * SIGMA * INTERVAL) - 1.0) <
        5.0 * std::sqrt(2.0 / (count * TICKS)));
  CHECK(std::abs(end_variance / (SIGMA * SIGMA * INTERVAL * TICKS) - 1.0) <
        5.0 * std::sqrt(2.0 / count));

  // Same seed repeats the walk, another seed does not, and adding a sensor
  // leaves the existing sensors' walks unchanged.
  const auto repeat = run(7, false), other = run(8, false),
             extended = run(7, true);
  CHECK(repeat[TICKS] == errors[TICKS]);
  CHECK(extended[TICKS] == errors[TICKS]);
  CHECK(std::abs(other[TICKS](0, 6) - errors[TICKS](0, 6)) > 1e-9);

  // A disabled sensor keeps drifting: re-enabled at the last tick it reads
  // the same bias as a sensor that was never disabled.
  const auto disabled = run(7, false, true);
  CHECK(std::isnan(disabled[TICKS - 1](0, 0)));
  CHECK(std::abs(disabled[TICKS](0, 0) - errors[TICKS](0, 0)) < 1e-10);
}
