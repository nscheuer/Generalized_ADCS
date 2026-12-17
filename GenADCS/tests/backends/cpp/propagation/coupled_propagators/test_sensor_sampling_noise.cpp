// The simulation sampler keys sensor i's noise at tick t on Philox with
// key = seed and counter = (t, i, block), the layout Python and Rust use.
#include "propagation/coupled_propagators/sensor_sampling.hpp"
#include "helpers/random/philox.hpp"

#include <array>
#include <cmath>
#include <cstdint>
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
constexpr std::uint64_t SEED = 0x0123456789ABCDEFULL;
constexpr int TICKS = 6;
constexpr double INTERVAL = 0.5;
// Gyroscope sigmas at list positions 0, 1 and 3; the GNSS at 2 has sigma 2.
constexpr std::array<double, 4> SIGMA{1e-3, 2e-3, 2.0, 5e-4};

Gyroscope gyroscope(double sigma) {
  const double v = sigma * sigma;
  return {{{0, 0, 0}},
          {{1, 0, 0, 0}},
          {{1, 0, 0, 0}},
          100.0,
          {{{{v, 0, 0}}, {{0, v, 0}}, {{0, 0, v}}}},
          {{0, 0, 0}}};
}

std::vector<omni::hardware::Sensor> devices() {
  GNSS::M6 covariance{};
  for (int i = 0; i < 6; ++i) {
    covariance[i][i] = SIGMA[2] * SIGMA[2];
  }
  std::vector<omni::hardware::Sensor> sensors;
  sensors.emplace_back(gyroscope(SIGMA[0]));
  sensors.emplace_back(gyroscope(SIGMA[1]));
  sensors.emplace_back(GNSS(covariance, {{0, 0, 0, 0, 0, 0}}));
  sensors.emplace_back(gyroscope(SIGMA[3]));
  return sensors;
}

// Normalised errors (reading minus clean, over sigma) per tick:
// gyroscope columns 0-8 and GNSS columns 9-14.
std::vector<std::vector<double>> run(std::uint64_t seed,
                                     const std::vector<bool> &enabled = {}) {
  Runtime runtime;
  SensorSampler sampler(runtime, devices(), 2461000.5, seed);
  if (!enabled.empty()) {
    sampler.set_enabled(enabled);
  }
  Vector state = Vector::Zero(13);
  state[0] = 1.0;
  state.segment<3>(4) << 0.01, -0.02, 0.03;
  state[7] = 7.0e6;
  state[11] = 7500.0;
  std::vector<std::vector<double>> errors;
  for (int tick = 0; tick < TICKS; ++tick) {
    auto rows = sampler.allocate(1);
    sampler.sample(state, tick * INTERVAL, static_cast<std::uint64_t>(tick),
                   rows, 0);
    const Eigen::MatrixXd gyro =
        rows["gyroscope_reading"] - rows["gyroscope_clean"];
    const Eigen::MatrixXd gnss = rows["gnss_reading"] - rows["gnss_clean"];
    std::vector<double> row;
    for (Eigen::Index j = 0; j < gyro.cols(); ++j) {
      row.push_back(gyro(0, j) / SIGMA[j < 3 ? 0 : (j < 6 ? 1 : 3)]);
    }
    for (Eigen::Index j = 0; j < gnss.cols(); ++j) {
      row.push_back(gnss(0, j) / SIGMA[2]);
    }
    errors.push_back(row);
  }
  return errors;
}

bool close(double a, double b, double tolerance = 1e-13) {
  return std::abs(a - b) <= tolerance;
}
// GNSS readings are ~7e6 m, so reading minus clean carries ~1e-9 m of
// rounding (5e-10 after dividing by sigma = 2 m).
constexpr double GNSS_TOLERANCE = 1e-8;

// Every enabled sensor draws Philox(seed; tick, list index, block).
void test_noise_is_keyed_by_seed_tick_and_list_index() {
  const auto errors = run(SEED);
  constexpr std::array<std::uint32_t, 3> gyro_index{0, 1, 3};
  for (int tick = 0; tick < TICKS; ++tick) {
    for (int g = 0; g < 3; ++g) {
      const auto z = omni::helpers::random::standard_normals(
          SEED, tick, gyro_index[g], 3);
      for (int k = 0; k < 3; ++k) {
        CHECK(close(errors[tick][3 * g + k], z[k]));
      }
    }
    const auto z = omni::helpers::random::standard_normals(SEED, tick, 2, 6);
    for (int k = 0; k < 6; ++k) {
      CHECK(close(errors[tick][9 + k], z[k], GNSS_TOLERANCE));
    }
  }
  // Values from an independent Philox4x32-10 + Box-Muller implementation
  // (Python integers, checked against the Random123 zero-key vector).
  CHECK(close(errors[2][6], -0.9916866918889194));
  CHECK(close(errors[2][7], 0.12378279089837353));
  CHECK(close(errors[2][8], 0.8571789981989182));
  CHECK(close(errors[4][9], 0.09015786592461107, GNSS_TOLERANCE));
  CHECK(close(errors[4][10], -1.4263575285266494, GNSS_TOLERANCE));
  CHECK(close(errors[4][14], -1.3157213217198291, GNSS_TOLERANCE));
}

// A disabled sensor keeps its list index: the sensor after it does not move
// onto its stream.
void test_disabled_sensor_keeps_list_index() {
  const auto all = run(SEED);
  const auto some = run(SEED, {true, false, true, true});
  for (int tick = 0; tick < TICKS; ++tick) {
    CHECK(std::isnan(some[tick][3]));
    for (int k : {0, 1, 2, 6, 7, 8, 9, 14}) {
      CHECK(some[tick][k] == all[tick][k]);
    }
  }
}

// Consecutive seeds do not share noise: sensor i at seed s differs from
// sensor i - 1 at seed s + 1, across sensor types too.
void test_consecutive_seeds_do_not_share_noise() {
  const auto a = run(SEED);
  const auto b = run(SEED + 1);
  for (int tick = 0; tick < TICKS; ++tick) {
    for (int k = 0; k < 3; ++k) {
      CHECK(a[tick][3 + k] != b[tick][k]);   // gyro 1 vs gyro 0
      CHECK(a[tick][9 + k] != b[tick][3 + k]); // GNSS 2 vs gyro 1
      CHECK(a[tick][6 + k] != b[tick][9 + k]); // gyro 3 vs GNSS 2
    }
  }
}

// Standalone gyroscopes have an instrument-specific stream, independent of list position.
void test_standalone_gyroscope_stream() {
  auto gyro = gyroscope(1.0);
  gyro.seed = SEED;
  gyro.random_tick = 2;
  const auto reading = gyro.noisy_biased_measurement({{0, 0, 0}});
  // Independent Philox reference in test_sensor_noise_keying.py, stream 0x40000100.
  CHECK(close(reading[0], -0.7288215413772559));
  CHECK(close(reading[1], -0.183460718222592));
  CHECK(close(reading[2], 0.24011485364746052));
}
} // namespace

int main() {
  test_noise_is_keyed_by_seed_tick_and_list_index();
  test_disabled_sensor_keeps_list_index();
  test_consecutive_seeds_do_not_share_noise();
  test_standalone_gyroscope_stream();
}
