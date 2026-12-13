// Constant-torque kernel: the noise-free value, the composition with the
// Philox draw, and the statistics of the per-step noise (independent of the
// kernel: sample mean, standard deviation and lag-1 autocorrelation).
#include "check.hpp"
#include "dynamics/constant_torque_model/constant.hpp"
#include "helpers/random/philox.hpp"
#include <cmath>
#include <vector>
using namespace omni::dynamics;
int main() {
  const V torque(1e-6, -2e-6, 3e-6);
  // Without noise the nominal torque comes back exactly, at any tick.
  CHECK(constant_torque(torque, M::Zero(), 7, 0) == torque);
  CHECK(constant_torque(torque, M::Zero(), 7, 12345) == torque);

  // With noise the result is torque + L z, z from Philox stream 0x60000000.
  M factor;
  factor << 1e-7, 0, 0, 2e-8, 3e-7, 0, -1e-8, 4e-8, 5e-7;
  const auto z = omni::helpers::random::standard_normals(42, 9, 0x60000000u, 3);
  const V expected = torque + factor * V(z[0], z[1], z[2]);
  CHECK((constant_torque(torque, factor, 42, 9) - expected).norm() == 0.0);
  // Another stream, tick or seed gives another draw; the same inputs repeat.
  CHECK(constant_torque(torque, factor, 42, 9, 0x60000001u) != expected);
  CHECK(constant_torque(torque, factor, 42, 10) != expected);
  CHECK(constant_torque(torque, factor, 43, 9) != expected);
  CHECK(constant_torque(torque, factor, 42, 9) == expected);
  CHECK(disturbance_stream == 0x60000000u);

  // Statistics of sigma * I noise over N ticks.
  const double sigma = 2e-6;
  const int n = 20000;
  std::vector<V> draws;
  for (int tick = 0; tick < n; ++tick)
    draws.push_back(constant_torque(V::Zero(), sigma * M::Identity(), 3, tick));
  for (int axis = 0; axis < 3; ++axis) {
    double mean = 0, var = 0, lag = 0;
    for (const auto &d : draws) mean += d[axis];
    mean /= n;
    for (const auto &d : draws) var += (d[axis] - mean) * (d[axis] - mean);
    var /= n - 1;
    for (int i = 1; i < n; ++i)
      lag += (draws[i][axis] - mean) * (draws[i - 1][axis] - mean);
    lag /= (n - 1) * var;
    // 4 sigma bounds: mean sigma/sqrt(N); std sqrt(1/(2N)) relative;
    // lag-1 autocorrelation 1/sqrt(N).
    CHECK(std::abs(mean) < 4 * sigma / std::sqrt(n));
    CHECK(std::abs(std::sqrt(var) / sigma - 1) < 4 / std::sqrt(2.0 * n));
    CHECK(std::abs(lag) < 4 / std::sqrt(static_cast<double>(n)));
  }
}
