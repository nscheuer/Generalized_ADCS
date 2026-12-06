#include "propagation/uncoupled.hpp"

#include <cmath>
#include <stdexcept>

namespace {
using namespace omni::propagation;

// With a control loop, ticks must follow the whole step count. Elapsed time
// over dt is a whole number only to within an ulp of the count, and that ulp
// exceeds 1e-9 past 2^23 (8.4e6) steps. A 10 us dt with a 1 s tick reaches 4e7
// steps in 400 ticks. With identity mounts and negligible noise, the gyroscope
// sample on each tick row is that row's body rate. A skipped tick keeps the
// sample from the second before; the off-axis spin makes that rate differ.
void dop853_control_ticks_follow_the_step_count(const Eigen::VectorXd &initial) {
  const double dt = 1e-5, tf = 400.0;
  const int every = 100000;
  Runtime runtime;
  runtime.mu = 3.986004418e14;
  runtime.radius = 6378137.0;
  runtime.mass = 10.0;
  runtime.wheel_commands.resize(0);
  runtime.inertia = Eigen::Vector3d(1.0, 2.0, 3.0).asDiagonal();
  runtime.inverse_inertia = runtime.inertia.inverse();
  runtime.inverse_bus_inertia = runtime.inverse_inertia;
  Eigen::VectorXd state = initial;
  state.segment<3>(4) << 0.1, 0.05, 0.02;
  const omni::hardware::sensors::Gyroscope gyroscope(
      {{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0, 0.0}}, 1.0,
      {{{{1e-18, 0.0, 0.0}}, {{0.0, 1e-18, 0.0}}, {{0.0, 0.0, 1e-18}}}},
      {{0.0, 0.0, 0.0}});
  ControlLoopContext loop;
  loop.active = true;
  const auto [times, states, rows] = simulate_coupled(
      state, 2451545.0, dt, tf, every, runtime, {gyroscope}, nullptr, every, 0,
      {}, true, 1e-9, Vector::Constant(1, 1e-12), 10.0, 1e-6, false, 500,
      &loop);
  if (times.size() != 401 || times.back() != tf) {
    throw std::runtime_error("controlled simulate_coupled dropped rows");
  }
  const auto &gyro = rows.at("gyroscope_clean");
  for (Eigen::Index k = 0; k < states.rows(); ++k) {
    if ((gyro.row(k) - states.row(k).segment<3>(4)).norm() > 1e-12) {
      throw std::runtime_error("controlled simulate_coupled skipped a tick");
    }
  }
}

// The constellation loop's RK4 steps end at (n * dt), which over dt is n only
// to within an ulp. At dt = 0.03 s the first step where that ulp exceeds 1e-9
// is 8,738,134; tick 91 of a 96,024-step tick lands on such a step (8,738,184).
// As above, every tick row's gyroscope sample must be that row's body rate.
void constellation_control_ticks_follow_the_step_count(const Eigen::VectorXd &initial) {
  const double dt = 0.03;
  const int every = 96024;
  const double tf = (91.0 * every + 0.5) * dt;
  ConstellationMember member;
  member.runtime.mu = 3.986004418e14;
  member.runtime.radius = 6378137.0;
  member.runtime.mass = 10.0;
  member.runtime.wheel_commands.resize(0);
  member.runtime.inertia = Eigen::Vector3d(1.0, 2.0, 3.0).asDiagonal();
  member.runtime.inverse_inertia = member.runtime.inertia.inverse();
  member.runtime.inverse_bus_inertia = member.runtime.inverse_inertia;
  member.initial = initial;
  member.initial.segment<3>(4) << 0.1, 0.05, 0.02;
  member.sensors = {omni::hardware::sensors::Gyroscope(
      {{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0, 0.0}}, 1.0,
      {{{{1e-18, 0.0, 0.0}}, {{0.0, 1e-18, 0.0}}, {{0.0, 0.0, 1e-18}}}},
      {{0.0, 0.0, 0.0}})};
  member.sensor_every = every;
  ControlLoopContext loop;
  loop.active = true;
  member.ctrl_ctx = &loop;
  std::vector<ConstellationMember> members;
  members.push_back(std::move(member));
  const auto results =
      simulate_constellation_coupled(members, 2451545.0, dt, tf, every, {});
  const auto &[times, states, rows] = results.at(0);
  // Rows 0..91 are ticks; the last row is tf, half a step past the last one.
  if (times.size() != 93 || times.back() != tf) {
    throw std::runtime_error("controlled constellation dropped rows");
  }
  const auto &gyro = rows.at("gyroscope_clean");
  for (Eigen::Index k = 0; k <= 91; ++k) {
    if ((gyro.row(k) - states.row(k).segment<3>(4)).norm() > 1e-12) {
      throw std::runtime_error("controlled constellation skipped a tick");
    }
  }
}
} // namespace

int main() {
  using namespace omni::propagation;
  constexpr double mu = 3.986004418e14;
  Eigen::VectorXd initial = Eigen::VectorXd::Zero(13);
  initial[0] = 1.0;
  initial[6] = 0.1;
  initial[7] = 7e6;
  initial[11] = 7500.0;
  Runtime runtime;
  runtime.inertia = Eigen::Matrix3d::Identity();
  runtime.inverse_inertia = Eigen::Matrix3d::Identity();
  runtime.inverse_bus_inertia = Eigen::Matrix3d::Identity();
  runtime.wheel_commands.resize(0);
  const auto rk4 = integrate_separate_rk4(
      initial, mu, 2451545.0, 0.25, 1.1, 3, runtime);
  if (rk4.first.size() != 3 ||
      std::abs(rk4.first.back() - 1.1) > 1e-12 ||
      std::abs(rk4.second(2, 0) - std::cos(0.055)) > 1e-9 ||
      std::abs(rk4.second(2, 3) + std::sin(0.055)) > 1e-9 ||
      rk4.second(2, 8) <= 0.0) {
    throw std::runtime_error("native separate RK4 integration failed");
  }
  const auto reference = integrate_separate_reference(
      initial, mu, 2451545.0, 0.25, 0.5, 1, "nadir");
  if (reference.first.size() != 3 ||
      std::abs(reference.second.row(0).segment<4>(0).norm() - 1.0) > 1e-12 ||
      reference.second(2, 8) <= 0.0) {
    throw std::runtime_error("native separate reference integration failed");
  }
  dop853_control_ticks_follow_the_step_count(initial);
  constellation_control_ticks_follow_the_step_count(initial);
}
