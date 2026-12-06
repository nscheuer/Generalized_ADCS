// Reaction-wheel momentum limit in the coupled dynamics.
//
// Expected values come from the rigid-body (gyrostat) equations in closed
// form, not from the code under test. Conventions: J is the total inertia
// including the rotors, h is each wheel's momentum along its unit axis a, the
// body angular momentum is H_b = J w + sum a h, and the inertial angular
// momentum is H_i = C(q)^T H_b with C(q) the inertial-to-body DCM of the
// scalar-first quaternion. With no external torque, H_i is constant and
// J dw/dt + sum a dh/dt + w x H_b = 0.
#include "propagation/coupled_propagators/integrate.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition))                                                          \
      throw std::runtime_error(std::string(__FILE__) + ":" +                   \
                               std::to_string(__LINE__) +                      \
                               " failed: " #condition);                        \
  } while (false)

namespace {
using omni::propagation::Runtime;
using omni::propagation::Vector;
using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;

constexpr double jd = 2451545.0;
constexpr double rotor = 1e-3;  // wheel rotor inertia, kg m^2
constexpr double limit = 0.02;  // wheel momentum limit, N m s
const V inertia_diagonal(0.13, 0.10, 0.12);

Runtime make_runtime(const std::vector<V> &axes,
                     const std::vector<double> &commands,
                     const M &inertia = M(inertia_diagonal.asDiagonal())) {
  Runtime runtime;
  runtime.mu = 3.986004418e14;
  runtime.radius = 6378137.0;
  runtime.mass = 10.0;
  runtime.inertia = inertia;
  runtime.inverse_inertia = runtime.inertia.inverse();
  M bus = runtime.inertia;
  const auto wheels = static_cast<Eigen::Index>(axes.size());
  runtime.wheel_axes.resize(wheels, 3);
  runtime.wheel_inertias = Vector::Constant(wheels, rotor);
  runtime.wheel_commands.resize(wheels);
  runtime.wheel_max_momentum = Vector::Constant(wheels, limit);
  for (Eigen::Index i = 0; i < wheels; ++i) {
    const V &axis = axes[static_cast<std::size_t>(i)];
    runtime.wheel_axes.row(i) = axis.transpose();
    runtime.wheel_commands[i] = commands[static_cast<std::size_t>(i)];
    bus -= rotor * axis * axis.transpose();
  }
  runtime.inverse_bus_inertia = bus.inverse();
  return runtime;
}

Vector make_state(const V &rate, const std::vector<double> &momentum) {
  Vector y = Vector::Zero(13 + static_cast<Eigen::Index>(momentum.size()));
  y[0] = 1.0;
  y.segment<3>(4) = rate;
  y[7] = 7.0e6;
  y[11] = 7500.0;
  for (std::size_t i = 0; i < momentum.size(); ++i) {
    y[13 + static_cast<Eigen::Index>(i)] = momentum[i];
  }
  return y;
}

V body_momentum(const Vector &y, const Runtime &runtime) {
  V h = runtime.inertia * V(y.segment<3>(4));
  for (Eigen::Index i = 0; i < runtime.wheel_axes.rows(); ++i) {
    h += runtime.wheel_axes.row(i).transpose() * y[13 + i];
  }
  return h;
}

// Inertial-to-body DCM of a scalar-first quaternion q_body<-inertial.
M dcm(const Vector &y) {
  const double norm = y.segment<4>(0).norm();
  const double w = y[0] / norm;
  const V v = y.segment<3>(1) / norm;
  M cross;
  cross << 0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0;
  return (w * w - v.dot(v)) * M::Identity() + 2 * v * v.transpose() +
         2 * w * cross;
}

V inertial_momentum(const Vector &y, const Runtime &runtime) {
  return dcm(y).transpose() * body_momentum(y, runtime);
}

// Euler's equation residual J dw/dt + sum a dh/dt + w x H_b (zero torque).
V euler_residual(const Vector &y, const Vector &dy, const Runtime &runtime) {
  V residual = runtime.inertia * V(dy.segment<3>(4)) +
               V(y.segment<3>(4)).cross(body_momentum(y, runtime));
  for (Eigen::Index i = 0; i < runtime.wheel_axes.rows(); ++i) {
    residual += runtime.wheel_axes.row(i).transpose() * dy[13 + i];
  }
  return residual;
}

// A held wheel stores no momentum, so the body turns as a rigid body with
// the total inertia: J dw/dt = -w x H_b.
V held_rate(const Vector &y, const Runtime &runtime) {
  const V gyroscopic = V(y.segment<3>(4)).cross(body_momentum(y, runtime));
  return -gyroscopic.cwiseQuotient(inertia_diagonal);
}

bool close(const V &actual, const V &expected, double tolerance) {
  return (actual - expected).norm() <= tolerance * expected.norm() + 1e-300;
}

void outward_command_at_limit_is_not_applied() {
  const V rate(0.3, -0.4, 0.5);
  for (const double sign : {1.0, -1.0}) {
    const double command = -sign * 1e-3;
    const Runtime runtime = make_runtime({V::UnitZ()}, {command});
    const Vector y = make_state(rate, {sign * limit});
    // Free solution of the wheel: it would be driven past the limit.
    const V gyroscopic = rate.cross(body_momentum(y, runtime));
    const double free_rate =
        -command - rotor * (command - gyroscopic[2]) /
                       (inertia_diagonal[2] - rotor);
    CHECK(sign * free_rate > 0.0);

    const Vector dy = omni::propagation::derivative(y, jd, runtime);
    CHECK(dy[13] == 0.0);
    CHECK(close(dy.segment<3>(4), held_rate(y, runtime), 1e-13));
    CHECK(euler_residual(y, dy, runtime).norm() <=
          1e-12 * (std::abs(command) + gyroscopic.norm()));
  }
}

void idle_wheel_at_limit_is_held() {
  // With w_x w_y (J_yy - J_xx) > 0 the body pushes an idle z wheel outward:
  // free dh/dt = J_w w_x w_y (J_yy - J_xx) / (J_zz - J_w) > 0.
  const V rate(0.3, -0.4, 0.5);
  const Runtime runtime = make_runtime({V::UnitZ()}, {0.0});
  const Vector y = make_state(rate, {limit});
  const double free_rate = rotor * rate[0] * rate[1] *
                           (inertia_diagonal[1] - inertia_diagonal[0]) /
                           (inertia_diagonal[2] - rotor);
  CHECK(free_rate > 0.0);

  const Vector dy = omni::propagation::derivative(y, jd, runtime);
  CHECK(dy[13] == 0.0);
  CHECK(close(dy.segment<3>(4), held_rate(y, runtime), 1e-13));
  CHECK(euler_residual(y, dy, runtime).norm() <=
        1e-12 * rate.cross(body_momentum(y, runtime)).norm());
}

void held_wheel_among_free_wheels() {
  // Wheels on x, y, z; only z is at its limit and driven outward. Holding it
  // merges its rotor into the body: (J - J_w (x x^T + y y^T)) dw/dt =
  // x u_x + y u_y - w x H_b, free wheels dh/dt = -u - J_w a . dw/dt.
  const V rate(0.3, -0.4, 0.5);
  const std::vector<double> commands{2e-4, -3e-4, -1e-3};
  const Runtime runtime =
      make_runtime({V::UnitX(), V::UnitY(), V::UnitZ()}, commands);
  const Vector y = make_state(rate, {0.0, 0.01, limit});
  const V gyroscopic = rate.cross(body_momentum(y, runtime));
  const V free_acceleration =
      (V(commands[0], commands[1], commands[2]) - gyroscopic)
          .cwiseQuotient(inertia_diagonal - V::Constant(rotor));
  CHECK(-commands[2] - rotor * free_acceleration[2] > 0.0);

  const V expected_acceleration =
      (V(commands[0], commands[1], 0.0) - gyroscopic)
          .cwiseQuotient(V(inertia_diagonal[0] - rotor,
                           inertia_diagonal[1] - rotor, inertia_diagonal[2]));
  const Vector dy = omni::propagation::derivative(y, jd, runtime);
  CHECK(close(dy.segment<3>(4), expected_acceleration, 1e-13));
  CHECK(std::abs(dy[13] + commands[0] + rotor * expected_acceleration[0]) <=
        1e-12 * std::abs(commands[0]));
  CHECK(std::abs(dy[14] + commands[1] + rotor * expected_acceleration[1]) <=
        1e-12 * std::abs(commands[1]));
  CHECK(dy[15] == 0.0);
  CHECK(euler_residual(y, dy, runtime).norm() <=
        1e-12 * (1e-3 + gyroscopic.norm()));
}

void held_wheel_among_tilted_wheels() {
  // Non-diagonal J and tilted axes, so holding a wheel changes every free
  // wheel's rate. Wheel 0 is at its limit and driven outward. Holding it
  // merges its rotor into the body: (J - J_w sum_free a a^T) dw/dt =
  // sum_free a u - w x H_b, and free wheels dh/dt = -u - J_w a . dw/dt.
  M inertia;
  inertia << 0.13, 0.01, -0.005, 0.01, 0.10, 0.003, -0.005, 0.003, 0.12;
  const std::vector<V> axes{V(0.6, 0.0, 0.8), V::UnitY(), V(0.8, 0.0, -0.6)};
  const std::vector<double> commands{-1e-3, -3e-4, 2e-4};
  const V rate(0.3, -0.4, 0.5);
  const Runtime runtime = make_runtime(axes, commands, inertia);
  const Vector y = make_state(rate, {limit, 0.01, 0.0});
  const V gyroscopic = rate.cross(body_momentum(y, runtime));
  M bus = inertia;
  M locked = inertia;
  V free_torque = -gyroscopic;
  V locked_torque = -gyroscopic;
  for (std::size_t i = 0; i < axes.size(); ++i) {
    bus -= rotor * axes[i] * axes[i].transpose();
    free_torque += axes[i] * commands[i];
    if (i > 0) {
      locked -= rotor * axes[i] * axes[i].transpose();
      locked_torque += axes[i] * commands[i];
    }
  }
  // Free solution: wheel 0 would be driven past its limit.
  const V free_acceleration = bus.fullPivLu().solve(free_torque);
  CHECK(-commands[0] - rotor * axes[0].dot(free_acceleration) > 0.0);

  const V expected = locked.fullPivLu().solve(locked_torque);
  const Vector dy = omni::propagation::derivative(y, jd, runtime);
  CHECK(close(dy.segment<3>(4), expected, 1e-13));
  CHECK(dy[13] == 0.0);
  for (std::size_t i = 1; i < axes.size(); ++i) {
    const double free_rate = -commands[i] - rotor * axes[i].dot(expected);
    CHECK(std::abs(dy[13 + static_cast<Eigen::Index>(i)] - free_rate) <=
          1e-12 * std::abs(commands[i]));
  }
  CHECK(euler_residual(y, dy, runtime).norm() <=
        1e-12 * (1e-3 + gyroscopic.norm()));
}

void projection_returns_clipped_momentum_to_body() {
  // Non-diagonal J and tilted axes. Wheels 0 and 2 start past opposite
  // limits, wheel 1 inside its limit. The body gains J^-1 sum a dh for the dh
  // removed from each wheel, so H_b is unchanged.
  M inertia;
  inertia << 0.13, 0.01, -0.005, 0.01, 0.10, 0.003, -0.005, 0.003, 0.12;
  const std::vector<V> axes{V(0.6, 0.0, 0.8), V::UnitY(), V(0.8, 0.0, -0.6)};
  const V rate(0.3, -0.4, 0.5);
  for (const double sign : {1.0, -1.0}) {
    const Runtime runtime = make_runtime(axes, {0.0, 0.0, 0.0}, inertia);
    Vector y = make_state(
        rate, {sign * (limit + 0.005), 0.01, -sign * (limit + 0.002)});
    const V before = body_momentum(y, runtime);
    omni::propagation::project(y, runtime);
    CHECK(y[13] == sign * limit);
    CHECK(y[14] == 0.01);
    CHECK(y[15] == -sign * limit);
    const V removed = sign * (0.005 * axes[0] - 0.002 * axes[2]);
    CHECK(close(y.segment<3>(4), rate + inertia.fullPivLu().solve(removed),
                1e-14));
    CHECK(close(body_momentum(y, runtime), before, 1e-14));
  }
}

double largest_momentum_change(const omni::propagation::Trajectory &result,
                               const Runtime &runtime) {
  const V initial = inertial_momentum(result.states.front(), runtime);
  double largest = 0.0;
  for (const Vector &state : result.states) {
    largest = std::max(largest,
                       (inertial_momentum(state, runtime) - initial).norm() /
                           initial.norm());
  }
  return largest;
}

void integration_with_outward_command_conserves_momentum() {
  // Wheel held at +limit for the whole run while the controller keeps
  // commanding outward torque; a leak would change |H_i| by |u| t.
  const Runtime runtime = make_runtime({V::UnitZ()}, {-1e-3});
  const Vector y = make_state(V(0.3, -0.4, 0.5), {limit});
  const auto rk4 =
      omni::propagation::integrate_rk4(y, jd, 0.05, 20.0, runtime, {}, 1);
  CHECK(largest_momentum_change(rk4, runtime) <= 2e-8);
  for (const Vector &state : rk4.states) {
    CHECK(state[13] == limit);
  }
  const auto dop853 = omni::propagation::integrate_dop853(
      y, jd, 1.0, 20.0, runtime, 1e-9, Vector::Constant(14, 1e-12),
      std::numeric_limits<double>::infinity(), 1e-6, {}, 1);
  CHECK(largest_momentum_change(dop853, runtime) <= 2e-8);
}

void integration_with_idle_wheel_conserves_momentum() {
  // The idle wheel leaves its limit and comes back to it during the run, so
  // both the held derivative and the end-of-step projection are exercised.
  const Runtime runtime = make_runtime({V::UnitZ()}, {0.0});
  const Vector y = make_state(V(0.6, 0.7, -0.2), {limit});
  const auto rk4 =
      omni::propagation::integrate_rk4(y, jd, 0.05, 60.0, runtime, {}, 1);
  CHECK(largest_momentum_change(rk4, runtime) <= 1e-7);
  bool left = false;
  bool returned = false;
  for (const Vector &state : rk4.states) {
    left = left || state[13] < limit;
    returned = returned || (left && state[13] == limit);
  }
  CHECK(returned);
  const auto dop853 = omni::propagation::integrate_dop853(
      y, jd, 1.0, 60.0, runtime, 1e-9, Vector::Constant(14, 1e-12),
      std::numeric_limits<double>::infinity(), 1e-6, {}, 1);
  CHECK(largest_momentum_change(dop853, runtime) <= 1e-7);
}
} // namespace

int main() {
  outward_command_at_limit_is_not_applied();
  idle_wheel_at_limit_is_held();
  held_wheel_among_free_wheels();
  held_wheel_among_tilted_wheels();
  projection_returns_clipped_momentum_to_body();
  integration_with_outward_command_conserves_momentum();
  integration_with_idle_wheel_conserves_momentum();
  return 0;
}
