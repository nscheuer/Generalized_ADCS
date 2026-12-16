#include "../check_trajectory.hpp"
#include "propagation/coupled_propagators/coupled_rk4_propagator.hpp"
#include "propagation/coupled_propagators/integrate.hpp"

#include <cmath>
#include <stdexcept>

namespace {
void check_circular_spin_history(const omni::propagation::Runtime &runtime) {
  using namespace omni::propagation;
  const double radius = 7e6;
  const double n = std::sqrt(runtime.mu / (radius * radius * radius));
  const Eigen::Vector3d radial(1, 0, 0), tangent(0, 0.8, 0.6);
  Vector initial = Vector::Zero(13);
  initial[0] = 1.0;
  initial[6] = 0.01;
  initial.segment<3>(7) = radius * radial;
  initial.segment<3>(10) = n * radius * tangent;
  const auto history =
      integrate_rk4(initial, 2451545.0, 2.0, 600.0, runtime, {}, 5);
  check_finite_trajectory(history, initial.size());
  if (history.times.size() != 61) {
    throw std::runtime_error("unexpected sample count for circular orbit");
  }
  for (std::size_t i = 0; i < history.times.size(); ++i) {
    const double t = 10.0 * static_cast<double>(i);
    const double c = std::cos(n * t), s = std::sin(n * t);
    const auto &y = history.states[i];
    const Eigen::Vector4d q(std::cos(0.005 * t), 0, 0, -std::sin(0.005 * t));
    const double sign = q.dot(y.head<4>()) < 0.0 ? -1.0 : 1.0;
    if (history.times[i] != t || (y.head<4>() - sign * q).norm() > 1e-9 ||
        (y.segment<3>(4) - initial.segment<3>(4)).norm() > 1e-14 ||
        (y.segment<3>(7) - radius * (c * radial + s * tangent)).norm() > 1e-3 ||
        (y.segment<3>(10) - n * radius * (-s * radial + c * tangent)).norm() >
            1e-6) {
      throw std::runtime_error("coupled RK4 circular orbit or spin mismatch");
    }
  }
}
} // namespace

int main() {
  using namespace omni::propagation;
  Runtime runtime;
  runtime.mu = 3.986004418e14;
  runtime.radius = 6378137.0;
  runtime.mass = 10.0;
  runtime.wheel_commands.resize(0);
  check_circular_spin_history(runtime);

  Vector state = Vector::Zero(13);
  state[0] = 1.0;
  state[6] = 0.1;
  state[7] = 7.0e6;
  state[11] = 7500.0;

  const Vector stepped = rk4_step(state, 2451545.0, 1.0, runtime);
  const double angle = 0.05;
  if (stepped.size() != state.size() || !stepped.allFinite() ||
      std::abs(stepped[0] - std::cos(angle)) > 1e-8 ||
      std::abs(stepped[3] + std::sin(angle)) > 1e-8 || stepped[8] <= 0.0) {
    throw std::runtime_error("coupled RK4 step mismatch");
  }

  const auto trajectory =
      integrate_rk4(state, 2451545.0, 0.25, 1.1, runtime, {}, 3);
  check_finite_trajectory(trajectory, state.size());
  if (trajectory.times.size() != 3 ||
      std::abs(trajectory.times[1] - 0.75) > 1e-12 ||
      std::abs(trajectory.times.back() - 1.1) > 1e-12 ||
      std::abs(trajectory.states.back()[0] - std::cos(0.055)) > 1e-9 ||
      std::abs(trajectory.states.back()[3] + std::sin(0.055)) > 1e-9 ||
      trajectory.states.back()[8] <= 0.0) {
    throw std::runtime_error("coupled RK4 integration mismatch");
  }

  // Saturated wheel must not apply phantom torque or create angular momentum.
  Runtime rw_rt;
  rw_rt.mu = 3.986004418e14;
  rw_rt.radius = 6378137.0;
  rw_rt.mass = 10.0;
  rw_rt.inertia = Eigen::Vector3d(2.0, 3.0, 4.0).asDiagonal();
  rw_rt.inverse_inertia = rw_rt.inertia.inverse();
  rw_rt.wheel_axes.resize(1, 3);
  rw_rt.wheel_axes << 0.0, 0.0, 1.0;
  rw_rt.wheel_inertias = Eigen::VectorXd::Constant(1, 0.1);
  Eigen::Matrix3d bus_inertia = rw_rt.inertia;
  bus_inertia(2, 2) -= 0.1;
  rw_rt.inverse_bus_inertia = bus_inertia.inverse();
  rw_rt.wheel_commands = Eigen::VectorXd::Constant(1, -0.1);
  rw_rt.wheel_max_momentum = Eigen::VectorXd::Constant(1, 0.5);

  Vector rw_state = Vector::Zero(14);
  rw_state[0] = 1.0;
  rw_state[4] = 0.1;
  rw_state[5] = -0.05;
  rw_state[6] = 0.2;
  rw_state[7] = 7.0e6;
  rw_state[11] = 7500.0;
  rw_state[13] = 0.5;

  const Vector dy_sat = derivative(rw_state, 2460000.5, rw_rt);
  const Eigen::Vector3d omega = rw_state.segment<3>(4);
  const Eigen::Vector3d h_tot =
      rw_rt.inertia * omega + rw_rt.wheel_axes.row(0).transpose() * rw_state[13];
  const Eigen::Vector3d h_dot_sat =
      rw_rt.inertia * dy_sat.segment<3>(4) + omega.cross(h_tot);
  if (!dy_sat.allFinite() || dy_sat[13] != 0.0 || h_dot_sat.norm() > 1e-14) {
    throw std::runtime_error("saturated wheel created angular momentum");
  }

  // Reused storage gives the same bits as fresh storage, also with a wheel held
  // at its limit, and keeps its buffers.
  {
    RK4Workspace workspace;
    Vector reused = rw_state, fresh = rw_state;
    rk4_step(reused, 2460000.5, 0.5, rw_rt, workspace);
    const double *const state_data = reused.data();
    const double *const buffers[] = {workspace.k1.data(), workspace.k2.data(),
                                     workspace.k3.data(), workspace.k4.data(),
                                     workspace.trial.data()};
    fresh = rk4_step(fresh, 2460000.5, 0.5, rw_rt);
    for (int step = 0; step < 20; ++step) {
      rw_rt.wheel_commands[0] = step < 10 ? -0.1 : 0.1;
      rk4_step(reused, 2460000.5, 0.5, rw_rt, workspace);
      fresh = rk4_step(fresh, 2460000.5, 0.5, rw_rt);
      if ((reused.array() != fresh.array()).any()) {
        throw std::runtime_error("reused RK4 storage changed the step");
      }
    }
    if (reused.data() != state_data || workspace.k1.data() != buffers[0] ||
        workspace.k2.data() != buffers[1] || workspace.k3.data() != buffers[2] ||
        workspace.k4.data() != buffers[3] ||
        workspace.trial.data() != buffers[4]) {
      throw std::runtime_error("RK4 step reallocated its storage");
    }
  }

  // Reverse command desaturates the wheel while conserving angular momentum.
  rw_rt.wheel_commands[0] = 0.1;
  const Vector dy_desat = derivative(rw_state, 2460000.5, rw_rt);
  const Eigen::Vector3d h_dot_desat =
      rw_rt.inertia * dy_desat.segment<3>(4) +
      rw_rt.wheel_axes.row(0).transpose() * dy_desat[13] + omega.cross(h_tot);
  if (!dy_desat.allFinite() || dy_desat[13] >= 0.0 ||
      h_dot_desat.norm() > 1e-14) {
    throw std::runtime_error("wheel failed to desaturate or violated H");
  }

  return 0;
}
