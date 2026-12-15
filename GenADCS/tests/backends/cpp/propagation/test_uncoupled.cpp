#include "propagation/uncoupled.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// Rotation angle between two unit quaternions of the same convention.
double attitude_error(const Eigen::Vector4d &q, const Eigen::Vector4d &ref) {
  return 4.0 * std::asin(0.5 * std::min((q - ref).norm(), (q + ref).norm()));
}
} // namespace

namespace {
using namespace omni::propagation;

// Check the native matrices, before the Python wrapper can discard extra
// rows. A sensor stop between outputs must not add a row to any history.
void sparse_histories(const Vector &initial) {
  Runtime runtime;
  runtime.mu = 3.986004418e14;
  runtime.radius = 6378137.0;
  runtime.mass = 10.0;
  runtime.wheel_commands.resize(0);
  const omni::hardware::sensors::Gyroscope gyro(
      {{0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0, 0.0}}, {{1.0, 0.0, 0.0, 0.0}}, 1.0,
      {{{{1e-8, 0.0, 0.0}}, {{0.0, 1e-8, 0.0}}, {{0.0, 0.0, 1e-8}}}},
      {{0.0, 0.0, 0.0}});
  constexpr double epoch = 2451545.0, dt = 0.25;
  for (const double tf : {3.0, 3.125}) {
    // Record every five steps plus the native terminal row. The latter
    // is a sensor tick only for tf = 3.0, never for the half-step.
    auto check = [tf](const SeparateSimulation &result, int every) {
      const auto &[times, states, rows] = result;
      const auto &clean = rows.at("gyroscope_clean");
      if (times != std::vector<double>{0.0, 1.25, 2.5, tf} ||
          states.rows() != 4 || clean.rows() != 4)
        throw std::runtime_error("retained an intermediate ADCS stop");
      for (Eigen::Index row = 0; row < 4; ++row) {
        const bool sampled = row == 3 ? tf == 3.0 : (5 * row) % every == 0;
        if (sampled ? !clean.row(row).allFinite()
                    : !clean.row(row).array().isNaN().all())
          throw std::runtime_error("sensor sample at the wrong result row");
      }
    };
    for (bool adaptive : {false, true})
      check(simulate_coupled(initial, epoch, dt, tf, 5, runtime, {gyro},
                             nullptr, 2, 17, {}, adaptive, 1e-9,
                             Vector::Constant(1, 1e-12), 10.0, 1e-6,
                             false, 500), 2);
    std::vector<ConstellationMember> members(2);
    for (int k = 0; k < 2; ++k) {
      members[k].initial = initial;
      members[k].runtime.mu = runtime.mu;
      members[k].runtime.radius = runtime.radius;
      members[k].runtime.mass = runtime.mass;
      members[k].runtime.wheel_commands.resize(0);
      members[k].sensors = {gyro};
      members[k].sensor_every = k + 2;
    }
    const auto fleet =
        simulate_constellation_coupled(members, epoch, dt, tf, 5, {});
    check(fleet.at(0), 2);
    check(fleet.at(1), 3);
  }
}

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

// The split solver advances the orbit with the two-body Keplerian step, so it
// cannot apply a force. Every entry point must refuse a runtime that holds an
// orbit force or thruster thrust, and must still run torque-only runtimes. The
// accepted run is checked against the closed-form circular two-body orbit
// r(t) = r0 (cos nt, sin nt cos i, sin nt sin i), n = sqrt(mu / r0^3).
void split_solver_rejects_orbit_forces() {
  constexpr double mu = 3.986004418e14, r0 = 6878137.0, dt = 1.0, tf = 600.0;
  const double inclination = 0.9;
  const double speed = std::sqrt(mu / r0);
  Eigen::VectorXd initial = Eigen::VectorXd::Zero(13);
  initial[0] = 1.0;
  initial.segment<3>(4) << 0.001, -0.002, 0.003;
  initial[7] = r0;
  initial[11] = speed * std::cos(inclination);
  initial[12] = speed * std::sin(inclination);
  const auto make_runtime = [&] {
    Runtime runtime;
    runtime.mu = mu;
    runtime.radius = 6378137.0;
    runtime.mass = 12.0;
    runtime.inertia = Eigen::Vector3d(0.13, 0.10, 0.05).asDiagonal();
    runtime.inverse_inertia = runtime.inertia.inverse();
    runtime.inverse_bus_inertia = runtime.inverse_inertia;
    runtime.wheel_commands.resize(0);
    return runtime;
  };
  const auto add_thruster = [](Runtime &runtime, double thrust, bool enabled) {
    runtime.thruster_axes = Eigen::MatrixXd::Zero(1, 3);
    runtime.thruster_axes(0, 0) = 1.0;
    runtime.thruster_arms = Eigen::MatrixXd::Zero(1, 3);
    runtime.thruster_thrust = Eigen::VectorXd::Constant(1, thrust);
    runtime.thruster_enabled = {enabled};
  };
  struct Case {
    std::string dropped;
    std::function<void(Runtime &)> configure;
  };
  const std::vector<Case> rejected = {
      {"zonal gravity terms", [](Runtime &r) {
         r.zonals = Eigen::VectorXd::Zero(5);
         r.zonals[0] = 1.0826e-3;
       }},
      {"a drag force", [](Runtime &r) { r.drag_force = true; }},
      {"an SRP force", [](Runtime &r) { r.srp_force = true; }},
      {"a third-body force", [](Runtime &r) { r.third_body = true; }},
      {"thruster thrust", [&](Runtime &r) { add_thruster(r, 0.5, true); }},
      {"thruster thrust", [&](Runtime &r) { add_thruster(r, 0.5, false); }},
  };
  for (const auto &test : rejected) {
    for (int entry = 0; entry < 4; ++entry) {
      Runtime runtime = make_runtime();
      test.configure(runtime);
      bool refused = false;
      try {
        if (entry == 0) {
          integrate_separate_rk4(initial, mu, 2461000.5, dt, tf, 1, runtime);
        } else if (entry == 1) {
          integrate_uncoupled(initial, mu, 2461000.5, dt, tf, 1, "rk4", {},
                              &runtime);
        } else if (entry == 2) {
          integrate_uncoupled(initial, mu, 2461000.5, dt, tf, 1, "nadir", {},
                              &runtime);
        } else {
          simulate_uncoupled(initial, mu, 2461000.5, dt, tf, 1, runtime, {},
                             nullptr, 1, 0, {}, "rk4");
        }
      } catch (const std::invalid_argument &error) {
        refused = std::string(error.what()).find(
                      "cannot apply " + test.dropped) != std::string::npos;
      }
      if (!refused) {
        throw std::runtime_error("split solver entry " + std::to_string(entry) +
                                 " did not refuse " + test.dropped);
      }
    }
  }

  const std::vector<std::function<void(Runtime &)>> accepted = {
      [](Runtime &) {},
      [](Runtime &r) { r.gravity_gradient = true; },
      [](Runtime &r) { r.zonals = Eigen::VectorXd::Zero(5); },
      [&](Runtime &r) { add_thruster(r, 0.0, true); },
  };
  const double angle = std::sqrt(mu / (r0 * r0 * r0)) * tf;
  const Eigen::Vector3d expected =
      r0 * Eigen::Vector3d(std::cos(angle), std::sin(angle) * std::cos(inclination),
                           std::sin(angle) * std::sin(inclination));
  for (const auto &configure : accepted) {
    for (int entry = 0; entry < 3; ++entry) {
      Runtime runtime = make_runtime();
      configure(runtime);
      const auto run = entry == 0
          ? integrate_separate_rk4(initial, mu, 2461000.5, dt, tf, 1, runtime)
          : integrate_uncoupled(initial, mu, 2461000.5, dt, tf, 1,
                                entry == 1 ? "rk4" : "nadir", {}, &runtime);
      const Eigen::Vector3d last =
          run.second.row(run.second.rows() - 1).segment<3>(7);
      // 4.5e6 m of arc; the universal-variable step is good to about 1e-9 of it.
      if (run.first.back() != tf || !((last - expected).norm() < 1e-4)) {
        throw std::runtime_error(
            "split solver left the two-body orbit by " +
            std::to_string((last - expected).norm()) + " m");
      }
    }
  }
}

// With ignore_thruster_force the split solver accepts thrusters: the default
// refusal names the opt-in, the thruster torque r x F acts on the attitude and
// the orbit stays the thruster-free two-body orbit. From rest, a torque along a
// principal axis gives omega(dt) = I^-1 tau dt exactly.
void split_solver_thruster_opt_in() {
  constexpr double mu = 3.986004418e14, r0 = 6878137.0, dt = 1.0;
  constexpr double thrust = 0.01, arm = 0.1, izz = 0.05;
  Eigen::VectorXd initial = Eigen::VectorXd::Zero(13);
  initial[0] = 1.0;
  initial[7] = r0;
  initial[11] = std::sqrt(mu / r0) * std::cos(0.9);
  initial[12] = std::sqrt(mu / r0) * std::sin(0.9);
  // couple == false: +x thrust at +y arm, tau = (0, arm, 0) x (F, 0, 0)
  // = (0, 0, -arm F). couple == true adds -x thrust at -y arm, the same torque
  // again and the opposite force.
  const auto make_runtime = [&](int thrusters) {
    Runtime runtime;
    runtime.mu = mu;
    runtime.radius = 6378137.0;
    runtime.mass = 12.0;
    runtime.inertia = Eigen::Vector3d(0.13, 0.10, izz).asDiagonal();
    runtime.inverse_inertia = runtime.inertia.inverse();
    runtime.inverse_bus_inertia = runtime.inverse_inertia;
    runtime.wheel_commands.resize(0);
    runtime.thruster_axes = Eigen::MatrixXd::Zero(thrusters, 3);
    runtime.thruster_arms = Eigen::MatrixXd::Zero(thrusters, 3);
    runtime.thruster_thrust = Eigen::VectorXd::Constant(thrusters, thrust);
    runtime.thruster_enabled.assign(static_cast<std::size_t>(thrusters), true);
    for (int i = 0; i < thrusters; ++i) {
      const double sign = i == 0 ? 1.0 : -1.0;
      runtime.thruster_axes(i, 0) = sign;
      runtime.thruster_arms(i, 1) = sign * arm;
    }
    return runtime;
  };

  Runtime refused = make_runtime(1);
  try {
    integrate_uncoupled(initial, mu, 2461000.5, dt, dt, 1, "rk4", {},
                        &refused);
    throw std::runtime_error("split solver accepted thrust without the opt-in");
  } catch (const std::invalid_argument &error) {
    const std::string message = error.what();
    if (message.find("use a CoupledSolver") == std::string::npos ||
        message.find("Solver(ignore_thruster_force=True)") == std::string::npos)
      throw std::runtime_error("thrust refusal must name both remedies: " +
                               message);
  }
  Runtime drag = make_runtime(1);
  drag.drag_force = true;
  try {
    integrate_uncoupled(initial, mu, 2461000.5, dt, dt, 1, "rk4", {}, &drag,
                        nullptr, 1, nullptr, true);
    throw std::runtime_error("the thruster opt-in let a drag force through");
  } catch (const std::invalid_argument &) {
  }

  Runtime free_runtime = make_runtime(0);
  const auto free_run = integrate_uncoupled(initial, mu, 2461000.5, dt, dt, 1,
                                            "rk4", {}, &free_runtime);
  for (int thrusters = 1; thrusters <= 2; ++thrusters) {
    Runtime runtime = make_runtime(thrusters);
    const auto run = integrate_uncoupled(initial, mu, 2461000.5, dt, dt, 1,
                                         "rk4", {}, &runtime, nullptr, 1,
                                         nullptr, true);
    const Eigen::Index last = run.second.rows() - 1;
    const Eigen::Vector3d rate = run.second.row(last).segment<3>(4);
    const Eigen::Vector3d expected(0.0, 0.0, -thrusters * arm * thrust / izz * dt);
    if (!((rate - expected).norm() < 1e-15))
      throw std::runtime_error("split thruster torque gave rate error " +
                               std::to_string((rate - expected).norm()));
    if (run.second.row(last).segment<6>(7) !=
        free_run.second.row(free_run.second.rows() - 1).segment<6>(7))
      throw std::runtime_error("split thruster opt-in changed the orbit");
  }
}
} // namespace

int main() {
  split_solver_rejects_orbit_forces();
  split_solver_thruster_opt_in();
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

  // Split-solver accuracy: a rigid body under gravity-gradient torque on an
  // eccentric two-body orbit for 2400 s. The reference end state comes from
  // scipy DOP853 (rtol = atol = 1e-13) on one coupled ODE with
  // direction-cosine kinematics, written independently of GenADCS. The Python
  // test tests/backends/python/propagation/test_separate_simulate.py
  // recomputes these numbers with scipy.
  Runtime gradient;
  gradient.mu = mu;
  gradient.radius = 6378137.0;
  gradient.inertia = Eigen::Vector3d(12.0, 15.0, 20.0).asDiagonal();
  gradient.inverse_inertia =
      Eigen::Vector3d(1.0 / 12.0, 1.0 / 15.0, 1.0 / 20.0).asDiagonal();
  gradient.inverse_bus_inertia = gradient.inverse_inertia;
  gradient.gravity_gradient = true;
  gradient.wheel_commands.resize(0);
  Eigen::VectorXd tumbling(13);
  tumbling << 1.0, 0.0, 0.0, 0.0, 0.002, -0.003, 0.004, 6.9e6, 0.0, 0.0, 0.0,
      5.9e3, 5.2e3;
  const Eigen::Vector4d q_ref(0.8749667825854697, -0.056611947841124055,
                              -0.43133870944669084, 0.21254442939416113);
  const Eigen::Vector3d rate_ref(-0.0024617810353948616,
                                 -0.002437060392385567, 0.004064426712534823);
  for (const bool general : {false, true}) {
    double error[2];
    double rate_error = 0.0;
    const double steps[2] = {40.0, 20.0};
    for (int i = 0; i < 2; ++i) {
      const auto run = general
          ? integrate_uncoupled(tumbling, mu, 2461000.5, steps[i], 2400.0, 1000,
                                "rk4", {}, &gradient)
          : integrate_separate_rk4(tumbling, mu, 2461000.5, steps[i], 2400.0,
                                   1000, gradient);
      const Eigen::VectorXd last = run.second.row(run.second.rows() - 1);
      error[i] = attitude_error(last.head<4>(), q_ref);
      rate_error = (last.segment<3>(4) - rate_ref).norm();
    }
    // Halving dt must cut the error about 16 times. With the orbit frozen
    // across the stages the scheme is first order: 2.8e-4 rad at dt = 20 s
    // here, 2.5 times less than at dt = 40 s.
    const double order = std::log2(error[0] / error[1]);
    if (!(error[1] < 1e-6) || !(order >= 3.8 && order <= 4.2) ||
        !(rate_error < 1e-9)) {
      throw std::runtime_error(
          "split RK4 attitude is not fourth order: errors " +
          std::to_string(error[0]) + ", " + std::to_string(error[1]) +
          " rad, order " + std::to_string(order));
    }
  }
  sparse_histories(initial);
  dop853_control_ticks_follow_the_step_count(initial);
}
