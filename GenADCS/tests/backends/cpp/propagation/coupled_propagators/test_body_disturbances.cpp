// Constant torques and leak forces in the native coupled loops, against
// closed forms: with an isotropic inertia (w x J w = 0) each plant step's
// momentum change is J dw = T_n dt, where T_n = T0 + L z_n is held over the
// step; a force through the center of mass adds F / m to the acceleration.
#include "helpers/random/philox.hpp"
#include "propagation/coupled_propagators/_coupled_dynamics.hpp"
#include "propagation/coupled_propagators/integrate.hpp"
#include <cmath>
#include <stdexcept>
using namespace omni::propagation;
namespace {
void check(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}
Runtime isotropic(double j) {
  Runtime r;
  r.mu = 3.986004418e14;
  r.radius = 6378137.0;
  r.mass = 10.0;
  r.inertia = j * Eigen::Matrix3d::Identity();
  r.inverse_inertia = r.inertia.inverse();
  return r;
}
Vector initial() {
  Vector y = Vector::Zero(13);
  y[0] = 1.0;
  y[7] = 6878137.0;
  y[11] = std::sqrt(3.986004418e14 / 6878137.0);
  return y;
}
} // namespace
int main() {
  const double j = 0.2, dt = 0.5, sigma = 1e-6;
  const std::uint64_t seed = 11;
  const Eigen::Vector3d nominal(1e-6, -2e-6, 5e-7);
  Runtime r = isotropic(j);
  r.disturbance_torque_nominal = nominal;
  r.disturbance_factors.push_back(sigma * Eigen::Matrix3d::Identity());
  r.disturbance_arms.push_back(Eigen::Vector3d::Zero());
  r.disturbance_is_force.push_back(false);
  r.disturbance_streams.push_back(0x60000000u);
  r.disturbance_seed = seed;
  auto held = [&](std::uint64_t tick) {
    const auto z = omni::helpers::random::standard_normals(seed, tick, 0x60000000u, 3);
    return Eigen::Vector3d(nominal + sigma * Eigen::Vector3d(z[0], z[1], z[2]));
  };
  // RK4, one row per step.
  const auto rk4 = integrate_rk4(initial(), 2461000.5, dt, 40 * dt, r, {}, 1);
  for (std::size_t k = 0; k + 1 < rk4.states.size(); ++k) {
    const Eigen::Vector3d dh = j * (rk4.states[k + 1].segment<3>(4) - rk4.states[k].segment<3>(4));
    check((dh - dt * held(k)).norm() < 1e-15, "RK4 holds each step's draw");
  }
  // DOP853 recording every 4 steps must still stop at each step.
  const auto dop = integrate_dop853(initial(), 2461000.5, dt, 40 * dt, r, 1e-12,
                                    Vector::Constant(1, 1e-14), 10.0, 1e-6, {}, 4);
  check(dop.states.size() == 11, "DOP853 rows");
  for (std::size_t k = 0; k + 1 < dop.states.size(); ++k) {
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (std::uint64_t s = 4 * k; s < 4 * k + 4; ++s) sum += held(s);
    const Eigen::Vector3d dh = j * (dop.states[k + 1].segment<3>(4) - dop.states[k].segment<3>(4));
    check((dh - dt * sum).norm() < 1e-15, "DOP853 holds each step's draw");
  }
  // Without noise rows the nominal torque is applied: J w = T t.
  Runtime quiet = isotropic(j);
  quiet.disturbance_torque_nominal = nominal;
  quiet.disturbance_torque_b = nominal;
  const auto steady = integrate_rk4(initial(), 2461000.5, dt, 10.0, quiet, {}, 20);
  check((j * steady.states.back().segment<3>(4) - 10.0 * nominal).norm() < 1e-18,
        "constant torque gives J w = T t");
  // A leak force through the center of mass adds F / m to the acceleration.
  Runtime leak = isotropic(j);
  leak.body_fixed_force = true;
  leak.disturbance_force_nominal = Eigen::Vector3d(1e-3, -2e-3, 3e-3);
  leak.disturbance_force_b = leak.disturbance_force_nominal;
  const Vector with = derivative(initial(), 2461000.5, leak);
  const Vector without = derivative(initial(), 2461000.5, isotropic(j));
  // Gravity is ~8.4 m/s^2, so the difference carries its rounding (~2e-15).
  check(((with - without).segment<3>(10) - leak.disturbance_force_nominal / 10.0).norm() < 1e-14,
        "leak acceleration is F / m");
  check((with - without).segment<3>(4).norm() == 0.0, "no torque through the COM");
  // A refresh with a force row adds the arm x draw torque.
  leak.disturbance_factors.push_back(1e-4 * Eigen::Matrix3d::Identity());
  leak.disturbance_arms.push_back(Eigen::Vector3d(0.0, 0.1, 0.0));
  leak.disturbance_is_force.push_back(true);
  leak.disturbance_streams.push_back(0x60000000u);
  refresh_body_disturbances(leak, 3);
  const auto z = omni::helpers::random::standard_normals(0, 3, 0x60000000u, 3);
  const Eigen::Vector3d draw = 1e-4 * Eigen::Vector3d(z[0], z[1], z[2]);
  check((leak.disturbance_force_b - leak.disturbance_force_nominal - draw).norm() < 1e-18,
        "force draw");
  check((leak.disturbance_torque_b - Eigen::Vector3d(0.0, 0.1, 0.0).cross(draw)).norm() < 1e-20,
        "arm x draw torque");
  // Equal bounds suppress only the noise and its moment.
  leak.disturbance_profiles.push_back(Eigen::Matrix3d::Zero());
  refresh_body_disturbances(leak, 4);
  check(leak.disturbance_force_b == leak.disturbance_force_nominal,
        "zero noise bounds preserve the force");
  check(leak.disturbance_torque_b.isZero(0.0), "zero noise bounds suppress the moment");
}
