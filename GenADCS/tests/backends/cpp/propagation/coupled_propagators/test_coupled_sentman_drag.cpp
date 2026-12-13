// Sentman drag in the coupled equations of motion.
//
// The expected force and torque per unit density are printed by
// GenADCS/tests/conformance/dynamics/drag_model/generate_sentman_literals.py from
// numerical quadrature of the drifting-Maxwellian fluxes (independent of the
// code under test). The density comes from the backend's NRLMSISE-00, which
// is not under test here. Over the pole the co-rotating atmosphere is at
// rest, so the body-frame flow is the inertial velocity, +x at 7600 m/s.
#include "propagation/coupled_propagators/_coupled_dynamics.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace {
using omni::propagation::Runtime;
using omni::propagation::Vector;
const Eigen::Vector3d kForcePerDensity(-5919571.052978202, -341024.9386386077,
                                       -450303.1070067019);
const Eigen::Vector3d kTorquePerDensity(-74073.86667168344, -303030.3299575403,
                                        866332.9708087894);
constexpr double kJd = 2451545.0;

void configure(Runtime &r, bool drag) {
  r.mu = 3.986004418e14;
  r.radius = 6378137.0;
  r.mass = 4.0;
  r.inertia = Eigen::Vector3d(0.03, 0.035, 0.02).asDiagonal();
  r.inverse_inertia = r.inertia.inverse();
  r.inverse_bus_inertia = r.inverse_inertia;
  r.zonals = Eigen::VectorXd::Zero(5);
  r.normals.resize(5, 3);
  r.normals << 1, 0, 0, 0.6, 0, 0.8, 0, 1, 0, -1, 0, 0, 0.48, 0.6, 0.64;
  r.arms.resize(5, 3);
  r.arms << 0.1, 0, 0, 0.05, 0.02, 0.1, 0, 0.1, -0.05, -0.1, 0.01, 0, 0.2, 0.3,
      0.1;
  r.areas.resize(5);
  r.areas << 0.03, 0.02, 0.03, 0.03, 0.1;
  r.drag_coefficients = Eigen::VectorXd::Constant(5, 2.2);
  r.drag_force = drag;
  r.drag_torque = drag;
}

Vector state() {
  Vector y = Vector::Zero(13);
  y << 1, 0, 0, 0, 0.01, -0.02, 0.03, 0, 0, 6778137.0, 7600.0, 0, 0;
  return y;
}

void check(bool ok, const char *what) {
  if (!ok) {
    throw std::runtime_error(what);
  }
}
} // namespace

int main() {
  Runtime sentman, none, projected, mixed;
  configure(sentman, true);
  configure(none, false);
  configure(projected, true);
  configure(mixed, true);
  sentman.sentman_force = sentman.sentman_torque = true;
  mixed.sentman_torque = true;

  const Vector y = state();
  const Vector with = omni::propagation::derivative(y, kJd, sentman);
  const Vector without = omni::propagation::derivative(y, kJd, none);
  std::array<double, 7> history;
  history.fill(-1.);
  const double density = omni::environment::nrlmsise_density(
      y.segment<3>(7), kJd, 150., 150., 4., true, history);
  check(density > 0.0, "density must be positive");

  const Eigen::Vector3d w = y.segment<3>(4);
  const Eigen::Vector3d rate =
      sentman.inverse_inertia *
      (density * kTorquePerDensity - w.cross(sentman.inertia * w));
  check((with.segment<3>(4) - rate).norm() <= 1e-11 * rate.norm(),
        "angular acceleration must use the Sentman torque");
  const Eigen::Vector3d accel = density * kForcePerDensity / 4.0;
  check(((with.segment<3>(10) - without.segment<3>(10)) - accel).norm() <=
            1e-9 * accel.norm(),
        "acceleration must use the Sentman force");

  // Sentman torque with projected-area force.
  const Vector m = omni::propagation::derivative(y, kJd, mixed);
  const Vector p = omni::propagation::derivative(y, kJd, projected);
  check(m.segment<3>(10) == p.segment<3>(10), "force must stay projected-area");
  check(m.segment<3>(4) != p.segment<3>(4), "torque must switch to Sentman");

  // Invalid parameters are rejected.
  sentman.sentman.accommodation = 2.0;
  bool threw = false;
  try {
    omni::propagation::derivative(y, kJd, sentman);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  check(threw, "invalid Sentman parameters must throw");
}
