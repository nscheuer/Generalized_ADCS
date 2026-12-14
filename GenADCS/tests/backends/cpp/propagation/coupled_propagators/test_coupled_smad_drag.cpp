// The native coupled derivative with the SMAD atmosphere selected must apply
// the flat-plate drag acceleration computed here by hand from the table
// density (6.15e-13 kg/m^3 at the 500 km node).
#include "propagation/coupled_propagators/_coupled_dynamics.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>

int main() {
  using namespace omni::propagation;
  Runtime runtime;
  runtime.mu = 3.986004418e14;
  runtime.radius = 6378137.0;
  runtime.mass = 1.0;
  runtime.zonals = Eigen::VectorXd::Zero(5);
  runtime.normals = Eigen::MatrixXd(1, 3);
  runtime.normals << 0.0, 0.0, 1.0;
  runtime.arms = Eigen::MatrixXd::Zero(1, 3);
  runtime.areas = Eigen::VectorXd::Constant(1, 1.0);
  runtime.drag_coefficients = Eigen::VectorXd::Constant(1, 2.0);
  runtime.optical_coefficients = Eigen::MatrixXd::Zero(1, 3);
  runtime.drag_force = true;
  runtime.atmosphere_kind = 2;
  runtime.smad = std::make_shared<const omni::environment::SMADAtmosphere>();

  const double r = (6378.1363 + 500.0) * 1000.0;
  const double v = std::sqrt(runtime.mu / r);
  Vector y = Vector::Zero(13);
  y[0] = 1.0;
  y[7] = r;
  y[12] = v;
  const Vector dy = derivative(y, 2451545.0, runtime);

  const Eigen::Vector3d v_rel(0.0, -7.2921150e-5 * r, v);
  const double speed = v_rel.norm();
  const Eigen::Vector3d drag =
      -0.5 * 6.15e-13 * speed * 1.0 * 2.0 * (v_rel.z() / speed) * v_rel;
  const Eigen::Vector3d gravity(-runtime.mu / (r * r), 0.0, 0.0);
  const Eigen::Vector3d accel = dy.segment<3>(10);
  if ((accel - gravity - drag).norm() > 1e-9 * drag.norm()) {
    throw std::runtime_error("SMAD drag acceleration mismatch");
  }

  // An unset atmosphere with drag enabled is an error, not a silent default.
  runtime.atmosphere_kind = 0;
  bool threw = false;
  try {
    (void)derivative(y, 2451545.0, runtime);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  if (!threw) {
    throw std::runtime_error("drag without an atmosphere must throw");
  }
  return 0;
}
