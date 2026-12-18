#include "static.hpp"
#include <cmath>
#include <stdexcept>
namespace omni::dynamics {
V gravity_gradient_with_rot(const V &p, const M &rot, const M &inertia, double mu) {
  const double radius = p.norm();
  if (radius == 0) {
    throw std::invalid_argument("gravity gradient is undefined at the body's centre");
  }
  const V radial = rot * (p / radius);
  return (3 * mu / std::pow(radius, 3)) * V(radial.cross(inertia * radial));
}

V gravity_gradient(const V &p, const QuatVector &q, const M &inertia, double mu) {
  return gravity_gradient_with_rot(p, rotation(q), inertia, mu);
}
} // namespace omni::dynamics
