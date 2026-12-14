// Body-fixed force kernel against hand-computed values: r x F, the body to
// inertial rotation of a 90 deg turn, and the shared noise realisation.
#include "check.hpp"
#include "dynamics/body_fixed_force_model/body_fixed.hpp"
#include "helpers/random/philox.hpp"
#include <cmath>
using namespace omni::dynamics;
int main() {
  const Q identity(1, 0, 0, 0);
  // Point (0, 0.1, 0) m, force (1e-3, 0, 0) N: r x F = (0, 0, -1e-4) N m.
  auto [force_i, torque_b] = body_fixed_force(identity, V(1e-3, 0, 0),
                                              V(0, 0.1, 0), M::Zero(), 0, 0);
  CHECK((force_i - V(1e-3, 0, 0)).norm() == 0.0);
  CHECK((torque_b - V(0, 0, -1e-4)).norm() < 1e-20);
  // Through the center of mass (zero arm): no torque.
  auto through = body_fixed_force(identity, V(1e-3, 2e-3, 0), V::Zero(),
                                  M::Zero(), 0, 0);
  CHECK(through.second.norm() == 0.0);

  // q_b_from_i = [cos 45, 0, 0, sin 45] maps inertial -y onto body +x, so a
  // body +x force is inertial -y.
  const double h = std::sqrt(0.5);
  auto turned = body_fixed_force(Q(h, 0, 0, h), V(1, 0, 0), V::Zero(),
                                 M::Zero(), 0, 0);
  CHECK((turned.first - V(0, -1, 0)).norm() < 1e-15);

  // Noise: F = F0 + L z, and the torque uses the same noisy force.
  const M factor = 1e-4 * M::Identity();
  const auto z = omni::helpers::random::standard_normals(5, 11, 0x60000002u, 3);
  const V noisy = V(1e-3, 0, 0) + factor * V(z[0], z[1], z[2]);
  CHECK((body_fixed_force_body(V(1e-3, 0, 0), factor, 5, 11, 0x60000002u) -
         noisy).norm() == 0.0);
  auto both = body_fixed_force(identity, V(1e-3, 0, 0), V(0, 0.1, 0), factor,
                               5, 11, 0x60000002u);
  CHECK((both.first - noisy).norm() < 1e-18);
  CHECK((both.second - V(0, 0.1, 0).cross(noisy)).norm() < 1e-20);
  // Without noise no draw is made and the force comes back exactly.
  CHECK(body_fixed_force_body(V(1, 2, 3), M::Zero(), 5, 11) == V(1, 2, 3));
}
