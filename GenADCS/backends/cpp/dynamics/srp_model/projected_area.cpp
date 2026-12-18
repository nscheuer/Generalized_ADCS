#include "projected_area.hpp"
#include <cmath>
#include <stdexcept>
namespace omni::dynamics {
std::pair<V, V> srp_with_rot(const V &position, const V &sun, const M &rot,
                             const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas,
                             const Eigen::MatrixXd &optical, const Eigen::MatrixXd &arms,
                             double illumination, bool compute_force, bool compute_torque) {
  const V delta = sun - position;
  const double distance = delta.norm();
  if (distance == 0) {
    throw std::invalid_argument("spacecraft and Sun positions coincide");
  }
  const V direction = rot * (delta / distance);
  // 1361 W/m^2 is the nominal total solar irradiance of IAU 2015 Resolution B3
  // (Prsa et al., Astron. J. 152, 41, 2016, doi:10.3847/0004-6256/152/2/41). See
  // docs/source/contributing/citations.rst.
  const double pressure =
      (1361.0 / 299792458.0) * std::pow(149597870700.0 / distance, 2) * illumination;
  V force_b = V::Zero();
  V torque_b = V::Zero();
  for (int i = 0; i < areas.size(); ++i) {
    const V normal = normals.row(i);
    const double cosine = normal.dot(direction);
    if (cosine > 0) {
      const double spec = optical(i, 0), diff = optical(i, 1), abs = optical(i, 2);
      const V f = -pressure * areas[i] * cosine *
                  ((abs + diff) * direction + (2 * spec * cosine + 2 * diff / 3) * normal);
      if (compute_force) {
        force_b += f;
      }
      if (compute_torque) {
        torque_b += V(arms.row(i).transpose()).cross(f);
      }
    }
  }
  return {compute_force ? V(rot.transpose() * force_b) : V::Zero(), torque_b};
}

V srp(const V &position, const V &sun, const QuatVector &q, const Eigen::MatrixXd &normals,
      const Eigen::VectorXd &areas, const Eigen::MatrixXd &optical, const Eigen::MatrixXd &arms,
      double illumination, bool torque) {
  const auto [force_i, torque_b] = srp_with_rot(position, sun, rotation(q), normals, areas, optical,
                                                arms, illumination, !torque, torque);
  return torque ? torque_b : force_i;
}
} // namespace omni::dynamics
