#include "projected_area.hpp"
namespace omni::dynamics {
std::pair<V, V> drag_with_rot(const V &velocity, const M &rot, double density,
                              const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas,
                              const Eigen::VectorXd &cd, const Eigen::MatrixXd &arms,
                              bool compute_force, bool compute_torque) {
  const V v = rot * velocity;
  const double speed = v.norm();
  V force_b = V::Zero();
  V torque_b = V::Zero();
  if (speed > 0 && density > 0) {
    if (compute_force) {
      for (int i = 0; i < areas.size(); ++i) {
        const double incidence = normals.row(i).dot(v) / speed;
        if (incidence > 0) {
          force_b += -0.5 * density * speed * areas[i] * cd[i] * incidence * v;
        }
      }
    }
    if (compute_torque) {
      for (int i = 0; i < areas.size(); ++i) {
        const double incidence = normals.row(i).dot(v) / speed;
        if (incidence > 0) {
          const V f = -0.5 * density * speed * areas[i] * cd[i] * incidence * v;
          torque_b += V(arms.row(i).transpose()).cross(f);
        }
      }
    }
  }
  return {compute_force ? V(rot.transpose() * force_b) : V::Zero(), torque_b};
}

V drag(const V &velocity, const QuatVector &q, double density, const Eigen::MatrixXd &normals,
       const Eigen::VectorXd &areas, const Eigen::VectorXd &cd, const Eigen::MatrixXd &arms,
       bool torque) {
  const auto [force_i, torque_b] =
      drag_with_rot(velocity, rotation(q), density, normals, areas, cd, arms, !torque, torque);
  return torque ? torque_b : force_i;
}
} // namespace omni::dynamics
