#include "hardware/ADCS_subsystem/state_layout.hpp"

#include "goal.hpp"

#include "helpers/math/rotations/rotation_types.hpp"

#include <Eigen/Geometry>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni::hardware::goals {

void validate_reference_state(const Eigen::Ref<const Eigen::VectorXd> &state) {
  if (state.size() < layout::BASE_SIZE || !state.allFinite()) {
    throw std::invalid_argument(
        "goal state must have a finite 13-element spacecraft-state prefix");
  }
  if (state.head<4>().norm() == 0.0) {
    throw std::invalid_argument("goal state quaternion must be nonzero");
  }
}

Quaternion validate_quaternion(const Eigen::Ref<const Eigen::Vector4d> &quaternion) {
  if (!quaternion.allFinite()) {
    throw std::invalid_argument("quaternion must be a finite 4-element vector");
  }
  const double norm = quaternion.norm();
  if (norm == 0.0) {
    throw std::invalid_argument("quaternion must be nonzero");
  }
  return quaternion / norm;
}

Vector3 validate_vector(const Eigen::Ref<const Eigen::Vector3d> &vector,
                        const std::string &name) {
  if (!vector.allFinite()) {
    throw std::invalid_argument(name + " must be a finite 3-element vector");
  }
  const double norm = vector.norm();
  if (norm == 0.0) {
    throw std::invalid_argument(name + " must be nonzero");
  }
  return vector / norm;
}

namespace detail {

Quaternion triad_quaternion(const Vector3 &i0, const Vector3 &i_roll,
                            const Vector3 &b0, const Vector3 &b_roll) {
  Vector3 i1 = i_roll - i_roll.dot(i0) * i0;
  i1.normalize();
  const Vector3 i2 = i0.cross(i1);

  Vector3 b1 = b_roll - b_roll.dot(b0) * b0;
  b1.normalize();
  const Vector3 b2 = b0.cross(b1);

  Eigen::Matrix3d inertial_basis;
  inertial_basis.col(0) = i0;
  inertial_basis.col(1) = i1;
  inertial_basis.col(2) = i2;

  Eigen::Matrix3d body_basis;
  body_basis.col(0) = b0;
  body_basis.col(1) = b1;
  body_basis.col(2) = b2;

  return omni::rotations::dcm_to_quaternion(body_basis *
                                            inertial_basis.transpose());
}

Quaternion shortest_arc_goal_quaternion(const Quaternion &q_cur,
                                        const Vector3 &inertial_dir,
                                        const Vector3 &body_dir) {
  const Quaternion q = q_cur.normalized();
  const Eigen::Matrix3d dcm_cur = omni::rotations::quaternion_to_dcm(q);
  Vector3 u_b = dcm_cur * inertial_dir;
  const double u_b_norm = u_b.norm();
  if (u_b_norm > 0.0) {
    u_b /= u_b_norm;
  }

  const double c = u_b.dot(body_dir);
  Vector3 v = u_b.cross(body_dir);
  // Near opposition the cross product is mostly rounding error; its part
  // along the boresight tilts the slew. Keep only the perpendicular part.
  v -= v.dot(body_dir) * body_dir;
  const double sin2 = v.squaredNorm();
  // Near opposition 1 + cos(theta) can round to zero while the axis
  // is still well resolved. Use sin²(theta) / (1 - cos(theta)) instead.
  constexpr double tol = 4.0 * std::numeric_limits<double>::epsilon();
  Quaternion dq;
  if (c < 0.0 && sin2 <= tol * tol) {
    const Vector3 e =
        std::abs(body_dir[0]) < 0.9 ? Vector3(1.0, 0.0, 0.0)
                                    : Vector3(0.0, 1.0, 0.0);
    const Vector3 k = body_dir.cross(e).normalized();
    dq << 0.0, k[0], k[1], k[2];
  } else {
    const double scalar = c < 0.0 ? sin2 / (1.0 - c) : 1.0 + c;
    dq << scalar, v[0], v[1], v[2];
    dq.normalize();
  }

  Quaternion q_goal;
  q_goal[0] = dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2] - dq[3] * q[3];
  q_goal[1] = dq[0] * q[1] + dq[1] * q[0] + dq[2] * q[3] - dq[3] * q[2];
  q_goal[2] = dq[0] * q[2] - dq[1] * q[3] + dq[2] * q[0] + dq[3] * q[1];
  q_goal[3] = dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1] + dq[3] * q[0];
  return q_goal.normalized();
}

} // namespace detail

} // namespace omni::hardware::goals
