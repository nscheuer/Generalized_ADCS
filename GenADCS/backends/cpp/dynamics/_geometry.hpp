#pragma once
#include <Eigen/Dense>
namespace omni::dynamics {
using V = Eigen::Vector3d;
/// Scalar-first quaternion [w, x, y, z] as an Eigen vector. Eigen::Quaterniond stores it
/// scalar-last.
using QuatVector = Eigen::Vector4d;
using M = Eigen::Matrix3d;
M rotation(const QuatVector &q);
} // namespace omni::dynamics
