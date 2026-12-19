#pragma once
#include "../_geometry.hpp"
#include <utility>
namespace omni::dynamics {
/// Compute projected-area aerodynamic drag inertial force and body torque using a precomputed DCM.
std::pair<V, V> drag_with_rot(const V &velocity, const M &rot, double density,
                              const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas,
                              const Eigen::VectorXd &cd, const Eigen::MatrixXd &arms,
                              bool compute_force, bool compute_torque);

/// Compute projected-area aerodynamic drag force or torque.
/// @param velocity Relative velocity in inertial coordinates [m/s].
/// @param q Attitude quaternion transforming inertial to body coordinates.
/// @param density Atmospheric mass density [kg/m^3].
/// @param normals Unit outward panel normals in body coordinates (N x 3).
/// @param areas Panel surface areas [m^2] (length N).
/// @param cd Panel drag coefficients (length N).
/// @param arms Panel center-of-pressure moment arms in body coordinates [m] (N x 3).
/// @param torque If true, return body-frame torque [N m]; otherwise inertial-frame force [N].
/// @return Drag force [N] (inertial) or torque [N m] (body).
V drag(const V &velocity, const QuatVector &q, double density, const Eigen::MatrixXd &normals,
       const Eigen::VectorXd &areas, const Eigen::VectorXd &cd, const Eigen::MatrixXd &arms,
       bool torque);
} // namespace omni::dynamics
