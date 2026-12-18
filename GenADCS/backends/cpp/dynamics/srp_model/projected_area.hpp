#pragma once
#include "../_geometry.hpp"
namespace omni::dynamics {
/// Compute projected-area solar radiation pressure force or torque.
/// @param position Spacecraft inertial position [m].
/// @param sun Sun inertial position [m].
/// @param q Attitude quaternion transforming inertial to body coordinates.
/// @param normals Unit outward panel normals in body coordinates (N x 3).
/// @param areas Panel surface areas [m^2] (length N).
/// @param optical Panel optical coefficients (specular, diffuse, absorptive) (N x 3).
/// @param arms Panel center-of-pressure moment arms in body coordinates [m] (N x 3).
/// @param illumination Eclipse illumination factor in [0, 1].
/// @param torque If true, return body-frame torque [N m]; otherwise inertial-frame force [N].
/// @return SRP force [N] (inertial) or torque [N m] (body).
V srp(const V &position, const V &sun, const QuatVector &q, const Eigen::MatrixXd &normals,
      const Eigen::VectorXd &areas, const Eigen::MatrixXd &optical, const Eigen::MatrixXd &arms,
      double illumination, bool torque);
}
