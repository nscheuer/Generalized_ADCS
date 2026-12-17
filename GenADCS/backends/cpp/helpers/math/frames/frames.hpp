// Rotations between GCRF and body axes. The scalar-first quaternion maps
// GCRF to body. See docs/source/CONVENTIONS.md.
#ifndef ADCS_OMNI_FRAMES_FRAMES_HPP
#define ADCS_OMNI_FRAMES_FRAMES_HPP

#include <Eigen/Core>

namespace omni::frames {
using Vector3 = Eigen::Vector3d;
using Quaternion = Eigen::Matrix<double, 4, 1>;
using Matrix3 = Eigen::Matrix3d;

/// @brief Compute the 3x3 direction cosine matrix from inertial to body frame.
Matrix3
inertial_to_body_matrix(const Quaternion &quaternion_body_from_inertial);
/// @brief Compute the 3x3 direction cosine matrix from body to inertial frame.
Matrix3
body_to_inertial_matrix(const Quaternion &quaternion_body_from_inertial);
/// @brief Rotate a 3D vector from inertial to body frame.
Vector3 inertial_to_body(const Vector3 &vector_inertial,
                         const Quaternion &quaternion_body_from_inertial);
/// @brief Rotate a 3D vector from body to inertial frame.
Vector3 body_to_inertial(const Vector3 &vector_body,
                         const Quaternion &quaternion_body_from_inertial);
/// @brief Transform a 3D vector using a 3x3 rotation matrix.
Vector3 transform_vector(const Vector3 &vector,
                         const Matrix3 &source_to_target);
/// @brief Transform a 3x3 covariance matrix: R * P * R^T.
Matrix3 transform_covariance(const Matrix3 &covariance_source,
                             const Matrix3 &source_to_target);
} // namespace omni::frames

#endif // ADCS_OMNI_FRAMES_FRAMES_HPP
