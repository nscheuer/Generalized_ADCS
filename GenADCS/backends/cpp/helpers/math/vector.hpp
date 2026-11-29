#ifndef ADCS_OMNI_HELPERS_VECTOR_HPP
#define ADCS_OMNI_HELPERS_VECTOR_HPP

#include <Eigen/Core>

namespace omni::math {
/// @brief Compute the 3D cross product left x right.
/// @param left First 3D vector.
/// @param right Second 3D vector.
/// @return Cross product left x right.
Eigen::Vector3d cross(const Eigen::Vector3d &left,
                      const Eigen::Vector3d &right);
/// @brief Compute the Euclidean (L2) norm of a vector.
/// @param vector Input vector.
/// @return Euclidean norm ||vector||_2.
double norm(const Eigen::VectorXd &vector);
/// @brief Normalize a vector, returning a zero vector if the norm is zero.
/// @param vector Input vector.
/// @return Unit vector or zero vector if ||vector|| == 0.
Eigen::VectorXd normalize(const Eigen::VectorXd &vector);
/// @brief Normalize a nonzero vector, throwing std::invalid_argument if zero.
/// @param vector Nonzero input vector.
/// @return Unit vector vector / ||vector||.
Eigen::VectorXd unit(const Eigen::VectorXd &vector);
/// @brief Construct the 3x3 skew-symmetric matrix [v]_x of a 3D vector.
/// @param vector 3D vector [x, y, z].
/// @return 3x3 skew-symmetric matrix.
Eigen::Matrix3d skew(const Eigen::Vector3d &vector);
} // namespace omni::math

#endif // ADCS_OMNI_HELPERS_VECTOR_HPP
