// Attitude kinematics. The scalar-first quaternion maps GCRF to body and the
// rate is in body axes. See docs/source/CONVENTIONS.md.
#ifndef ADCS_OMNI_HELPERS_DERIVATIVES_HPP
#define ADCS_OMNI_HELPERS_DERIVATIVES_HPP

#include <Eigen/Core>

namespace omni::math {
/// @brief Compute the time derivative of the attitude quaternion.
/// @param q Attitude quaternion [w, x, y, z].
/// @param omega Body angular velocity [wx, wy, wz] in rad/s.
/// @return Quaternion time derivative [dw, dx, dy, dz].
Eigen::Vector4d quaternion_derivative(const Eigen::Vector4d &q,
                                      const Eigen::Vector3d &omega);
/// @brief Compute the 4x3 quaternion rate matrix G(q) such that dq/dt = G(q) * omega.
/// @param q Attitude quaternion [w, x, y, z].
/// @return 4x3 quaternion rate matrix.
Eigen::Matrix<double, 4, 3> quaternion_rate_matrix(const Eigen::Vector4d &q);
/// @brief Recover body angular velocity from a quaternion and its time derivative.
/// @param q Attitude quaternion [w, x, y, z].
/// @param qdot Quaternion time derivative [dw, dx, dy, dz].
/// @return Body angular velocity [wx, wy, wz] in rad/s.
Eigen::Vector3d
angular_velocity_from_quaternion_derivative(const Eigen::Vector4d &q,
                                            const Eigen::Vector4d &qdot);
/// @brief Compute the 4x4 Jacobian of q / ||q|| with respect to q.
/// @param quaternion Nonzero 4-element quaternion.
/// @return 4x4 normalization Jacobian matrix.
Eigen::Matrix4d
quaternion_normalization_jacobian(const Eigen::Vector4d &quaternion);
/// @brief Compute the 3x4 Jacobian of a rotated vector with respect to the quaternion.
/// Exact only for a unit quaternion and a perturbation tangent to the unit
/// sphere (dq . q = 0). Project a general perturbation with (I - q q^T) first.
/// @param q Attitude quaternion [w, x, y, z].
/// @param vector 3D vector in the inertial frame.
/// @return 3x4 Jacobian matrix.
Eigen::Matrix<double, 3, 4>
rotated_vector_quaternion_jacobian(const Eigen::Vector4d &q,
                                   const Eigen::Vector3d &vector);
/// @brief Convert an attitude quaternion to ZYX (3-2-1) Euler angles of the
/// body frame relative to the inertial frame:
/// C_body<-inertial = R1(roll) R2(pitch) R3(yaw).
/// @param q Unit body-from-inertial attitude quaternion [w, x, y, z].
/// @return Euler angles [roll, pitch, yaw] in radians. Pitch lies in
/// [-pi/2, pi/2]; at pitch = +-pi/2 roll and yaw are not separately defined.
Eigen::Vector3d quaternion_to_euler321(const Eigen::Vector4d &q);
} // namespace omni::math

#endif // ADCS_OMNI_HELPERS_DERIVATIVES_HPP
