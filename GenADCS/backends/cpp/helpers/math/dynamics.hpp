// Rotational dynamics in body axes: rad/s, N·m, kg·m² and N·m·s.
// See docs/source/CONVENTIONS.md.
#ifndef ADCS_OMNI_HELPERS_DYNAMICS_HPP
#define ADCS_OMNI_HELPERS_DYNAMICS_HPP

#include <Eigen/Core>

namespace omni::math {
/// @brief Compute rigid-body angular acceleration from Euler's rotational equations.
/// @param angular_velocity Body angular velocity [wx, wy, wz] in rad/s.
/// @param torque Net external torque in the body frame in N*m.
/// @param inertia 3x3 inertia tensor in the body frame in kg*m^2.
/// @return Body angular acceleration [dwx, dwy, dwz] in rad/s^2.
Eigen::Vector3d
rigid_body_angular_acceleration(const Eigen::Vector3d &angular_velocity,
                                const Eigen::Vector3d &torque,
                                const Eigen::Matrix3d &inertia);
/// @brief Compute spacecraft bus angular acceleration coupled with reaction wheels.
/// @param angular_velocity Body angular velocity [wx, wy, wz] in rad/s.
/// @param wheel_momentum Absolute axial momenta (relative momentum plus rotor inertia times projected body rate) in N*m*s.
/// @param wheel_axes (N, 3) matrix of wheel spin axes in the body frame.
/// @param torque External torque plus wheel reaction torque on the body in N*m.
/// @param bus_inertia Effective bus inertia after subtracting the axial rotor inertias in kg*m^2.
/// @return Body angular acceleration [dwx, dwy, dwz] in rad/s^2.
Eigen::Vector3d wheel_coupled_angular_acceleration(
    const Eigen::Vector3d &angular_velocity,
    const Eigen::VectorXd &wheel_momentum,
    const Eigen::Matrix<double, Eigen::Dynamic, 3> &wheel_axes,
    const Eigen::Vector3d &torque, const Eigen::Matrix3d &bus_inertia);
/// @brief Derivative of relative rotor momenta in N*m.
/// @param motor_torque Torque on the rotors, opposite to the body commands.
/// @param angular_acceleration Body angular acceleration in rad/s^2.
/// @param wheel_axes Unit wheel spin axes as rows in the body frame.
/// @param wheel_inertias Positive spin inertias in kg*m^2, one per rotor.
Eigen::VectorXd relative_wheel_momentum_derivative(
    const Eigen::VectorXd &motor_torque,
    const Eigen::Vector3d &angular_acceleration,
    const Eigen::Matrix<double, Eigen::Dynamic, 3> &wheel_axes,
    const Eigen::VectorXd &wheel_inertias);
/// @deprecated Assumes unit spin inertias. Use relative_wheel_momentum_derivative.
/// @param wheel_torque Applied motor torques on each wheel in N*m.
/// @param angular_acceleration Body angular acceleration in rad/s^2.
/// @param wheel_axes (N, 3) matrix of wheel spin axes in the body frame.
/// @return Time derivative of wheel angular momenta in N*m.
Eigen::VectorXd wheel_momentum_derivative(
    const Eigen::VectorXd &wheel_torque,
    const Eigen::Vector3d &angular_acceleration,
    const Eigen::Matrix<double, Eigen::Dynamic, 3> &wheel_axes);
} // namespace omni::math

#endif // ADCS_OMNI_HELPERS_DYNAMICS_HPP
