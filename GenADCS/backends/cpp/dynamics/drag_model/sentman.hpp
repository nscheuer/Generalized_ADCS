#pragma once
#include "../_geometry.hpp"
#include <utility>
namespace omni::dynamics {
/// Gas-surface parameters of the Sentman free-molecular drag model.
struct SentmanParameters {
  double gas_temperature = 900.0;   ///< Free-stream gas temperature [K].
  double wall_temperature = 300.0;  ///< Panel temperature [K].
  double accommodation = 0.93;      ///< Energy accommodation coefficient [-].
  double molecular_mass_amu = 16.0; ///< Mean molecular mass [amu].
};
/// Throw std::invalid_argument unless the parameters are finite, the gas
/// temperature and molecular mass positive, the wall temperature non-negative
/// and the accommodation in [0, 1].
void validate_sentman_parameters(const SentmanParameters &p);
/// Speed ratio S = V / sqrt(2 k T_inf / m).
double sentman_speed_ratio(double speed, double gas_temperature, double molecular_mass_amu);
/// Re-emission speed over flow speed, v_re / V (Koppenwallner form).
double sentman_reemission_ratio(double speed, double wall_temperature, double accommodation,
                                double molecular_mass_amu);
/// Per-panel Sentman drag and lift coefficients (C_D, C_L).
/// @param velocity_b Velocity relative to the atmosphere, body frame [m/s].
/// @param normals Unit outward panel normals, body frame (N x 3).
std::pair<Eigen::VectorXd, Eigen::VectorXd> sentman_coefficients(const V &velocity_b,
                                                                 const Eigen::MatrixXd &normals,
                                                                 const SentmanParameters &p);
/// Force on every panel in the body frame [N] (N x 3).
Eigen::MatrixXd sentman_face_forces(const V &velocity_b, double density,
                                    const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas,
                                    const SentmanParameters &p);
/// Sentman aerodynamic inertial force and body torque using a precomputed DCM.
std::pair<V, V> sentman_drag_with_rot(const V &velocity, const M &rot, double density,
                                      const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas,
                                      const Eigen::MatrixXd &arms, const SentmanParameters &p,
                                      bool compute_force, bool compute_torque);

/// Sentman aerodynamic force or torque.
/// @param velocity Relative velocity in inertial coordinates [m/s].
/// @param q Attitude quaternion transforming inertial to body coordinates.
/// @param density Atmospheric mass density [kg/m^3].
/// @param normals Unit outward panel normals in body coordinates (N x 3).
/// @param areas Panel surface areas [m^2] (length N).
/// @param arms Panel moment arms in body coordinates [m] (N x 3).
/// @param p Gas-surface parameters.
/// @param torque If true, return body-frame torque [N m]; otherwise
/// inertial-frame force [N].
V sentman_drag(const V &velocity, const QuatVector &q, double density,
               const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas,
               const Eigen::MatrixXd &arms, const SentmanParameters &p, bool torque);
} // namespace omni::dynamics
