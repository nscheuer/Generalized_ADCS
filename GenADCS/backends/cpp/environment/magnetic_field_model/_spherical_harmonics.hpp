#pragma once
#include <Eigen/Dense>
#include <utility>
namespace omni::environment {
Eigen::Vector3d eval_field(const Eigen::Vector3d &position, double jd,
                           const Eigen::MatrixXd &g, const Eigen::MatrixXd &h,
                           int nmax);
/// GCRF field [T] and its exact time derivative [T/s] for a spacecraft at
/// ``position`` moving at ``velocity``. ``g_dot`` and ``h_dot`` are the
/// coefficient rates [nT/s]. With ``R`` the GCRF-to-ECEF matrix and ``f`` the
/// Earth-fixed field, ``dB/dt = dR^T/dt f + R^T (grad f (dR/dt r + R v) +
/// f(g_dot, h_dot))``.
std::pair<Eigen::Vector3d, Eigen::Vector3d>
eval_field_and_rate(const Eigen::Vector3d &position, const Eigen::Vector3d &velocity, double jd,
                    const Eigen::MatrixXd &g, const Eigen::MatrixXd &h,
                    const Eigen::MatrixXd &g_dot, const Eigen::MatrixXd &h_dot, int nmax);
} // namespace omni::environment
