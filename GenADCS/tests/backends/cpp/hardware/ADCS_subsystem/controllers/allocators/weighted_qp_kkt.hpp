#pragma once

// Independent optimality check for the weighted box-constrained allocation
//   min ||W (M u - tau)||^2,  |u_i| <= u_max_i,  M = [A_rw  -[B]x A_mtq].
// Written from the KKT conditions of that problem; it does not call the
// allocator code under test.

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

namespace weighted_qp_test {

inline Eigen::MatrixXd torque_columns(const Eigen::MatrixXd &a_rw,
                                      const Eigen::MatrixXd &a_mtq,
                                      const Eigen::Vector3d &b_body) {
  Eigen::MatrixXd m(3, a_rw.cols() + a_mtq.cols());
  for (Eigen::Index j = 0; j < a_rw.cols(); ++j) {
    m.col(j) = a_rw.col(j);
  }
  for (Eigen::Index j = 0; j < a_mtq.cols(); ++j) {
    const Eigen::Vector3d a = a_mtq.col(j);
    // Keep the copy three scalars wide even when Eigen enables AVX.
    const Eigen::Vector3d torque = a.cross(b_body);
    for (Eigen::Index i = 0; i < 3; ++i) {
      m(i, a_rw.cols() + j) = torque[i];
    }
  }
  return m;
}

// Square-root weight of the direction-weighted problem.
inline Eigen::Matrix3d qpw_weight(const Eigen::Vector3d &tau, double w_par,
                                  double w_perp) {
  const Eigen::Vector3d t = tau.normalized();
  const Eigen::Matrix3d p_par = t * t.transpose();
  return std::sqrt(w_par) * p_par +
         std::sqrt(w_perp) * (Eigen::Matrix3d::Identity() - p_par);
}

// Square-root weight of the body-rate-weighted problem.
inline Eigen::Matrix3d qpg_weight(const Eigen::Vector3d &omega, double gamma) {
  const double om2 = omega.squaredNorm();
  if (om2 < 1e-12 || std::abs(gamma) < 1e-15) {
    return Eigen::Matrix3d::Identity();
  }
  return Eigen::Matrix3d::Identity() + gamma * omega * omega.transpose() / om2;
}

// True when u is feasible and satisfies the KKT sign conditions, with the
// gradient scaled to the dimensionless problem on [-1, 1].
inline bool satisfies_kkt(const Eigen::Matrix3d &w, const Eigen::MatrixXd &m,
                          const Eigen::Vector3d &tau, const Eigen::VectorXd &u,
                          const Eigen::VectorXd &u_max, double tol) {
  const Eigen::MatrixXd wm = w * m;
  const Eigen::Vector3d wt = w * tau;
  double scale = wt.norm();
  for (Eigen::Index i = 0; i < m.cols(); ++i) {
    scale = std::max(scale, wm.col(i).norm() * u_max[i]);
  }
  if (scale == 0.0) {
    return true;
  }
  const Eigen::VectorXd g = wm.transpose() * (wm * u - wt);
  for (Eigen::Index i = 0; i < m.cols(); ++i) {
    const double gi = g[i] * u_max[i] / (scale * scale);
    const double lim = u_max[i];
    if (std::abs(u[i]) > lim * (1.0 + 1e-12) + 1e-300) {
      return false;
    }
    if (u[i] >= lim * (1.0 - 1e-9)) {
      if (gi > tol) {
        return false;
      }
    } else if (u[i] <= -lim * (1.0 - 1e-9)) {
      if (gi < -tol) {
        return false;
      }
    } else if (std::abs(gi) > tol) {
      return false;
    }
  }
  return true;
}

// Weighted objective ||W (M u - tau)||^2.
inline double objective(const Eigen::Matrix3d &w, const Eigen::MatrixXd &m,
                        const Eigen::Vector3d &tau, const Eigen::VectorXd &u) {
  return (w * (m * u - tau)).squaredNorm();
}

// Deterministic pseudo-random numbers in [-1, 1) (64-bit LCG, Knuth MMIX).
class Lcg {
public:
  explicit Lcg(unsigned long long seed) : state_(seed) {}
  double next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state_ >> 11) / 4503599627370496.0 - 1.0;
  }

private:
  unsigned long long state_;
};

} // namespace weighted_qp_test
