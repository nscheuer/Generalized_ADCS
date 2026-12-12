#include "linftyallocator.hpp"
#include "lpallocator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace omni::hardware::controllers {

namespace {
// (A+)^T and A have the same null space. For a scaled command v,
// u_base.dot(v) = gain * ||u_base||^2, so the box bounds the gain.
void recover_bounded(Eigen::VectorXd &u, const Eigen::VectorXd &u_base,
                     const Eigen::Ref<const Eigen::MatrixXd> &a_pinv,
                     const Eigen::Ref<const Eigen::MatrixXd> &null_proj,
                     const Eigen::Ref<const Eigen::VectorXd> &max_torque) {
  const double norm_sq = u_base.squaredNorm();
  const double support = u_base.cwiseAbs().dot(max_torque);
  if (norm_sq == 0.0 || support < norm_sq || !std::isfinite(support))
    return;
  const Eigen::MatrixXd axes = a_pinv.transpose();
  const Eigen::Vector3d target = (support / norm_sq) * (axes * u_base);
  const auto peak =
      allocate_lp(target, axes, Eigen::MatrixXd(3, 0), Eigen::Vector3d::Zero(),
                  max_torque, Eigen::VectorXd(0))
          .first;
  // Scaling the boundary point back minimizes peak fractional utilization.
  // Preserve the old saturation policy if the full request is infeasible.
  const double gain = peak.dot(u_base) / norm_sq;
  if (gain >= 1.0 - 1e-12) {
    const Eigen::VectorXd trial = peak / std::max(gain, 1.0);
    const Eigen::VectorXd delta = trial - u_base;
    if ((delta - null_proj * delta).norm() <= 1e-10 * std::sqrt(norm_sq))
      u = trial;
  }
}
} // namespace

Eigen::VectorXd
allocate_linfinity(const Eigen::Vector3d &tau_c,
                   const Eigen::Ref<const Eigen::MatrixXd> &a_pinv,
                   const Eigen::Ref<const Eigen::MatrixXd> &null_basis,
                   const Eigen::Ref<const Eigen::MatrixXd> &null_proj,
                   const Eigen::Ref<const Eigen::VectorXd> &u_0,
                   const Eigen::Ref<const Eigen::VectorXd> &max_torque) {
  if (a_pinv.cols() != 3) {
    throw std::invalid_argument("a_pinv must have 3 columns");
  }
  if (null_basis.rows() != a_pinv.rows()) {
    throw std::invalid_argument("null_basis must have one row per wheel");
  }
  check_nullspace_sizes(a_pinv.rows(), null_proj, u_0, max_torque);
  const Eigen::VectorXd u_base = a_pinv * tau_c;
  const Eigen::Index r = null_basis.cols();
  if (r == 0) {
    return saturate_wheels(u_base, max_torque);
  }

  const Eigen::Index n_w = u_base.size();
  Eigen::VectorXd u;
  if (r == 1) {
    const Eigen::VectorXd v = null_basis.col(0);
    Eigen::VectorXd best_u = u_base;
    double best_max = 0.0;
    for (Eigen::Index i = 0; i < n_w; ++i) {
      const double a = std::abs(best_u[i]);
      if (a > best_max) {
        best_max = a;
      }
    }
    for (Eigen::Index i = 0; i < n_w; ++i) {
      for (Eigen::Index j = i + 1; j < n_w; ++j) {
        for (const double sgn : {1.0, -1.0}) {
          const double denom = v[i] - sgn * v[j];
          if (std::abs(denom) > 1e-12) {
            const double z = -(u_base[i] - sgn * u_base[j]) / denom;
            double cand_max = 0.0;
            for (Eigen::Index k = 0; k < n_w; ++k) {
              const double a = std::abs(u_base[k] + z * v[k]);
              if (a > cand_max) {
                cand_max = a;
              }
            }
            if (cand_max < best_max) {
              best_max = cand_max;
              best_u = u_base + z * v;
            }
          }
        }
      }
    }
    u = best_u;
  } else {
    Eigen::VectorXd z = Eigen::VectorXd::Zero(r);
    u = u_base;
    Eigen::VectorXd best_u = u_base;
    double best_max = 0.0;
    for (Eigen::Index i = 0; i < n_w; ++i) {
      const double a = std::abs(best_u[i]);
      if (a > best_max) {
        best_max = a;
      }
    }
    for (int it = 0; it < 40; ++it) {
      Eigen::Index k_max = 0;
      double u_max = std::abs(u[0]);
      for (Eigen::Index i = 1; i < n_w; ++i) {
        const double a = std::abs(u[i]);
        if (a > u_max) {
          u_max = a;
          k_max = i;
        }
      }
      if (u_max < best_max) {
        best_max = u_max;
        best_u = u;
      }
      const double sgn = (u[k_max] >= 0.0) ? 1.0 : -1.0;
      const Eigen::VectorXd g = sgn * null_basis.row(k_max).transpose();
      const double g_norm = g.norm();
      if (g_norm <= 1e-12) {
        break;
      }
      const double step =
          (0.4 * best_max / std::sqrt(static_cast<double>(it + 1))) / g_norm;
      z -= step * g;
      u = u_base + null_basis * z;
    }
    u = best_u;
  }

  if ((u.cwiseAbs().array() > max_torque.array()).any())
    recover_bounded(u, u_base, a_pinv, null_proj, max_torque);
  const Eigen::VectorXd u_null = null_proj * u_0;
  return apply_nullspace_desaturation(u, u_null, max_torque);
}

} // namespace omni::hardware::controllers
