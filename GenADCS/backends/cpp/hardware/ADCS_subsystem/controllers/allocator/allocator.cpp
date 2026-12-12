#include "allocator.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace omni::hardware::controllers {

void check_nullspace_sizes(
    Eigen::Index n_w, const Eigen::Ref<const Eigen::MatrixXd> &null_proj,
    const Eigen::Ref<const Eigen::VectorXd> &u_0,
    const Eigen::Ref<const Eigen::VectorXd> &max_torque) {
  if (null_proj.rows() != n_w) {
    throw std::invalid_argument("null_proj must have one row per wheel");
  }
  if (null_proj.cols() != u_0.size()) {
    throw std::invalid_argument(
        "null_proj must have one column per entry of u_0");
  }
  if (max_torque.size() != n_w) {
    throw std::invalid_argument("max_torque must have one entry per wheel");
  }
}

void check_combined_sizes(
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole) {
  if (a_rw.rows() != 3) {
    throw std::invalid_argument("a_rw must have 3 rows");
  }
  if (a_mtq.rows() != 3) {
    throw std::invalid_argument("a_mtq must have 3 rows");
  }
  if (rw_max_torque.size() != a_rw.cols()) {
    throw std::invalid_argument(
        "rw_max_torque must have one entry per column of a_rw");
  }
  if (mtq_max_dipole.size() != a_mtq.cols()) {
    throw std::invalid_argument(
        "mtq_max_dipole must have one entry per column of a_mtq");
  }
}

Eigen::VectorXd saturate_wheels(Eigen::VectorXd u_rw,
                                const Eigen::Ref<const Eigen::VectorXd> &max_torque) {
  for (Eigen::Index i = 0; i < u_rw.size(); ++i) {
    const double lim = max_torque[i];
    if (u_rw[i] > lim) {
      u_rw[i] = lim;
    } else if (u_rw[i] < -lim) {
      u_rw[i] = -lim;
    }
  }
  return u_rw;
}

Eigen::VectorXd apply_nullspace_desaturation(
    const Eigen::Ref<const Eigen::VectorXd> &u_ctrl,
    const Eigen::Ref<const Eigen::VectorXd> &u_null,
    const Eigen::Ref<const Eigen::VectorXd> &max_torque) {
  double alpha = 1.0;
  for (Eigen::Index i = 0; i < u_ctrl.size(); ++i) {
    const double lim = max_torque[i];
    const double uc = u_ctrl[i];
    if (std::abs(uc) > lim) {
      alpha = 0.0;
      break;
    }
    const double d = u_null[i];
    if (d > 1e-15) {
      const double bound = (lim - uc) / d;
      if (bound < alpha) {
        alpha = bound;
      }
    } else if (d < -1e-15) {
      const double bound = (lim + uc) / (-d);
      if (bound < alpha) {
        alpha = bound;
      }
    }
  }
  if (alpha < 0.0) {
    alpha = 0.0;
  }
  Eigen::VectorXd u_rw = u_ctrl + alpha * u_null;
  return saturate_wheels(std::move(u_rw), max_torque);
}

Eigen::VectorXd desaturate_nullspace(
    const Eigen::Ref<const Eigen::VectorXd> &u_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &null_basis,
    const Eigen::Ref<const Eigen::MatrixXd> &null_proj,
    const Eigen::Ref<const Eigen::VectorXd> &u_0,
    const Eigen::Ref<const Eigen::VectorXd> &max_torque) {
  const Eigen::Index n_rw = u_rw.size();
  if (null_basis.rows() != n_rw) {
    throw std::invalid_argument("null_basis must have one row per wheel");
  }
  check_nullspace_sizes(n_rw, null_proj, u_0, max_torque);
  const Eigen::Index r = null_basis.cols();
  if (n_rw == 0 || r == 0 || u_0.size() == 0) {
    return u_rw;
  }
  const Eigen::VectorXd u_null = null_proj * u_0;
  double max_u_null = 0.0;
  for (Eigen::Index i = 0; i < n_rw; ++i) {
    const double val = std::abs(u_null[i]);
    if (val > max_u_null) {
      max_u_null = val;
    }
  }
  if (max_u_null <= 1e-15) {
    return u_rw;
  }

  bool within_bounds = true;
  for (Eigen::Index i = 0; i < n_rw; ++i) {
    if (std::abs(u_rw[i] + u_null[i]) > max_torque[i]) {
      within_bounds = false;
      break;
    }
  }
  if (within_bounds) {
    return u_rw + u_null;
  }

  if (r == 1) {
    double z_des = 0.0;
    for (Eigen::Index i = 0; i < n_rw; ++i) {
      z_des += null_basis(i, 0) * u_0[i];
    }
    double z_lo = -1e300;
    double z_hi = 1e300;
    for (Eigen::Index i = 0; i < n_rw; ++i) {
      const double lim = max_torque[i];
      if (lim <= 0.0) {
        continue;
      }
      const double vi = null_basis(i, 0);
      if (std::abs(vi) <= 1e-12) {
        continue;
      }
      double lo_i = (-lim - u_rw[i]) / vi;
      double hi_i = (lim - u_rw[i]) / vi;
      if (lo_i > hi_i) {
        std::swap(lo_i, hi_i);
      }
      if (lo_i > z_lo) {
        z_lo = lo_i;
      }
      if (hi_i < z_hi) {
        z_hi = hi_i;
      }
    }
    if (z_lo > 0.0) {
      z_lo = 0.0;
    }
    if (z_hi < 0.0) {
      z_hi = 0.0;
    }
    double z_star = z_des;
    if (z_star < z_lo) {
      z_star = z_lo;
    } else if (z_star > z_hi) {
      z_star = z_hi;
    }
    return saturate_wheels(u_rw + z_star * null_basis.col(0), max_torque);
  }

  double alpha = 1.0;
  for (Eigen::Index i = 0; i < n_rw; ++i) {
    const double lim = max_torque[i];
    if (lim <= 0.0) {
      continue;
    }
    const double ui = u_null[i];
    if (ui > 1e-15) {
      double cand = (lim - u_rw[i]) / ui;
      if (cand < 0.0) {
        cand = 0.0;
      }
      if (cand < alpha) {
        alpha = cand;
      }
    } else if (ui < -1e-15) {
      double cand = (-lim - u_rw[i]) / ui;
      if (cand < 0.0) {
        cand = 0.0;
      }
      if (cand < alpha) {
        alpha = cand;
      }
    }
  }
  return saturate_wheels(u_rw + alpha * u_null, max_torque);
}

} // namespace omni::hardware::controllers
