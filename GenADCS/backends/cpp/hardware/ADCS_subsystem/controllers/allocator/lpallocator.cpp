#include "lpallocator.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace omni::hardware::controllers {

namespace {

using RowMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

void pivot(RowMatrixXd &tableau, std::vector<int> &basis, int m,
           int n_active_cols, int rhs_col, int piv_r, int piv_c) {
  const double piv_val = tableau(piv_r, piv_c);
  for (int c = 0; c < n_active_cols; ++c) {
    tableau(piv_r, c) /= piv_val;
  }
  tableau(piv_r, rhs_col) /= piv_val;
  tableau(piv_r, piv_c) = 1.0;

  for (int r = 0; r <= m; ++r) {
    if (r == piv_r) {
      continue;
    }
    const double factor = tableau(r, piv_c);
    if (std::abs(factor) <= 1e-15) {
      continue;
    }
    for (int c = 0; c < n_active_cols; ++c) {
      tableau(r, c) -= factor * tableau(piv_r, c);
    }
    tableau(r, rhs_col) -= factor * tableau(piv_r, rhs_col);
    tableau(r, piv_c) = 0.0;
  }

  basis[piv_r] = piv_c;
}

void run_simplex(RowMatrixXd &tableau, std::vector<int> &basis, int m,
                 int n_active_cols, int rhs_col, int art_start,
                 int max_iter = 250) {
  constexpr double tol = 1e-11;
  for (int iter = 0; iter < max_iter; ++iter) {
    int enter_c = -1;
    for (int c = 0; c < n_active_cols; ++c) {
      if (tableau(m, c) < -tol) {
        enter_c = c;
        break;
      }
    }
    if (enter_c < 0) {
      break;
    }

    int leave_r = -1;
    double best_ratio = 1e300;
    int best_basis = 1000000000;
    for (int r = 0; r < m; ++r) {
      if (art_start >= 0 && basis[r] >= art_start) {
        continue;
      }
      const double a_rc = tableau(r, enter_c);
      if (a_rc > tol) {
        double rhs_val = tableau(r, rhs_col);
        if (rhs_val < 0.0) {
          rhs_val = 0.0;
        }
        const double ratio = rhs_val / a_rc;
        if (ratio < best_ratio - 1e-12 ||
            (std::abs(ratio - best_ratio) <= 1e-12 && basis[r] < best_basis)) {
          best_ratio = ratio;
          leave_r = r;
          best_basis = basis[r];
        }
      }
    }
    if (leave_r < 0) {
      break;
    }

    pivot(tableau, basis, m, n_active_cols, rhs_col, leave_r, enter_c);
  }
}

// Minimizes sum |y_k| subject to m_norm * y = b and |y_k| <= 1, using
// y = p - q with p, q >= 0 and p_k + q_k <= 1. Returns false if Phase I
// finds no feasible point.
bool min_effort(const Eigen::MatrixXd &m_norm, const Eigen::Vector3d &b,
                int n_a, Eigen::VectorXd &y) {
  y = Eigen::VectorXd::Zero(n_a);

  // rows: 3 torque eqs + n_a bound eqs + 1 obj row
  // cols: p (n_a), q (n_a), bound slacks (n_a), 3 artificials, rhs
  const int m = n_a + 3;
  const int n_non_art = 3 * n_a;
  const int n_all_vars = n_non_art + 3;
  const int rhs_col = n_all_vars;
  RowMatrixXd tableau = RowMatrixXd::Zero(m + 1, rhs_col + 1);
  std::vector<int> basis(m);

  for (int i = 0; i < 3; ++i) {
    const double sgn = (b[i] >= 0.0) ? 1.0 : -1.0;
    for (int k = 0; k < n_a; ++k) {
      tableau(i, k) = sgn * m_norm(i, k);
      tableau(i, n_a + k) = -sgn * m_norm(i, k);
    }
    tableau(i, rhs_col) = sgn * b[i];
    const int art_col = n_non_art + i;
    tableau(i, art_col) = 1.0;
    basis[i] = art_col;
  }

  for (int k = 0; k < n_a; ++k) {
    const int r = 3 + k;
    tableau(r, k) = 1.0;
    tableau(r, n_a + k) = 1.0;
    const int slack_col = 2 * n_a + k;
    tableau(r, slack_col) = 1.0;
    tableau(r, rhs_col) = 1.0;
    basis[r] = slack_col;
  }

  // Phase I objective: minimize sum of artificial variables
  for (int c = 0; c < n_non_art; ++c) {
    tableau(m, c) = -(tableau(0, c) + tableau(1, c) + tableau(2, c));
  }
  tableau(m, rhs_col) =
      -(tableau(0, rhs_col) + tableau(1, rhs_col) + tableau(2, rhs_col));

  run_simplex(tableau, basis, m, n_all_vars, rhs_col, -1);

  if (tableau(m, rhs_col) < -1e-9) {
    return false;
  }

  // Drive any zero-valued artificial variables out of the basis
  for (int r = 0; r < m; ++r) {
    if (basis[r] >= n_non_art) {
      int piv_c = -1;
      for (int c = 0; c < n_non_art; ++c) {
        if (std::abs(tableau(r, c)) > 1e-11) {
          piv_c = c;
          break;
        }
      }
      if (piv_c >= 0) {
        pivot(tableau, basis, m, n_non_art, rhs_col, r, piv_c);
      }
    }
  }

  // Phase II objective: minimize sum(p + q)
  for (int c = 0; c <= rhs_col; ++c) {
    tableau(m, c) = 0.0;
  }
  for (int c = 0; c < 2 * n_a; ++c) {
    tableau(m, c) = 1.0;
  }
  for (int r = 0; r < m; ++r) {
    if (basis[r] < 2 * n_a) {
      for (int c = 0; c < n_non_art; ++c) {
        tableau(m, c) -= tableau(r, c);
      }
      tableau(m, rhs_col) -= tableau(r, rhs_col);
    }
  }

  run_simplex(tableau, basis, m, n_non_art, rhs_col, n_non_art);

  for (int r = 0; r < m; ++r) {
    const int j = basis[r];
    if (j < n_a) {
      y[j] += tableau(r, rhs_col);
    } else if (j < 2 * n_a) {
      y[j - n_a] -= tableau(r, rhs_col);
    }
  }
  for (int k = 0; k < n_a; ++k) {
    y[k] = std::clamp(y[k], -1.0, 1.0);
  }
  return true;
}

} // namespace

std::pair<Eigen::VectorXd, Eigen::VectorXd> allocate_lp(
    const Eigen::Ref<const Eigen::Vector3d> &tau_ref,
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::Vector3d> &b_body,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole) {
  check_combined_sizes(a_rw, a_mtq, rw_max_torque, mtq_max_dipole);
  const int n_rw = static_cast<int>(a_rw.cols());
  const int n_mtq = static_cast<int>(a_mtq.cols());
  Eigen::VectorXd u_rw = Eigen::VectorXd::Zero(n_rw);
  Eigen::VectorXd u_mtq = Eigen::VectorXd::Zero(n_mtq);

  const double tau_norm = std::sqrt(tau_ref[0] * tau_ref[0] +
                                    tau_ref[1] * tau_ref[1] +
                                    tau_ref[2] * tau_ref[2]);
  if (tau_norm <= 1e-15 || (n_rw == 0 && n_mtq == 0)) {
    return {u_rw, u_mtq};
  }

  const int n_u = n_rw + n_mtq;
  Eigen::MatrixXd m_scaled = Eigen::MatrixXd::Zero(3, n_u);
  Eigen::VectorXd u_max = Eigen::VectorXd::Zero(n_u);

  for (int j = 0; j < n_rw; ++j) {
    const double lim = rw_max_torque[j];
    if (lim > 0.0) {
      u_max[j] = lim;
      m_scaled(0, j) = a_rw(0, j) * lim;
      m_scaled(1, j) = a_rw(1, j) * lim;
      m_scaled(2, j) = a_rw(2, j) * lim;
    }
  }

  const double bx = b_body[0];
  const double by = b_body[1];
  const double bz = b_body[2];
  for (int j = 0; j < n_mtq; ++j) {
    const double lim = mtq_max_dipole[j];
    if (lim > 0.0) {
      const int col = n_rw + j;
      u_max[col] = lim;
      const double ax = a_mtq(0, j);
      const double ay = a_mtq(1, j);
      const double az = a_mtq(2, j);
      // -[B]_x a = a x B
      m_scaled(0, col) = (ay * bz - az * by) * lim;
      m_scaled(1, col) = (az * bx - ax * bz) * lim;
      m_scaled(2, col) = (ax * by - ay * bx) * lim;
    }
  }

  double max_m_abs = 0.0;
  for (int j = 0; j < n_u; ++j) {
    for (int i = 0; i < 3; ++i) {
      const double val = std::abs(m_scaled(i, j));
      if (val > max_m_abs) {
        max_m_abs = val;
      }
    }
  }

  const double scale = (max_m_abs > tau_norm) ? max_m_abs : tau_norm;
  if (scale <= 1e-15) {
    return {u_rw, u_mtq};
  }

  std::vector<int> active_idx(n_u);
  int n_a = 0;
  for (int j = 0; j < n_u; ++j) {
    if (u_max[j] > 0.0) {
      double col_max = 0.0;
      for (int i = 0; i < 3; ++i) {
        const double val = std::abs(m_scaled(i, j));
        if (val > col_max) {
          col_max = val;
        }
      }
      if (col_max > 1e-14 * scale) {
        active_idx[n_a] = j;
        ++n_a;
      }
    }
  }

  if (n_a == 0) {
    return {u_rw, u_mtq};
  }

  // Tableau dimensions:
  // rows: 3 torque eqs + n_a upper-bound eqs for x + 1 upper-bound eq for T + 1 obj row
  const int m = n_a + 4;
  const int n_non_art = 2 * n_a + 2;
  const int n_all_vars = n_non_art + 3;
  const int rhs_col = n_all_vars;
  RowMatrixXd tableau = RowMatrixXd::Zero(m + 1, rhs_col + 1);
  std::vector<int> basis(m);

  for (int i = 0; i < 3; ++i) {
    double rhs_i = 0.0;
    for (int k = 0; k < n_a; ++k) {
      rhs_i += m_scaled(i, active_idx[k]) / scale;
    }
    if (rhs_i >= 0.0) {
      for (int k = 0; k < n_a; ++k) {
        tableau(i, k) = m_scaled(i, active_idx[k]) / scale;
      }
      tableau(i, n_a) = -tau_ref[i] / scale;
      tableau(i, rhs_col) = rhs_i;
    } else {
      for (int k = 0; k < n_a; ++k) {
        tableau(i, k) = -m_scaled(i, active_idx[k]) / scale;
      }
      tableau(i, n_a) = tau_ref[i] / scale;
      tableau(i, rhs_col) = -rhs_i;
    }
    const int art_col = n_non_art + i;
    tableau(i, art_col) = 1.0;
    basis[i] = art_col;
  }

  for (int k = 0; k < n_a; ++k) {
    const int r = 3 + k;
    tableau(r, k) = 1.0;
    const int slack_col = n_a + 1 + k;
    tableau(r, slack_col) = 1.0;
    tableau(r, rhs_col) = 2.0;
    basis[r] = slack_col;
  }

  const int r_t = 3 + n_a;
  tableau(r_t, n_a) = 1.0;
  const int slack_t = 2 * n_a + 1;
  tableau(r_t, slack_t) = 1.0;
  tableau(r_t, rhs_col) = 1.0;
  basis[r_t] = slack_t;

  // Phase I objective: minimize sum of artificial variables
  for (int c = 0; c < n_non_art; ++c) {
    tableau(m, c) = -(tableau(0, c) + tableau(1, c) + tableau(2, c));
  }
  tableau(m, rhs_col) =
      -(tableau(0, rhs_col) + tableau(1, rhs_col) + tableau(2, rhs_col));

  run_simplex(tableau, basis, m, n_all_vars, rhs_col, -1);

  if (tableau(m, rhs_col) < -1e-9) {
    return {u_rw, u_mtq};
  }

  // Drive any zero-valued artificial variables out of the basis
  for (int r = 0; r < m; ++r) {
    if (basis[r] >= n_non_art) {
      int piv_c = -1;
      for (int c = 0; c < n_non_art; ++c) {
        if (std::abs(tableau(r, c)) > 1e-11) {
          piv_c = c;
          break;
        }
      }
      if (piv_c >= 0) {
        pivot(tableau, basis, m, n_non_art, rhs_col, r, piv_c);
      }
    }
  }

  // Phase II objective: maximize T_tilde (minimize -T_tilde)
  for (int c = 0; c <= rhs_col; ++c) {
    tableau(m, c) = 0.0;
  }
  tableau(m, n_a) = -1.0;
  for (int r = 0; r < m; ++r) {
    if (basis[r] == n_a) {
      for (int c = 0; c < n_non_art; ++c) {
        tableau(m, c) += tableau(r, c);
      }
      tableau(m, rhs_col) += tableau(r, rhs_col);
      break;
    }
  }

  run_simplex(tableau, basis, m, n_non_art, rhs_col, n_non_art);

  double t_norm_val = 0.0;
  for (int r = 0; r < m; ++r) {
    if (basis[r] == n_a) {
      t_norm_val = tableau(r, rhs_col);
      break;
    }
  }

  if (t_norm_val <= 1e-11) {
    return {u_rw, u_mtq};
  }

  // Secondary objective at the optimal T: minimum normalized effort
  Eigen::MatrixXd m_norm(3, n_a);
  for (int k = 0; k < n_a; ++k) {
    for (int i = 0; i < 3; ++i) {
      m_norm(i, k) = m_scaled(i, active_idx[k]) / scale;
    }
  }
  Eigen::Vector3d b_eff;
  for (int i = 0; i < 3; ++i) {
    b_eff[i] = t_norm_val * tau_ref[i] / scale;
  }
  Eigen::VectorXd y_eff;
  const bool ok_eff = min_effort(m_norm, b_eff, n_a, y_eff);

  for (int k = 0; k < n_a; ++k) {
    double y_k = 0.0;
    if (ok_eff) {
      y_k = y_eff[k];
    } else {
      double x_k = 0.0;
      for (int r = 0; r < m; ++r) {
        if (basis[r] == k) {
          x_k = tableau(r, rhs_col);
          break;
        }
      }
      y_k = std::clamp(x_k, 0.0, 2.0) - 1.0;
    }
    const int orig = active_idx[k];
    const double u_val = u_max[orig] * y_k;
    if (orig < n_rw) {
      u_rw[orig] = u_val;
    } else {
      u_mtq[orig - n_rw] = u_val;
    }
  }

  return {u_rw, u_mtq};
}

} // namespace omni::hardware::controllers
