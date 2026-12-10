#include "qpallocator.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace omni::hardware::controllers {

namespace {

using RowMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// Weight of the effort term mu * ||u||^2 in normalized units (torques divided
// by the largest actuator torque). A^T A is singular when there are more
// actuators than torque axes, so without it the optimum is not unique.
constexpr double kEffortWeight = 1e-12;

Eigen::VectorXd solve_spd(const RowMatrixXd &mat, const Eigen::VectorXd &rhs,
                          int n) {
  RowMatrixXd aug(n, n + 1);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      aug(i, j) = mat(i, j);
    }
    aug(i, n) = rhs[i];
  }

  for (int col = 0; col < n; ++col) {
    int piv_r = col;
    double piv_val = std::abs(aug(col, col));
    for (int r = col + 1; r < n; ++r) {
      const double v = std::abs(aug(r, col));
      if (v > piv_val) {
        piv_val = v;
        piv_r = r;
      }
    }
    if (piv_r != col) {
      for (int c = col; c <= n; ++c) {
        std::swap(aug(col, c), aug(piv_r, c));
      }
    }
    double diag = aug(col, col);
    if (std::abs(diag) <= 1e-15) {
      aug(col, col) = 1e-15;
      diag = 1e-15;
    }
    for (int r = col + 1; r < n; ++r) {
      const double factor = aug(r, col) / diag;
      if (std::abs(factor) <= 1e-16) {
        continue;
      }
      for (int c = col + 1; c <= n; ++c) {
        aug(r, c) -= factor * aug(col, c);
      }
      aug(r, col) = 0.0;
    }
  }

  Eigen::VectorXd sol = Eigen::VectorXd::Zero(n);
  for (int i = n - 1; i >= 0; --i) {
    double s = aug(i, n);
    for (int j = i + 1; j < n; ++j) {
      s -= aug(i, j) * sol[j];
    }
    sol[i] = s / aug(i, i);
  }
  return sol;
}

// s = fl(a + b) and s + e = a + b exactly (Knuth's TwoSum).
void two_sum(double a, double b, double &s, double &e) {
  s = a + b;
  const double z = s - a;
  e = (a - (s - z)) + (b - z);
}

// x0*y0 + x1*y1 + x2*y2 + x3*y3 as if in twice the working precision.
// Compensated dot product (Ogita, Rump and Oishi's Dot2): the rounding error of
// every product (exact via std::fma) and sum is carried along and added back.
double dot4(double x0, double y0, double x1, double y1, double x2, double y2,
            double x3, double y3) {
  double s = x0 * y0;
  double c = std::fma(x0, y0, -s);
  const double xs[3] = {x1, x2, x3};
  const double ys[3] = {y1, y2, y3};
  for (int k = 0; k < 3; ++k) {
    const double p = xs[k] * ys[k];
    const double q = std::fma(xs[k], ys[k], -p);
    double e = 0.0;
    two_sum(s, p, s, e);
    c += q + e;
  }
  return s + c;
}

} // namespace

std::pair<Eigen::VectorXd, Eigen::VectorXd> allocate_qp(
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

  // Dimensionless A (3 x n_a) and b (3,), in units of the largest actuator
  // torque so that the effort weight, and the torque bias it causes, do not
  // depend on how large tau_ref is.
  Eigen::MatrixXd a_mat(3, n_a);
  for (int k = 0; k < n_a; ++k) {
    const int orig = active_idx[k];
    a_mat(0, k) = m_scaled(0, orig) / max_m_abs;
    a_mat(1, k) = m_scaled(1, orig) / max_m_abs;
    a_mat(2, k) = m_scaled(2, orig) / max_m_abs;
  }
  const Eigen::Vector3d b_vec = tau_ref / max_m_abs;

  // H = A^T A + mu I (n_a x n_a)
  RowMatrixXd h_mat = RowMatrixXd::Zero(n_a, n_a);
  for (int i = 0; i < n_a; ++i) {
    for (int j = i; j < n_a; ++j) {
      const double dot_ij = a_mat(0, i) * a_mat(0, j) +
                            a_mat(1, i) * a_mat(1, j) +
                            a_mat(2, i) * a_mat(2, j);
      h_mat(i, j) = dot_ij;
      h_mat(j, i) = dot_ij;
    }
    h_mat(i, i) += kEffortWeight;
  }

  // Primal Active-Set QP on [-1, 1]^n_a: min 0.5 ||A u - b||^2 + 0.5 mu ||u||^2
  Eigen::VectorXd u = Eigen::VectorXd::Zero(n_a);
  std::vector<int> state(n_a, 0); // 0: free, +1: at +1, -1: at -1
  std::vector<int> free_idx(n_a);
  Eigen::VectorXd grad(n_a);
  Eigen::VectorXd p_full = Eigen::VectorXd::Zero(n_a);

  // Unit vector along B. Magnetorquer columns are normal to B, but only up to
  // rounding (~1e-16), and mu would amplify that by |r| / mu when torque along
  // B cannot be met. Their gradient therefore uses the residual normal to B,
  // which is exact for the physical problem.
  const double b_norm = std::sqrt(bx * bx + by * by + bz * bz);
  const double bh0 = b_norm > 0.0 ? bx / b_norm : 0.0;
  const double bh1 = b_norm > 0.0 ? by / b_norm : 0.0;
  const double bh2 = b_norm > 0.0 ? bz / b_norm : 0.0;

  const int max_iter = 6 * n_a + 12;
  for (int iter = 0; iter < max_iter; ++iter) {
    // Gradient A^T (A u - b) + mu u, formed from the residual r = A u - b with
    // a compensated dot product. Rounding of A^T r (~1e-16 |A| |r|) lands in
    // the null space of A, where only mu acts; r stays large when the torque
    // cannot be met, so plain rounding would move the torque-free part of u.
    double r0 = -b_vec[0];
    double r1 = -b_vec[1];
    double r2 = -b_vec[2];
    for (int j = 0; j < n_a; ++j) {
      r0 += a_mat(0, j) * u[j];
      r1 += a_mat(1, j) * u[j];
      r2 += a_mat(2, j) * u[j];
    }
    const double r_b = bh0 * r0 + bh1 * r1 + bh2 * r2;
    const double q0 = r0 - bh0 * r_b;
    const double q1 = r1 - bh1 * r_b;
    const double q2 = r2 - bh2 * r_b;
    for (int i = 0; i < n_a; ++i) {
      if (active_idx[i] < n_rw) {
        grad[i] = dot4(a_mat(0, i), r0, a_mat(1, i), r1, a_mat(2, i), r2,
                       kEffortWeight, u[i]);
      } else {
        grad[i] = dot4(a_mat(0, i), q0, a_mat(1, i), q1, a_mat(2, i), q2,
                       kEffortWeight, u[i]);
      }
    }

    int n_f = 0;
    for (int i = 0; i < n_a; ++i) {
      if (state[i] == 0) {
        free_idx[n_f] = i;
        ++n_f;
      }
    }

    for (int i = 0; i < n_a; ++i) {
      p_full[i] = 0.0;
    }

    double p_max = 0.0;
    if (n_f > 0) {
      RowMatrixXd h_ff(n_f, n_f);
      Eigen::VectorXd rhs_f(n_f);
      for (int a = 0; a < n_f; ++a) {
        const int ia = free_idx[a];
        rhs_f[a] = -grad[ia];
        for (int b = 0; b < n_f; ++b) {
          const int ib = free_idx[b];
          h_ff(a, b) = h_mat(ia, ib);
        }
      }
      const Eigen::VectorXd p_f = solve_spd(h_ff, rhs_f, n_f);
      for (int a = 0; a < n_f; ++a) {
        const int ia = free_idx[a];
        const double val = p_f[a];
        p_full[ia] = val;
        const double av = std::abs(val);
        if (av > p_max) {
          p_max = av;
        }
      }
    }

    if (p_max <= 1e-12) {
      // Check KKT multipliers on active bounds
      int best_i = -1;
      double best_viol = 1e-12;
      for (int i = 0; i < n_a; ++i) {
        if (state[i] == 1 && grad[i] > best_viol) {
          best_viol = grad[i];
          best_i = i;
        } else if (state[i] == -1 && -grad[i] > best_viol) {
          best_viol = -grad[i];
          best_i = i;
        }
      }
      if (best_i < 0) {
        break;
      }
      state[best_i] = 0;
    } else {
      double alpha = 1.0;
      int block_i = -1;
      int block_bnd = 0;
      for (int a = 0; a < n_f; ++a) {
        const int ia = free_idx[a];
        const double pi = p_full[ia];
        if (pi > 1e-14) {
          const double step_i = (1.0 - u[ia]) / pi;
          if (step_i < alpha) {
            alpha = step_i;
            block_i = ia;
            block_bnd = 1;
          }
        } else if (pi < -1e-14) {
          const double step_i = (-1.0 - u[ia]) / pi;
          if (step_i < alpha) {
            alpha = step_i;
            block_i = ia;
            block_bnd = -1;
          }
        }
      }
      if (alpha < 0.0) {
        alpha = 0.0;
      }
      for (int a = 0; a < n_f; ++a) {
        const int ia = free_idx[a];
        u[ia] += alpha * p_full[ia];
        u[ia] = std::clamp(u[ia], -1.0, 1.0);
      }
      if (block_i >= 0) {
        u[block_i] = static_cast<double>(block_bnd);
        state[block_i] = block_bnd;
      }
    }
  }

  for (int k = 0; k < n_a; ++k) {
    const int orig = active_idx[k];
    const double u_val = u_max[orig] * u[k];
    if (orig < n_rw) {
      u_rw[orig] = u_val;
    } else {
      u_mtq[orig - n_rw] = u_val;
    }
  }

  return {u_rw, u_mtq};
}

} // namespace omni::hardware::controllers
