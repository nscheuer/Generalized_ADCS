// Weighted box-constrained least-squares allocation: O. Härkegård, "Efficient
// active set algorithms for solving constrained least squares problems in
// aircraft control allocation," Proc. 41st IEEE CDC, 2002, pp. 1295-1300,
// doi:10.1109/CDC.2002.1184694; T. A. Johansen and T. I. Fossen, "Control
// allocation - A survey," Automatica 49(5), 2013, pp. 1087-1103,
// doi:10.1016/j.automatica.2013.01.035.
#include "qpwallocator.hpp"

#include "qpallocator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni::hardware::controllers {

namespace {
// Before QP normalization, discard only projection residue relative to the
// original torque vector. Each magnetic column has its own physical scale.
void clear_projection_roundoff(Eigen::Ref<Eigen::Vector3d> v, double x,
                               double y, double z) {
  const double bound = 16.0 * std::numeric_limits<double>::epsilon() *
                       std::max({std::abs(x), std::abs(y), std::abs(z)});
  if (v.cwiseAbs().maxCoeff() <= bound) {
    v.setZero();
  }
}

double weight_ratio(double parallel_weight, double perpendicular_weight) {
  if (!std::isfinite(parallel_weight) || parallel_weight <= 0.0) {
    throw std::invalid_argument(
        "QPWAllocator parallel_weight must be finite and positive");
  }
  if (!std::isfinite(perpendicular_weight) || perpendicular_weight <= 0.0) {
    throw std::invalid_argument(
        "QPWAllocator perpendicular_weight must be finite and positive");
  }
  const double ratio = perpendicular_weight / parallel_weight;
  if (!std::isfinite(ratio) || ratio <= 0.0) {
    throw std::invalid_argument(
        "QPWAllocator weight ratio must be finite and positive");
  }
  return ratio;
}
} // namespace

std::pair<Eigen::VectorXd, Eigen::VectorXd> allocate_weighted_qp(
    const Eigen::Ref<const Eigen::Matrix3d> &weight_sqrt,
    const Eigen::Ref<const Eigen::Vector3d> &tau_ref,
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::Vector3d> &b_body,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole, bool projection) {
  check_combined_sizes(a_rw, a_mtq, rw_max_torque, mtq_max_dipole);
  const Eigen::Index n_rw = a_rw.cols();
  const Eigen::Index n_mtq = a_mtq.cols();
  const Eigen::Index n_u = n_rw + n_mtq;
  Eigen::MatrixXd cols = Eigen::MatrixXd::Zero(3, n_u);
  Eigen::VectorXd u_max = Eigen::VectorXd::Zero(n_u);
  for (Eigen::Index j = 0; j < n_rw; ++j) {
    u_max[j] = rw_max_torque[j];
    for (int i = 0; i < 3; ++i) {
      cols(i, j) = weight_sqrt(i, 0) * a_rw(0, j) +
                   weight_sqrt(i, 1) * a_rw(1, j) +
                   weight_sqrt(i, 2) * a_rw(2, j);
    }
    if (projection) {
      clear_projection_roundoff(cols.col(j), a_rw(0, j), a_rw(1, j), a_rw(2, j));
    }
  }
  const double bx = b_body[0];
  const double by = b_body[1];
  const double bz = b_body[2];
  for (Eigen::Index j = 0; j < n_mtq; ++j) {
    const double ax = a_mtq(0, j);
    const double ay = a_mtq(1, j);
    const double az = a_mtq(2, j);
    // -[B]_x a = a x B
    const double cx = ay * bz - az * by;
    const double cy = az * bx - ax * bz;
    const double cz = ax * by - ay * bx;
    const Eigen::Index col = n_rw + j;
    u_max[col] = mtq_max_dipole[j];
    for (int i = 0; i < 3; ++i) {
      cols(i, col) = weight_sqrt(i, 0) * cx + weight_sqrt(i, 1) * cy +
                     weight_sqrt(i, 2) * cz;
    }
    if (projection) {
      clear_projection_roundoff(cols.col(col), cx, cy, cz);
    }
  }
  Eigen::Vector3d tau_w;
  for (int i = 0; i < 3; ++i) {
    tau_w[i] = weight_sqrt(i, 0) * tau_ref[0] +
               weight_sqrt(i, 1) * tau_ref[1] +
               weight_sqrt(i, 2) * tau_ref[2];
  }
  if (projection) {
    clear_projection_roundoff(tau_w, tau_ref[0], tau_ref[1], tau_ref[2]);
  }
  const Eigen::MatrixXd empty_axes = Eigen::MatrixXd::Zero(3, 0);
  const Eigen::VectorXd empty_max = Eigen::VectorXd::Zero(0);
  const auto [u_all, u_none] =
      allocate_qp(tau_w, cols, empty_axes, b_body, u_max, empty_max);
  (void)u_none;
  return {u_all.head(n_rw), u_all.segment(n_rw, n_mtq)};
}

std::pair<Eigen::VectorXd, Eigen::VectorXd> allocate_qpw(
    const Eigen::Ref<const Eigen::Vector3d> &tau_ref,
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::Vector3d> &b_body,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    double parallel_weight, double perpendicular_weight) {
  check_combined_sizes(a_rw, a_mtq, rw_max_torque, mtq_max_dipole);
  const double ratio = weight_ratio(parallel_weight, perpendicular_weight);
  const double tau_norm =
      std::sqrt(tau_ref[0] * tau_ref[0] + tau_ref[1] * tau_ref[1] +
                tau_ref[2] * tau_ref[2]);
  if (tau_norm <= 1e-15) {
    return {Eigen::VectorXd::Zero(a_rw.cols()),
            Eigen::VectorXd::Zero(a_mtq.cols())};
  }
  // Normalize before the solver checks the weighted torque for zero.
  const double s_perp = std::sqrt(ratio);
  Eigen::Matrix3d w;
  for (int i = 0; i < 3; ++i) {
    const double ti = tau_ref[i] / tau_norm;
    for (int j = 0; j < 3; ++j) {
      const double p_par = ti * (tau_ref[j] / tau_norm);
      const double eye = (i == j) ? 1.0 : 0.0;
      w(i, j) = p_par + s_perp * (eye - p_par);
    }
  }
  return allocate_weighted_qp(w, tau_ref, a_rw, a_mtq, b_body, rw_max_torque,
                              mtq_max_dipole);
}

QPWAllocator::QPWAllocator(double parallel_weight, double perpendicular_weight)
    : parallel_weight_(parallel_weight),
      perpendicular_weight_(perpendicular_weight) {
  weight_ratio(parallel_weight_, perpendicular_weight_);
}

Eigen::VectorXd QPWAllocator::to_params() const {
  Eigen::VectorXd p(1);
  p << perpendicular_weight_ / parallel_weight_;
  return p;
}

} // namespace omni::hardware::controllers
