// Weighted box-constrained least-squares allocation (Härkegård 2002; Johansen
// and Fossen 2013); see qpwallocator.cpp for the references.
#include "qpgallocator.hpp"

#include "qpwallocator.hpp"

#include <cmath>
#include <stdexcept>

namespace omni::hardware::controllers {

std::pair<Eigen::VectorXd, Eigen::VectorXd> allocate_qpg(
    const Eigen::Ref<const Eigen::Vector3d> &tau_ref,
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::Vector3d> &b_body,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    const Eigen::Ref<const Eigen::Vector3d> &omega, double gamma) {
  const double om2 =
      omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
  Eigen::Matrix3d w = Eigen::Matrix3d::Identity();
  if (om2 >= 1e-12 && std::abs(gamma) >= 1e-15) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        w(i, j) += gamma * omega[i] * omega[j] / om2;
      }
    }
  }
  return allocate_weighted_qp(w, tau_ref, a_rw, a_mtq, b_body, rw_max_torque,
                              mtq_max_dipole, om2 >= 1e-12 && gamma == -1.0);
}

QPGAllocator::QPGAllocator(double gamma) : gamma_(gamma) {
  if (!std::isfinite(gamma_)) {
    throw std::invalid_argument("QPGAllocator gamma must be finite");
  }
}

Eigen::VectorXd QPGAllocator::to_params() const {
  Eigen::VectorXd p(1);
  p << gamma_;
  return p;
}

} // namespace omni::hardware::controllers
