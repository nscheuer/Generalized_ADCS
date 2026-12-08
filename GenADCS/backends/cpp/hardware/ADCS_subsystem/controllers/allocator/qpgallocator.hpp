#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_ALLOCATOR_QPGALLOCATOR_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_ALLOCATOR_QPGALLOCATOR_HPP

#include "allocator.hpp"

#include <Eigen/Core>
#include <utility>

namespace omni::hardware::controllers {

// Body-rate-weighted QP (QPG): W = I + gamma * omega omega^T / |omega|^2, or
// W = I when |omega|^2 < 1e-12 or |gamma| < 1e-15. Returns (u_rw, u_mtq).
std::pair<Eigen::VectorXd, Eigen::VectorXd> allocate_qpg(
    const Eigen::Ref<const Eigen::Vector3d> &tau_ref,
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::Vector3d> &b_body,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    const Eigen::Ref<const Eigen::Vector3d> &omega, double gamma);

// Body-rate-weighted QP combined RW + MTQ torque allocator (0.2.2's
// MTQ_w_RW_QPG). The spin-axis torque error is weighted by (1 + gamma)^2.
class QPGAllocator final : public Allocator {
public:
  explicit QPGAllocator(double gamma);

  int kind() const override { return ALLOC_QPG; }
  // [gamma]
  Eigen::VectorXd to_params() const override;

  double gamma() const { return gamma_; }

private:
  double gamma_;
};

} // namespace omni::hardware::controllers

#endif
