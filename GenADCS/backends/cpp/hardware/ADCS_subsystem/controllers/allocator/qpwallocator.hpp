#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_ALLOCATOR_QPWALLOCATOR_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_ALLOCATOR_QPWALLOCATOR_HPP

#include "allocator.hpp"

#include <Eigen/Core>
#include <utility>

namespace omni::hardware::controllers {

// Minimize ||W ([A_rw  -[B]x A_mtq] u - tau_ref)||^2 within the actuator
// bounds, with W the 3x3 square-root weight, by passing the weighted columns
// and target to allocate_qp. Returns (u_rw, u_mtq).
std::pair<Eigen::VectorXd, Eigen::VectorXd> allocate_weighted_qp(
    const Eigen::Ref<const Eigen::Matrix3d> &weight_sqrt,
    const Eigen::Ref<const Eigen::Vector3d> &tau_ref,
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::Vector3d> &b_body,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    bool projection = false);

// Direction-weighted QP (QPW): W = sqrt(parallel_weight) P_par +
// sqrt(perpendicular_weight) P_perp about the requested torque direction.
// A zero request returns zeros.
std::pair<Eigen::VectorXd, Eigen::VectorXd> allocate_qpw(
    const Eigen::Ref<const Eigen::Vector3d> &tau_ref,
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::Vector3d> &b_body,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole,
    double parallel_weight, double perpendicular_weight);

// Direction-weighted QP combined RW + MTQ torque allocator (0.2.2's
// MTQ_w_RW_QPW). Defaults 1 and 100 are 0.2.2's weights; only their ratio
// changes the solution.
class QPWAllocator final : public Allocator {
public:
  explicit QPWAllocator(double parallel_weight = 1.0,
                        double perpendicular_weight = 100.0);

  int kind() const override { return ALLOC_QPW; }
  // [perpendicular_weight / parallel_weight]
  Eigen::VectorXd to_params() const override;

  double parallel_weight() const { return parallel_weight_; }
  double perpendicular_weight() const { return perpendicular_weight_; }

private:
  double parallel_weight_;
  double perpendicular_weight_;
};

} // namespace omni::hardware::controllers

#endif
