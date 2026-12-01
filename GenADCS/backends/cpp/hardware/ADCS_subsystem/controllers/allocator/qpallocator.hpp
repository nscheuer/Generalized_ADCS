#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_ALLOCATOR_QPALLOCATOR_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_ALLOCATOR_QPALLOCATOR_HPP

#include "allocator.hpp"

#include <Eigen/Core>
#include <utility>

namespace omni::hardware::controllers {

std::pair<Eigen::VectorXd, Eigen::VectorXd> allocate_qp(
    const Eigen::Ref<const Eigen::Vector3d> &tau_ref,
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::Vector3d> &b_body,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole);

class QPAllocator final : public Allocator {
public:
  int kind() const override { return ALLOC_QP; }
};

} // namespace omni::hardware::controllers

#endif
