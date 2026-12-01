#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_ALLOCATOR_LPALLOCATOR_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_ALLOCATOR_LPALLOCATOR_HPP

#include "allocator.hpp"

#include <Eigen/Core>
#include <utility>

namespace omni::hardware::controllers {

std::pair<Eigen::VectorXd, Eigen::VectorXd> allocate_lp(
    const Eigen::Ref<const Eigen::Vector3d> &tau_ref,
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::Vector3d> &b_body,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole);

class LPAllocator final : public Allocator {
public:
  int kind() const override { return ALLOC_LP; }
};

} // namespace omni::hardware::controllers

#endif
