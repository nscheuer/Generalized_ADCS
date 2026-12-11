#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_ALLOCATOR_ALLOCATOR_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_CONTROLLERS_ALLOCATOR_ALLOCATOR_HPP

#include <Eigen/Core>

namespace omni::hardware::controllers {

inline constexpr int ALLOC_L2 = 0;
inline constexpr int ALLOC_LINFINITY = 1;
inline constexpr int ALLOC_LP = 2;
inline constexpr int ALLOC_QP = 3;
inline constexpr int ALLOC_QPW = 4;
inline constexpr int ALLOC_QPG = 5;

// Throw std::invalid_argument unless the null-space inputs match n_w wheels.
void check_nullspace_sizes(
    Eigen::Index n_w, const Eigen::Ref<const Eigen::MatrixXd> &null_proj,
    const Eigen::Ref<const Eigen::VectorXd> &u_0,
    const Eigen::Ref<const Eigen::VectorXd> &max_torque);

// Throw std::invalid_argument unless the LP/QP allocator inputs match.
void check_combined_sizes(
    const Eigen::Ref<const Eigen::MatrixXd> &a_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &a_mtq,
    const Eigen::Ref<const Eigen::VectorXd> &rw_max_torque,
    const Eigen::Ref<const Eigen::VectorXd> &mtq_max_dipole);

Eigen::VectorXd saturate_wheels(Eigen::VectorXd u_rw,
                                const Eigen::Ref<const Eigen::VectorXd> &max_torque);

Eigen::VectorXd desaturate_nullspace(
    const Eigen::Ref<const Eigen::VectorXd> &u_rw,
    const Eigen::Ref<const Eigen::MatrixXd> &null_basis,
    const Eigen::Ref<const Eigen::MatrixXd> &null_proj,
    const Eigen::Ref<const Eigen::VectorXd> &u_0,
    const Eigen::Ref<const Eigen::VectorXd> &max_torque);

Eigen::VectorXd apply_nullspace_desaturation(
    const Eigen::Ref<const Eigen::VectorXd> &u_ctrl,
    const Eigen::Ref<const Eigen::VectorXd> &u_null,
    const Eigen::Ref<const Eigen::VectorXd> &max_torque);

class Allocator {
public:
  virtual ~Allocator() = default;
  virtual int kind() const = 0;
  // The allocator's one compiled parameter (0 when it has none).
  virtual Eigen::VectorXd to_params() const {
    return Eigen::VectorXd::Zero(1);
  }
};

} // namespace omni::hardware::controllers

#endif
