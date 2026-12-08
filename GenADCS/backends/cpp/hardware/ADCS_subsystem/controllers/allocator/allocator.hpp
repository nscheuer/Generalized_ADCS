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
