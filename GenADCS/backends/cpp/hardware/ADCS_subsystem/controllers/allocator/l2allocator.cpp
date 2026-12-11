#include "l2allocator.hpp"

#include <stdexcept>

namespace omni::hardware::controllers {

Eigen::VectorXd allocate_l2(const Eigen::Vector3d &tau_c,
                            const Eigen::Ref<const Eigen::MatrixXd> &a_pinv,
                            const Eigen::Ref<const Eigen::MatrixXd> &null_proj,
                            const Eigen::Ref<const Eigen::VectorXd> &u_0,
                            const Eigen::Ref<const Eigen::VectorXd> &max_torque) {
  if (a_pinv.cols() != 3) {
    throw std::invalid_argument("a_pinv must have 3 columns");
  }
  check_nullspace_sizes(a_pinv.rows(), null_proj, u_0, max_torque);
  const Eigen::VectorXd u_ctrl = a_pinv * tau_c;
  const Eigen::VectorXd u_null = null_proj * u_0;
  return apply_nullspace_desaturation(u_ctrl, u_null, max_torque);
}

} // namespace omni::hardware::controllers
