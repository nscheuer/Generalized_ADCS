#pragma once
#include "augmented_layout.hpp"
#include "process_model.hpp"
#include <array>

namespace omni::hardware::estimator {
/// One simulation segment. The scratch model belongs to this prediction, so
/// a sigma point or finite difference cannot change the next interval's model.
class AugmentedProcess {
public:
  using Layout = AugmentedLayout;
  AugmentedProcess(const ProcessModel &model, const ProcessInputs &inputs,
                   const Layout &layout);

  std::pair<Eigen::Vector4d, Eigen::Vector3d>
  predict(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
          const Eigen::VectorXd &state, double dt);
  // The UKFs propagate each sigma point. Only the MEKF needs the transition.
  Eigen::MatrixXd noise(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                        const Eigen::VectorXd &state,
                        const Eigen::Matrix3d &acceleration_psd,
                        const Eigen::VectorXd &aug_psd, double dt,
                        Eigen::MatrixXd *transition = nullptr);

private:
  void set_parameters(const Eigen::VectorXd &state);
  ProcessModel model_;
  ProcessInputs inputs_;
  Layout layout_;
  Eigen::Vector3d known_torque_;
};
} // namespace omni::hardware::estimator
