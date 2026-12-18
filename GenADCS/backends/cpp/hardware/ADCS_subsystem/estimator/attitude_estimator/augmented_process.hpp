#pragma once
#include "process_model.hpp"
#include <array>

namespace omni::hardware::estimator {
/// One simulation segment. The scratch model belongs to this prediction, so
/// a sigma point cannot change the next interval's model.
class AugmentedProcess {
public:
  using Layout = std::array<Eigen::Index, 8>;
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
  /// Angular acceleration at the step start with the parameters `state`.
  Eigen::Vector3d acceleration(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                               const Eigen::VectorXd &state);
  /// d acceleration / d state (3 x n). With wdot = M (tau - w x (J w + sum
  /// a_i h_i)), M the inverse of the bus inertia J - sum J_i a_i a_i^T (rebuilt
  /// from the estimated J when the inertia is estimated, so dM^-1/dp_k = E_k),
  /// E_k = dJ/dp_k: inertia M(-E_k wdot - w x E_k w + k r_b x E_k r_b), the
  /// last term only with gravity gradient (k = 3 mu / r^3);
  /// residual dipole -M [B_b]x when the field is defined; external torque M;
  /// sensor biases zero.
  Eigen::MatrixXd parameter_jacobian(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                     const Eigen::VectorXd &state);
  /// The model with the parameters of the last call substituted.
  const ProcessModel &model() const { return model_; }
  const ProcessInputs &inputs() const { return inputs_; }

private:
  void set_parameters(const Eigen::VectorXd &state);
  ProcessModel model_;
  ProcessInputs inputs_;
  Layout layout_;
  Eigen::Vector3d known_torque_;
};
} // namespace omni::hardware::estimator
