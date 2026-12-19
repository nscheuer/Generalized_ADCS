#pragma once
#include "augmented_layout.hpp"
#include "process_model.hpp"
#include <array>

namespace omni::hardware::estimator {
/// One simulation segment. The scratch model belongs to this prediction, so
/// a sigma point cannot change the next interval's model.
class AugmentedProcess {
public:
  using Layout = AugmentedLayout;
  AugmentedProcess(const ProcessModel &model, const ProcessInputs &inputs,
                   const Layout &layout);

  std::pair<Eigen::Vector4d, Eigen::Vector3d>
  predict(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
          const Eigen::VectorXd &state, double dt);
  /// Noise of the sigma-point filters: discrete_noise of the six-state
  /// error (Van Loan acceleration noise plus the held command noise through
  /// the exact command columns of the prior mean's RK4 step, with the
  /// parameters `state`), then a random walk per parameter.
  Eigen::MatrixXd noise(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                        const Eigen::VectorXd &state,
                        const Eigen::Matrix3d &acceleration_psd,
                        const Eigen::VectorXd &aug_psd, double dt);
  /// The augmented MEKF prediction of the mean, the transition and the noise.
  struct Linearised {
    Eigen::Vector4d quaternion;
    Eigen::Vector3d rate;
    /// [d x+ / d [dtheta, w, state]; 0 I]: the exact derivative of the RK4
    /// step (error_transition), parameter columns zero for sensor biases.
    Eigen::MatrixXd transition;
    /// Van Loan acceleration noise plus the held command noise through the
    /// exact command columns, and a random walk per parameter.
    Eigen::MatrixXd noise;
  };
  Linearised linearise(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                       const Eigen::VectorXd &state, const Eigen::Matrix3d &acceleration_psd,
                       const Eigen::VectorXd &aug_psd, double dt);
  /// Angular acceleration at the step start with the parameters `state`.
  Eigen::Vector3d acceleration(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                               const Eigen::VectorXd &state);
  /// d acceleration / d state (3 x n): parameter_rate_jacobian at the step
  /// start.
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
