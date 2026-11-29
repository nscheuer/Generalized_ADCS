#ifndef ADCS_OMNI_INTERNAL_STATE_HPP
#define ADCS_OMNI_INTERNAL_STATE_HPP

#include <Eigen/Core>

namespace omni {
/// Internal actuator state storing reaction wheel angular momenta.
struct InternalState {
  /// Reaction wheel angular momenta in N*m*s.
  Eigen::VectorXd wheel_momentum;

  /// Construct an InternalState from a vector of reaction wheel angular momenta.
  explicit InternalState(const Eigen::VectorXd &momentum = Eigen::VectorXd{});
  virtual ~InternalState() noexcept = default;
};

/// Alias/subclass of InternalState representing reaction wheel momentum state.
struct WheelMomentumState final : InternalState {
  using InternalState::InternalState;
};
} // namespace omni

#endif // ADCS_OMNI_INTERNAL_STATE_HPP
