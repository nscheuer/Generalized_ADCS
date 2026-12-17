#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_BFIELD_GOAL_BASE_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_BFIELD_GOAL_BASE_HPP

#include "goal.hpp"

#include <optional>
#include <utility>

namespace omni::environment {
class MagneticFieldModel;
} // namespace omni::environment

namespace omni::hardware::goals {

/// Pointing direction built from the local magnetic field ``B``.
enum class MagneticFieldGoalMode {
  Along = 0,         ///< ``B / |B|`` (BFieldGoal)
  Against = 1,       ///< ``-B / |B|`` (AntiBFieldGoal)
  Perpendicular = 2, ///< ``unit(B_hat x v_hat)`` (PerpBFieldGoal)
};

/// Half-width in seconds of the central difference that gives ``dB/dt``.
inline constexpr double kFieldRateStepS = 1.0;
/// Norm below which ``B_hat x v_hat`` falls back to a fixed inertial axis.
inline constexpr double kPerpFallbackTolerance = 1e-6;

/// Reference for a given inertial field ``b_eci`` [T] and its rate [T/s].
///
/// Body +Z (or ``boresight``) points along the mode's direction. With
/// ``constrain_roll`` body +X follows the along-track direction projected
/// normal to it (radial when parallel) and the rate is the exact body rate of
/// that frame; without, the shortest-arc rotation from the current attitude
/// is used with the turn rate of the pointing direction (as for OrbitGoal).
GoalReference bfield_reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                               const Vector3 &b_eci, const Vector3 &b_dot_eci,
                               MagneticFieldGoalMode mode,
                               const Vector3 &boresight, double mu,
                               bool constrain_roll = false);

/// Field at the spacecraft and its rate along the two-body arc, by a central
/// difference over ``kFieldRateStepS`` seconds.
std::pair<Vector3, Vector3>
field_and_rate(const omni::environment::MagneticFieldModel &model,
               const Vector3 &position, const Vector3 &velocity,
               double epoch_jd, double mu);

/// Base for the magnetic-field pointing goals; evaluates
/// ``runtime.magnetic`` and throws when it is not set.
class MagneticFieldGoal : public Goal {
public:
  GoalReference reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                          double epoch_jd,
                          const GoalRuntime &runtime = {}) const override;

  Vector3 pointing_axis() const override { return boresight_; }
  const Vector3 &boresight() const { return boresight_; }
  MagneticFieldGoalMode mode() const { return mode_; }
  bool constrain_roll() const { return constrain_roll_; }
  bool rate_requires_attitude() const override { return !constrain_roll(); }

protected:
  explicit MagneticFieldGoal(MagneticFieldGoalMode mode,
                             std::optional<Vector3> boresight = std::nullopt,
                             bool constrain_roll = false);

private:
  MagneticFieldGoalMode mode_;
  Vector3 boresight_;
  bool constrain_roll_;
};

} // namespace omni::hardware::goals

#endif
