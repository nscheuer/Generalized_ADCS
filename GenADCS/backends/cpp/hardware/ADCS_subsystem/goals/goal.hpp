#ifndef ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_GOAL_HPP
#define ADCS_OMNI_HARDWARE_ADCS_SUBSYSTEM_GOALS_GOAL_HPP

#include "../../../helpers/earth_constants.hpp"

#include <Eigen/Core>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace omni::environment {
class DE421;
class MagneticFieldModel;
} // namespace omni::environment

namespace omni::hardware::goals {

using Quaternion = Eigen::Vector4d;
using Vector3 = Eigen::Vector3d;
using GoalReference = std::pair<std::optional<Quaternion>, std::optional<Vector3>>;

struct GoalRuntime {
  double mu = omni::constants::EARTH_MU_M3_S2; // TT-compatible GM, as Earth()
  const omni::environment::DE421 *ephemeris = nullptr;
  /// Field model for BFieldGoal, AntiBFieldGoal and PerpBFieldGoal.
  std::shared_ptr<const omni::environment::MagneticFieldModel> magnetic;
};

class Goal {
public:
  virtual ~Goal() = default;

  // A moving sightline with free roll needs an attitude to express its rate in body axes.
  virtual bool rate_requires_attitude() const { return false; }

  // Body axis aligned with the primary inertial direction by reference().
  virtual Vector3 pointing_axis() const { return Vector3::UnitZ(); }

  virtual GoalReference reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                                  double epoch_jd,
                                  const GoalRuntime &runtime = {}) const = 0;

  GoalReference operator()(const Eigen::Ref<const Eigen::VectorXd> &state,
                           double epoch_jd,
                           const GoalRuntime &runtime = {}) const {
    return reference(state, epoch_jd, runtime);
  }
};

void validate_reference_state(const Eigen::Ref<const Eigen::VectorXd> &state);
Quaternion validate_quaternion(const Eigen::Ref<const Eigen::Vector4d> &quaternion);
Vector3 validate_vector(const Eigen::Ref<const Eigen::Vector3d> &vector,
                        const std::string &name = "vector");

namespace detail {
Quaternion triad_quaternion(const Vector3 &i0, const Vector3 &i_roll,
                            const Vector3 &b0, const Vector3 &b_roll);
Quaternion shortest_arc_goal_quaternion(const Quaternion &q_cur,
                                        const Vector3 &inertial_dir,
                                        const Vector3 &body_dir);
} // namespace detail

} // namespace omni::hardware::goals

#endif
