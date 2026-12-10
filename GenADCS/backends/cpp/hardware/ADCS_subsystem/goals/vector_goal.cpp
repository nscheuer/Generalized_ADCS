#include "vector_goal.hpp"

#include <cmath>
#include <stdexcept>

namespace omni::hardware::goals {

VectorGoal::VectorGoal(const Eigen::Ref<const Eigen::Vector3d> &inertial_vector,
                       const Eigen::Ref<const Eigen::Vector3d> &body_axis,
                       std::optional<Vector3> inertial_roll,
                       std::optional<Vector3> body_roll,
                       bool constrain_roll)
    : inertial_vector_(validate_vector(inertial_vector, "inertial_vector")),
      body_axis_(validate_vector(body_axis, "body_axis")),
      constrain_roll_(constrain_roll) {
  if (inertial_roll.has_value()) {
    inertial_roll_ = validate_vector(*inertial_roll, "inertial_roll");
    if (std::abs(inertial_vector_.dot(*inertial_roll_)) > 1.0 - 1e-10) {
      throw std::invalid_argument(
          "inertial_roll must not be parallel to inertial_vector");
    }
  } else if (constrain_roll_) {
    inertial_roll_ = validate_vector(Vector3(1.0, 0.0, 0.0), "inertial_roll");
    if (std::abs(inertial_vector_.dot(*inertial_roll_)) > 1.0 - 1e-10) {
      throw std::invalid_argument(
          "inertial_roll must not be parallel to inertial_vector");
    }
  }

  if (body_roll.has_value()) {
    body_roll_ = validate_vector(*body_roll, "body_roll");
    if (std::abs(body_axis_.dot(*body_roll_)) > 1.0 - 1e-10) {
      throw std::invalid_argument("body_roll must not be parallel to body_axis");
    }
  } else if (constrain_roll_) {
    body_roll_ = validate_vector(Vector3(1.0, 0.0, 0.0), "body_roll");
    if (std::abs(body_axis_.dot(*body_roll_)) > 1.0 - 1e-10) {
      throw std::invalid_argument("body_roll must not be parallel to body_axis");
    }
  }
}

GoalReference VectorGoal::reference(const Eigen::Ref<const Eigen::VectorXd> &state,
                                    double /*epoch_jd*/,
                                    const GoalRuntime & /*runtime*/) const {
  validate_reference_state(state);
  if (constrain_roll_) {
    return {detail::triad_quaternion(inertial_vector_, *inertial_roll_,
                                     body_axis_, *body_roll_),
            Vector3::Zero()};
  }
  return {detail::shortest_arc_goal_quaternion(state.head<4>(), inertial_vector_,
                                               body_axis_),
          Vector3::Zero()};
}

} // namespace omni::hardware::goals
