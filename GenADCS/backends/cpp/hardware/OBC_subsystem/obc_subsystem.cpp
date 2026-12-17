#include "obc_subsystem.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace omni::hardware::obc {

void validate_estimator_policy(const std::string &estimator_failure,
                               int hold_ticks, bool has_machine) {
  if (estimator_failure != "raise" && estimator_failure != "zero" &&
      estimator_failure != "hold")
    throw std::invalid_argument("estimator_failure must be 'raise', 'zero' or 'hold'");
  if (estimator_failure == "hold" ? hold_ticks <= 0 : hold_ticks != 0)
    throw std::invalid_argument(
        "estimator_hold_ticks must be positive for hold and zero otherwise");
  if (estimator_failure != "raise" && !has_machine)
    throw std::invalid_argument("estimator recovery requires an OBC state machine");
}

OBCSubsystem::OBCSubsystem(std::shared_ptr<StateMachine> state_machine_val,
                           std::shared_ptr<FDIR> fdir_val, int N_val,
                           std::vector<TimelineEntry> timeline_val,
                           std::string failure, int hold_ticks)
    : state_machine(std::move(state_machine_val)), fdir(std::move(fdir_val)),
      N(N_val), timeline(std::move(timeline_val)),
      estimator_failure(std::move(failure)), estimator_hold_ticks(hold_ticks) {
  validate_estimator_policy(estimator_failure, hold_ticks, state_machine != nullptr);
  if (N < 1) {
    throw std::invalid_argument("N must be a positive integer");
  }
  for (const auto &entry : timeline) {
    const double t = std::get<0>(entry);
    const auto &cmd = std::get<1>(entry);
    if (!std::isfinite(t) || t < 0.0) {
      throw std::invalid_argument(
          "timeline times must be finite and nonnegative");
    }
    if (cmd.empty()) {
      throw std::invalid_argument(
          "timeline telecommand names must be nonempty");
    }
  }
}

} // namespace omni::hardware::obc
