#include "state_machine.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace omni::hardware::obc {

Telecommand::Telecommand(std::string command,
                         std::shared_ptr<omni::hardware::goals::Goal> goal,
                         std::optional<HardwareMaskSpec> sensors,
                         std::optional<HardwareMaskSpec> actuators)
    : command_(std::move(command)), goal_(std::move(goal)),
      sensors_(std::move(sensors)), actuators_(std::move(actuators)) {
  if (command_.empty()) {
    throw std::invalid_argument("telecommand name must be nonempty");
  }
}

InFOV::InFOV(double lat, double lon, double alt_km, double max_off_nadir_deg,
             bool negate, std::shared_ptr<omni::hardware::goals::Goal> goal)
    : lat_(lat), lon_(lon), alt_km_(alt_km), max_off_nadir_deg_(max_off_nadir_deg),
      negate_(negate), goal_(std::move(goal)) {
  if (!std::isfinite(lat_) || !std::isfinite(lon_) || !std::isfinite(alt_km_) ||
      !std::isfinite(max_off_nadir_deg_)) {
    throw std::invalid_argument("InFOV parameters must be finite");
  }
  if (lat_ < -90.0 || lat_ > 90.0) {
    throw std::invalid_argument("latitude must be between -90 and 90 degrees");
  }
  if (lon_ < -180.0 || lon_ > 180.0) {
    throw std::invalid_argument(
        "longitude must be between -180 and 180 degrees");
  }
  if (max_off_nadir_deg_ <= 0.0 || max_off_nadir_deg_ > 90.0) {
    throw std::invalid_argument("max_off_nadir_deg must be in (0, 90]");
  }
}

InFOV InFOV::inverted() const {
  return InFOV(lat_, lon_, alt_km_, max_off_nadir_deg_, !negate_, nullptr);
}

After::After(double duration) : duration_(duration) {
  if (!std::isfinite(duration_) || duration_ <= 0.0) {
    throw std::invalid_argument("duration must be finite and positive seconds");
  }
}

static void check_condition_trigger(const std::shared_ptr<Trigger> &t) {
  if (!t) {
    throw std::invalid_argument("null trigger in boolean expression");
  }
  if (dynamic_cast<const Telecommand *>(t.get()) ||
      dynamic_cast<const Completion *>(t.get()) ||
      dynamic_cast<const FDIRTriggered *>(t.get())) {
    throw std::invalid_argument(
        "Telecommand, Completion, and FDIRTriggered cannot be combined in boolean expressions");
  }
}

And::And(std::vector<std::shared_ptr<Trigger>> triggers)
    : triggers_(std::move(triggers)) {
  if (triggers_.size() < 2) {
    throw std::invalid_argument("And requires at least 2 triggers");
  }
  for (const auto &t : triggers_) {
    check_condition_trigger(t);
  }
}

Or::Or(std::vector<std::shared_ptr<Trigger>> triggers)
    : triggers_(std::move(triggers)) {
  if (triggers_.size() < 2) {
    throw std::invalid_argument("Or requires at least 2 triggers");
  }
  for (const auto &t : triggers_) {
    check_condition_trigger(t);
  }
}

Not::Not(std::shared_ptr<Trigger> trigger) : trigger_(std::move(trigger)) {
  check_condition_trigger(trigger_);
}

Unavailable::Unavailable(std::shared_ptr<Trigger> trigger) : trigger_(std::move(trigger)) {
  check_condition_trigger(trigger_);
}

ThresholdTrigger::ThresholdTrigger(double threshold, const char *name)
    : threshold_(threshold) {
  if (!std::isfinite(threshold_) || threshold_ < 0.0) {
    throw std::invalid_argument(std::string(name) +
                                " threshold must be finite and nonnegative");
  }
}

HoldFor::HoldFor(std::shared_ptr<Trigger> trigger, double duration)
    : trigger_(std::move(trigger)), duration_(duration) {
  check_condition_trigger(trigger_);
  if (!std::isfinite(duration_) || duration_ <= 0.0) {
    throw std::invalid_argument(
        "duration must be finite and positive seconds");
  }
}

MissionTimeAfter::MissionTimeAfter(double time_s) : time_s_(time_s) {
  if (!std::isfinite(time_s_) || time_s_ < 0.0) {
    throw std::invalid_argument(
        "time_s must be finite and nonnegative seconds");
  }
}

GroundStationElevationAbove::GroundStationElevationAbove(double lat, double lon,
                                                         double alt_km,
                                                         double min_el_deg,
                                                         bool negate)
    : lat_(lat), lon_(lon), alt_km_(alt_km), min_el_deg_(min_el_deg),
      negate_(negate) {
  if (!std::isfinite(lat_) || !std::isfinite(lon_) || !std::isfinite(alt_km_) ||
      !std::isfinite(min_el_deg_)) {
    throw std::invalid_argument(
        "GroundStationElevationAbove parameters must be finite");
  }
  if (lat_ < -90.0 || lat_ > 90.0) {
    throw std::invalid_argument("latitude must be between -90 and 90 degrees");
  }
  if (lon_ < -180.0 || lon_ > 180.0) {
    throw std::invalid_argument(
        "longitude must be between -180 and 180 degrees");
  }
  if (min_el_deg_ < 0.0 || min_el_deg_ >= 90.0) {
    throw std::invalid_argument("min_el_deg must be in [0, 90)");
  }
}

GroundStationElevationAbove GroundStationElevationAbove::inverted() const {
  return GroundStationElevationAbove(lat_, lon_, alt_km_, min_el_deg_, !negate_);
}

namespace {
void validate_sun_args(const std::array<double, 3> &boresight, double deg,
                       const char *name) {
  for (double v : boresight) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument(std::string(name) +
                                  " boresight must be 3 finite numbers");
    }
  }
  const double n2 = boresight[0] * boresight[0] +
                    boresight[1] * boresight[1] + boresight[2] * boresight[2];
  if (n2 <= 0.0) {
    throw std::invalid_argument(std::string(name) +
                                " boresight must be nonzero");
  }
  if (!std::isfinite(deg) || deg < 0.0 || deg > 180.0) {
    throw std::invalid_argument(std::string(name) +
                                " angle must be in [0, 180] degrees");
  }
}
} // namespace

SunAngleBelow::SunAngleBelow(std::array<double, 3> boresight, double max_deg)
    : boresight_(boresight), max_deg_(max_deg) {
  validate_sun_args(boresight_, max_deg_, "SunAngleBelow");
}

SunAngleAbove::SunAngleAbove(std::array<double, 3> boresight, double min_deg)
    : boresight_(boresight), min_deg_(min_deg) {
  validate_sun_args(boresight_, min_deg_, "SunAngleAbove");
}

Mode::Mode(std::string name_val, std::vector<Mode> submodes_val,
           std::optional<std::string> initial_submode_val,
           std::optional<double> duration_val,
           std::optional<std::string> auto_target_val,
           ModeBindings bindings_val)
    : name(std::move(name_val)), submodes(std::move(submodes_val)),
      initial_submode(std::move(initial_submode_val)), duration(duration_val),
      auto_target(std::move(auto_target_val)),
      bindings(std::move(bindings_val)) {
  if (name.empty() || name.find('.') != std::string::npos ||
      name.find('*') != std::string::npos) {
    throw std::invalid_argument("invalid mode name: " + name);
  }
  if (duration.has_value() &&
      (!std::isfinite(*duration) || *duration <= 0.0)) {
    throw std::invalid_argument(
        "mode duration must be finite and positive seconds");
  }
  if (!submodes.empty()) {
    std::set<std::string> seen;
    for (const auto &sub : submodes) {
      if (!seen.insert(sub.name).second) {
        throw std::invalid_argument("duplicate submode names in " + name);
      }
    }
    if (!initial_submode.has_value()) {
      initial_submode = submodes.front().name;
    } else if (seen.find(*initial_submode) == seen.end()) {
      throw std::invalid_argument("initial_submode " + *initial_submode +
                                  " not in " + name);
    }
  } else if (initial_submode.has_value()) {
    throw std::invalid_argument("initial_submode requires submodes");
  }
}

Transition::Transition(std::string source_val, std::string target_val,
                       std::shared_ptr<Trigger> trigger_val, int priority_val)
    : source(std::move(source_val)), target(std::move(target_val)),
      trigger(std::move(trigger_val)), priority(priority_val) {
  if (source.empty() || target.empty()) {
    throw std::invalid_argument(
        "transition source and target must be nonempty");
  }
  if (!trigger) {
    throw std::invalid_argument("invalid trigger: null");
  }
}

StateMachine::StateMachine(std::string initial_val, std::vector<Mode> modes_val,
                           std::vector<Transition> transitions_val,
                           std::vector<TimelineEntry> timeline_val)
    : initial(std::move(initial_val)), modes(std::move(modes_val)),
      transitions(std::move(transitions_val)),
      timeline(std::move(timeline_val)) {
  if (modes.empty()) {
    throw std::invalid_argument("StateMachine requires at least one Mode");
  }
  std::set<std::string> seen;
  for (const auto &m : modes) {
    if (!seen.insert(m.name).second) {
      throw std::invalid_argument("duplicate top-level mode names");
    }
  }
  if (initial.empty()) {
    throw std::invalid_argument("initial mode must be nonempty");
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
