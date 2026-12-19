#include "runtime.hpp"

#include "hardware/ADCS_subsystem/goals/coordinate_goal.hpp"
#include "hardware/ADCS_subsystem/goals/no_goal.hpp"
#include "hardware/ADCS_subsystem/goals/quaternion_goal.hpp"
#include "hardware/ADCS_subsystem/goals/two_vector_goal.hpp"
#include "hardware/ADCS_subsystem/goals/vector_goal.hpp"
#include "helpers/math/frames/conversions.hpp"
#include "helpers/math/time/time_grid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace omni::hardware::obc {

using omni::propagation::time_reached;

namespace {

constexpr int kConditionStackSize = 32;

// False < unknown < true. A decisive operand resolves an AND (min) or OR (max).
enum class Decision { False, Unknown, True };

Decision condition(bool holds, bool available = true) {
  if (!available)
    return Decision::Unknown;
  return holds ? Decision::True : Decision::False;
}

double radians(double degrees) {
  return degrees * std::acos(-1.0) / 180.0;
}

// Count live operands in evaluation order. A flat And or Or reduces each
// pair immediately, whereas right-nested expressions retain earlier values.
void check_condition_stack(const std::vector<int> &ops, int start, int end) {
  int depth = 0;
  for (int i = start; i < end; ++i) {
    const int kind = ops[static_cast<std::size_t>(i)];
    if (kind < CONDITION_CODE_MIN || kind > CONDITION_CODE_MAX)
      throw std::invalid_argument("unknown OBC condition opcode");
    if (kind == COND_AND || kind == COND_OR) {
      --depth;
    } else if (kind != COND_NOT && kind != COND_UNAVAILABLE && kind != COND_HOLD_FOR) {
      ++depth;
      if (depth > kConditionStackSize) {
        throw std::invalid_argument(
            "OBC condition exceeds the limit of " +
            std::to_string(kConditionStackSize) + " simultaneous operands");
      }
    }
  }
}

int resolve_target(const std::string &name,
                   const std::map<std::string, const Mode *> &modes_by_name,
                   const std::map<std::string, int> &leaf_ids) {
  auto it = leaf_ids.find(name);
  if (it != leaf_ids.end()) {
    return it->second;
  }
  auto mit = modes_by_name.find(name);
  if (mit != modes_by_name.end() && !mit->second->submodes.empty()) {
    const std::string &sub = *mit->second->initial_submode;
    return leaf_ids.at(name + "." + sub);
  }
  throw std::invalid_argument("unknown target mode: " + name);
}

std::vector<int> resolve_sources(
    const std::string &pattern,
    const std::map<std::string, const Mode *> &modes_by_name,
    const std::vector<std::string> &leaf_names,
    const std::map<std::string, int> &leaf_ids) {
  if (pattern == "*") {
    std::vector<int> all(leaf_names.size());
    for (std::size_t i = 0; i < leaf_names.size(); ++i) {
      all[i] = static_cast<int>(i);
    }
    return all;
  }
  if (pattern.size() >= 2 && pattern.substr(pattern.size() - 2) == ".*") {
    const std::string prefix = pattern.substr(0, pattern.size() - 1);
    std::vector<int> matched;
    for (const auto &n : leaf_names) {
      if (n.rfind(prefix, 0) == 0) {
        matched.push_back(leaf_ids.at(n));
      }
    }
    if (matched.empty()) {
      throw std::invalid_argument("transition source matched no modes: " +
                                  pattern);
    }
    return matched;
  }
  auto it = leaf_ids.find(pattern);
  if (it != leaf_ids.end()) {
    return {it->second};
  }
  auto mit = modes_by_name.find(pattern);
  if (mit != modes_by_name.end() && !mit->second->submodes.empty()) {
    const std::string prefix = pattern + ".";
    std::vector<int> matched;
    for (const auto &n : leaf_names) {
      if (n.rfind(prefix, 0) == 0) {
        matched.push_back(leaf_ids.at(n));
      }
    }
    return matched;
  }
  throw std::invalid_argument("unknown transition source: " + pattern);
}

std::vector<std::int8_t> compile_mask(
    const std::optional<HardwareMaskSpec> &spec,
    const std::vector<std::string> &names,
    const std::vector<std::string> &aliases = {"*", "all", "sensors"},
    const std::vector<std::string> &other_names = {},
    const std::vector<std::string> &other_aliases = {},
    const std::string &indexed_prefix = "",
    const std::vector<std::string> &other_indexed_prefixes = {}) {
  std::vector<std::int8_t> mask(names.size(), -1);
  if (!spec.has_value()) {
    return mask;
  }
  auto in_vec = [](const std::vector<std::string> &v, const std::string &k) {
    return std::find(v.begin(), v.end(), k) != v.end();
  };
  auto is_indexed = [](const std::string &prefix, std::size_t i,
                       const std::string &k) {
    return !prefix.empty() &&
           k == ("('" + prefix + "', " + std::to_string(i) + ")");
  };
  for (const auto &[key, val] : *spec) {
    if (in_vec(aliases, key)) {
      std::fill(mask.begin(), mask.end(), val ? 1 : 0);
      continue;
    }
    bool matched = false;
    for (std::size_t i = 0; i < names.size(); ++i) {
      if (names[i] == key || is_indexed(indexed_prefix, i, key)) {
        mask[i] = val ? 1 : 0;
        matched = true;
      }
    }
    if (!matched && !in_vec(other_names, key) && !in_vec(other_aliases, key)) {
      bool other_idx = false;
      for (const auto &op : other_indexed_prefixes) {
        if (!op.empty() && key.rfind("('" + op + "', ", 0) == 0) {
          other_idx = true;
          break;
        }
      }
      if (!other_idx) {
        throw std::invalid_argument(
            "unknown hardware reference in state machine: " + key);
      }
    }
  }
  return mask;
}

OBCRuntime disabled_runtime() {
  OBCRuntime rt;
  rt.enabled = false;
  rt.tc_times = {std::numeric_limits<double>::infinity()};
  rt.tc_codes = {-1};
  rt.tc_goals = {-1};
  return rt;
}

// Store the earliest deadline of the timed transitions of `state`.
void refresh_next_timed(int state, const OBCRuntime &obc,
                        std::vector<double> &work) {
  const auto ns = static_cast<std::size_t>(obc.n_states);
  const auto st = static_cast<std::size_t>(state);
  const std::size_t after_base =
      OBC_WORK_BASE + static_cast<std::size_t>(obc.n_hold_timers);
  double next_t = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < static_cast<std::size_t>(obc.n_after_timers);
       ++i) {
    if (obc.after_target[i] >= 0 && obc.after_src_mask[i * ns + st] != 0) {
      const double deadline = work[after_base + i] + obc.after_duration[i];
      if (deadline < next_t) {
        next_t = deadline;
      }
    }
  }
  work[2] = next_t;
}

// Restart the After and HoldFor timers of a condition transition that fired.
// Taking a transition leaves its source, so its timers start again even when
// the target lies inside its own source set (a parent-level or "*" transition
// into one of its own leaves).
void restart_fired_timers(int op_start, int op_end, int state,
                          double elapsed_s, const OBCRuntime &obc,
                          std::vector<double> &work) {
  const auto ns = static_cast<std::size_t>(obc.n_states);
  const auto st = static_cast<std::size_t>(state);
  const std::size_t after_base =
      OBC_WORK_BASE + static_cast<std::size_t>(obc.n_hold_timers);
  for (int op_i = op_start; op_i < op_end; ++op_i) {
    const auto idx = static_cast<std::size_t>(op_i);
    const int kind = obc.cond_op_kind[idx];
    if (kind == COND_AFTER) {
      const auto timer = static_cast<std::size_t>(obc.cond_op_fov_idx[idx]);
      if (obc.after_src_mask[timer * ns + st] != 0) {
        work[after_base + timer] = elapsed_s;
      }
    } else if (kind == COND_HOLD_FOR) {
      work[OBC_WORK_BASE + static_cast<std::size_t>(obc.cond_op_fov_idx[idx])] =
          -1.0;
    }
  }
}

std::string completion_error(const std::string &source,
                             const std::string &target,
                             const std::string &leaf) {
  const std::string where =
      (leaf == source) ? ("mode '" + leaf + "'")
                       : ("mode '" + leaf + "' (matched by source '" + source +
                          "')");
  return "Completion transition '" + source + "' -> '" + target + "': " +
         where +
         " has no duration. Completion fires when the Mode.duration of its "
         "source mode has elapsed: set Mode(duration=...) on that mode, or "
         "use After(seconds) instead.";
}

std::tuple<int, int, int> enter_state(int target, double elapsed_s,
                                      const OBCRuntime &obc,
                                      std::vector<double> &work,
                                      int goal_override) {
  const auto prev = static_cast<std::size_t>(static_cast<int>(work[0]));
  const auto tgt = static_cast<std::size_t>(target);
  work[0] = static_cast<double>(target);
  // Entering a state restarts the HoldFor timers of its transitions. A timer
  // whose transition is active in both the old and the new state (a
  // parent-level HoldFor across a submode switch) keeps running.
  const auto ns = static_cast<std::size_t>(obc.n_states);
  const auto n_hold = static_cast<std::size_t>(obc.n_hold_timers);
  for (std::size_t i = 0; i < n_hold; ++i) {
    const bool keep = prev != tgt && obc.hold_src_mask[i * ns + prev] != 0 &&
                      obc.hold_src_mask[i * ns + tgt] != 0;
    if (!keep) {
      work[OBC_WORK_BASE + i] = -1.0;
    }
  }
  // The clocks of the timed transitions follow the same rule: one starts when
  // its source set is entered and stops when the set is left.
  const auto n_after = static_cast<std::size_t>(obc.n_after_timers);
  const std::size_t after_base = OBC_WORK_BASE + n_hold;
  for (std::size_t i = 0; i < n_after; ++i) {
    if (obc.after_src_mask[i * ns + tgt] != 0) {
      const bool keep = prev != tgt && obc.after_src_mask[i * ns + prev] != 0;
      if (!keep) {
        work[after_base + i] = elapsed_s;
      }
    } else {
      work[after_base + i] = -1.0;
    }
  }
  refresh_next_timed(target, obc, work);
  // Each ACE timer follows its monitor's scope. A latched fault suspends all monitors.
  for (std::size_t i = 0; i < obc.fdir_monitor_ace_slot.size(); ++i) {
    const int slot = obc.fdir_monitor_ace_slot[i];
    if (slot >= 0 &&
        (work[3] != 0.0 || !obc.fdir_monitor_scope[i][prev] || !obc.fdir_monitor_scope[i][tgt])) {
      work[static_cast<std::size_t>(slot)] = -1.0;
    }
  }
  const int adcs_m = obc.state_adcs_mode[static_cast<std::size_t>(target)];
  const int adcs_g =
      (goal_override >= 0)
          ? goal_override
          : obc.state_adcs_goal[static_cast<std::size_t>(target)];
  return {target, adcs_m, adcs_g};
}

std::string goal_type_name(const omni::hardware::goals::Goal &goal) {
  if (dynamic_cast<const omni::hardware::goals::NoGoal *>(&goal) != nullptr) {
    return "NoGoal";
  }
  if (dynamic_cast<const omni::hardware::goals::QuaternionGoal *>(&goal) !=
      nullptr) {
    return "QuaternionGoal";
  }
  if (dynamic_cast<const omni::hardware::goals::CoordinateGoal *>(&goal) !=
      nullptr) {
    return "CoordinateGoal";
  }
  if (dynamic_cast<const omni::hardware::goals::VectorGoal *>(&goal) !=
      nullptr) {
    return "VectorGoal";
  }
  if (dynamic_cast<const omni::hardware::goals::TwoVectorGoal *>(&goal) !=
      nullptr) {
    return "TwoVectorGoal";
  }
  return "Goal";
}

} // namespace

GoalTable::GoalTable() {
  objects.push_back(std::make_shared<omni::hardware::goals::NoGoal>());
  names.push_back("NoGoal");
}

int GoalTable::register_goal(
    const std::shared_ptr<omni::hardware::goals::Goal> &goal) {
  if (!goal ||
      dynamic_cast<const omni::hardware::goals::NoGoal *>(goal.get()) !=
          nullptr) {
    return 0;
  }
  const int idx = static_cast<int>(objects.size());
  objects.push_back(goal);
  names.push_back(goal_type_name(*goal));
  return idx;
}

namespace {

// Leaf modes of a state machine; the index of a leaf is its OBC state.
struct ModeTree {
  explicit ModeTree(const std::vector<Mode> &top_modes) {
    for (std::size_t root = 0; root < top_modes.size(); ++root) {
      const Mode &mode = top_modes[root];
      by_name[mode.name] = &mode;
      if (mode.submodes.empty()) {
        add_leaf(mode.name, mode, nullptr, root);
      }
      for (const Mode &submode : mode.submodes) {
        if (!submode.submodes.empty()) {
          throw std::invalid_argument("OBC supports at most two mode levels. Flatten " + mode.name +
                                      "." + submode.name + "." + submode.submodes.front().name +
                                      " before simulation.");
        }
        add_leaf(mode.name + "." + submode.name, submode, &mode, root);
      }
    }
  }

  std::size_t size() const { return names.size(); }
  int target(const std::string &name) const {
    return resolve_target(name, by_name, ids);
  }
  std::vector<int> sources(const std::string &pattern) const {
    return resolve_sources(pattern, by_name, names, ids);
  }
  // The binding of a leaf, or that of its parent if it has none.
  template <typename T>
  const std::optional<T> &binding(std::size_t idx,
                                  std::optional<T> ModeBindings::*key) const {
    const std::optional<T> &own = modes[idx]->bindings.*key;
    return own.has_value() || parents[idx] == nullptr
               ? own
               : parents[idx]->bindings.*key;
  }

  std::map<std::string, const Mode *> by_name;
  std::vector<std::string> names;
  std::vector<const Mode *> modes;
  std::vector<const Mode *> parents;
  std::vector<int> roots;
  std::map<std::string, int> ids;

private:
  void add_leaf(const std::string &name, const Mode &leaf, const Mode *parent,
                std::size_t root) {
    ids[name] = static_cast<int>(names.size());
    names.push_back(name);
    modes.push_back(&leaf);
    parents.push_back(parent);
    roots.push_back(static_cast<int>(root));
  }
};

struct ActuatorMasks {
  std::vector<std::int8_t> rw;
  std::vector<std::int8_t> mtq;
  std::vector<std::int8_t> thruster;
};

// Names of the devices that modes and telecommands switch on and off.
struct Devices {
  const std::vector<std::string> &sensors;
  const std::vector<std::string> &rws;
  const std::vector<std::string> &mtqs;
  const std::vector<std::string> &thrusters;

  std::vector<std::int8_t>
  sensor_mask(const std::optional<HardwareMaskSpec> &spec) const {
    return compile_mask(spec, sensors);
  }

  ActuatorMasks
  actuator_masks(const std::optional<HardwareMaskSpec> &spec) const {
    return {
        compile_mask(spec, rws,
                     {"*", "all", "actuators", "reaction_wheels",
                      "ReactionWheel"},
                     joined(mtqs, thrusters),
                     {"magnetorquers", "Magnetorquer", "thrusters", "Thruster"},
                     "reaction_wheel", {"magnetorquer", "thruster"}),
        compile_mask(
            spec, mtqs,
            {"*", "all", "actuators", "magnetorquers", "Magnetorquer"},
            joined(rws, thrusters),
            {"reaction_wheels", "ReactionWheel", "thrusters", "Thruster"},
            "magnetorquer", {"reaction_wheel", "thruster"}),
        compile_mask(spec, thrusters,
                     {"*", "all", "actuators", "thrusters", "Thruster"},
                     joined(rws, mtqs),
                     {"reaction_wheels", "ReactionWheel", "magnetorquers",
                      "Magnetorquer"},
                     "thruster", {"reaction_wheel", "magnetorquer"})};
  }

private:
  static std::vector<std::string> joined(std::vector<std::string> first,
                                         const std::vector<std::string> &second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
  }
};

// Number the command names in the order in which they are first used.
class CommandCodes {
public:
  int code(const std::string &command) {
    return codes_.emplace(command, static_cast<int>(codes_.size()))
        .first->second;
  }

private:
  std::map<std::string, int> codes_;
};

struct Timer {
  double duration;
  int target;
  int priority;
  std::vector<int> sources;
};

// One timer for each mode that has a duration and an auto_target.
std::vector<Timer> duration_timers(const StateMachine &sm,
                                   const ModeTree &tree) {
  std::vector<Timer> timers;
  for (const Mode &mode : sm.modes) {
    if (!mode.submodes.empty() && mode.duration && mode.auto_target) {
      timers.push_back({*mode.duration, tree.target(*mode.auto_target), 0,
                        tree.sources(mode.name + ".*")});
    }
  }
  for (std::size_t idx = 0; idx < tree.size(); ++idx) {
    const Mode &leaf = *tree.modes[idx];
    const Mode *parent = tree.parents[idx];
    if (!leaf.duration || !leaf.auto_target) {
      continue;
    }
    std::string target = *leaf.auto_target;
    // A plain name means a sibling submode before a top-level mode.
    if (parent != nullptr && target.find('.') == std::string::npos &&
        tree.ids.count(parent->name + "." + target) > 0) {
      target = parent->name + "." + target;
    }
    timers.push_back({*leaf.duration, tree.target(target), 0,
                      std::vector<int>{static_cast<int>(idx)}});
  }
  return timers;
}

// Set the ADCS mode, goal and device masks that each state applies.
void set_state_bindings(const ModeTree &tree,
                        const std::map<std::string, int> &adcs_mode_to_id,
                        const Devices &devices, GoalTable &goals,
                        OBCRuntime &rt) {
  using GoalPtr = std::shared_ptr<omni::hardware::goals::Goal>;
  const auto adcs_mode = [&](const std::string &name) {
    const auto found = adcs_mode_to_id.find(name);
    if (found == adcs_mode_to_id.end()) {
      throw std::invalid_argument("OBC binding references unknown ADCS mode: " +
                                  name);
    }
    return found->second;
  };
  const auto unset = [](std::size_t size) {
    return std::vector<std::int8_t>(size, -1);
  };
  const std::size_t ns = tree.size();
  rt.state_root = tree.roots;
  rt.state_adcs_mode.assign(ns, -1);
  rt.state_adcs_goal.assign(ns, -1);
  rt.state_sensor_mask.assign(ns, unset(devices.sensors.size()));
  rt.state_rw_mask.assign(ns, unset(devices.rws.size()));
  rt.state_mtq_mask.assign(ns, unset(devices.mtqs.size()));
  rt.state_thruster_mask.assign(ns, unset(devices.thrusters.size()));

  for (std::size_t i = 0; i < ns; ++i) {
    if (const auto &binding = tree.binding(i, &ModeBindings::adcs)) {
      if (const auto *name = std::get_if<std::string>(&*binding)) {
        rt.state_adcs_mode[i] = adcs_mode(*name);
      } else if (const auto *goal = std::get_if<GoalPtr>(&*binding)) {
        rt.state_adcs_goal[i] = goals.register_goal(*goal);
      } else if (const auto *both =
                     std::get_if<std::pair<std::string, GoalPtr>>(&*binding)) {
        rt.state_adcs_mode[i] = adcs_mode(both->first);
        rt.state_adcs_goal[i] = goals.register_goal(both->second);
      }
    }
    if (const auto &spec = tree.binding(i, &ModeBindings::sensors)) {
      rt.state_sensor_mask[i] = devices.sensor_mask(spec);
    }
    if (const auto &spec = tree.binding(i, &ModeBindings::actuators)) {
      ActuatorMasks masks = devices.actuator_masks(spec);
      rt.state_rw_mask[i] = std::move(masks.rw);
      rt.state_mtq_mask[i] = std::move(masks.mtq);
      rt.state_thruster_mask[i] = std::move(masks.thruster);
    }
  }
}

// The local vertical depends on geodetic latitude, independent of height.
PlaceECEF place_ecef(const omni::hardware::goals::CoordinateGoal &place) {
  const double phi = radians(place.lat_deg()), lambda = radians(place.lon_deg());
  return {place.target_ecef_m(), Eigen::Vector3d(std::cos(phi) * std::cos(lambda),
                                                 std::cos(phi) * std::sin(lambda), std::sin(phi))};
}

// Writes the postfix condition program. Each operation has a kind, a numeric
// argument and an optional table index. Composite conditions emit their
// children first. A clock belongs to the transition that created it, even
// when several source modes share it.
class ConditionCompiler {
public:
  explicit ConditionCompiler(OBCRuntime &runtime) : rt_(runtime) {}

  // Returns the half-open range of operations of one transition.
  std::pair<int, int> compile(const Trigger &trigger,
                              const std::vector<int> &sources) {
    const int start = static_cast<int>(rt_.cond_op_kind.size());
    visit(trigger, sources);
    const int end = static_cast<int>(rt_.cond_op_kind.size());
    check_condition_stack(rt_.cond_op_kind, start, end);
    return {start, end};
  }

  std::vector<Timer> after_timers;
  std::vector<std::vector<int>> hold_sources;

private:
  void emit(int kind, double parameter = 0.0, int index = -1) {
    rt_.cond_op_kind.push_back(kind);
    rt_.cond_op_param.push_back(parameter);
    rt_.cond_op_fov_idx.push_back(index);
  }

  template <typename Composite>
  void visit_all(const Composite &composite, int operation,
                 const std::vector<int> &sources) {
    const auto &triggers = composite.triggers();
    visit(*triggers[0], sources);
    for (std::size_t i = 1; i < triggers.size(); ++i) {
      visit(*triggers[i], sources);
      emit(operation);
    }
  }

  // InFOV and GroundStationElevationAbove share one table of places.
  void emit_place(int kind, double lat, double lon, double alt, double limit,
                  bool negate) {
    const omni::hardware::goals::CoordinateGoal place(lat, lon, alt);
    emit(kind, 0.0, static_cast<int>(rt_.cond_fov_ecef.size()));
    rt_.cond_fov_ecef.push_back(place_ecef(place));
    rt_.cond_fov_limit_rad.push_back(limit);
    rt_.cond_fov_negate.push_back(negate);
  }

  template <typename SunAngle>
  void emit_sun(int kind, const SunAngle &trigger, double angle_deg) {
    const auto &b = trigger.boresight();
    rt_.has_sun_cond = true;
    emit(kind, 0.0, static_cast<int>(rt_.cond_sun_boresights.size()));
    rt_.cond_sun_boresights.push_back(
        Eigen::Vector3d(b[0], b[1], b[2]).normalized());
    rt_.cond_sun_cos.push_back(std::cos(radians(angle_deg)));
  }

  void visit(const Trigger &trigger, const std::vector<int> &sources) {
    const Trigger *t = &trigger;
    if (const auto *all = dynamic_cast<const And *>(t)) {
      visit_all(*all, COND_AND, sources);
    } else if (const auto *any = dynamic_cast<const Or *>(t)) {
      visit_all(*any, COND_OR, sources);
    } else if (const auto *inverse = dynamic_cast<const Not *>(t)) {
      visit(*inverse->trigger(), sources);
      emit(COND_NOT);
    } else if (const auto *missing = dynamic_cast<const Unavailable *>(t)) {
      visit(*missing->trigger(), sources);
      emit(COND_UNAVAILABLE);
    } else if (const auto *after = dynamic_cast<const After *>(t)) {
      emit(COND_AFTER, after->duration(),
           static_cast<int>(after_timers.size()));
      after_timers.push_back({after->duration(), -1, 0, sources});
    } else if (const auto *hold = dynamic_cast<const HoldFor *>(t)) {
      visit(*hold->trigger(), sources);
      emit(COND_HOLD_FOR, hold->duration(),
           static_cast<int>(hold_sources.size()));
      hold_sources.push_back(sources);
    } else if (const auto *fov = dynamic_cast<const InFOV *>(t)) {
      emit_place(COND_IN_FOV, fov->lat(), fov->lon(), fov->alt_km(),
                 radians(fov->max_off_nadir_deg()), fov->negate());
    } else if (const auto *station =
                   dynamic_cast<const GroundStationElevationAbove *>(t)) {
      emit_place(COND_GS_ELEV_ABOVE, station->lat(), station->lon(), station->alt_km(),
                 radians(station->min_el_deg()), station->negate());
    } else if (const auto *below = dynamic_cast<const SunAngleBelow *>(t)) {
      emit_sun(COND_SUN_ANGLE_BELOW, *below, below->max_deg());
    } else if (const auto *above = dynamic_cast<const SunAngleAbove *>(t)) {
      emit_sun(COND_SUN_ANGLE_ABOVE, *above, above->min_deg());
    } else {
      emit_simple(trigger);
    }
  }

  // Conditions that compare one number, or that read one flag.
  void emit_simple(const Trigger &trigger) {
    const Trigger *t = &trigger;
    if (const auto *c = dynamic_cast<const RateBelow *>(t)) {
      return emit(COND_RATE_BELOW, c->threshold());
    }
    if (const auto *c = dynamic_cast<const RateAbove *>(t)) {
      return emit(COND_RATE_ABOVE, c->threshold());
    }
    if (const auto *c = dynamic_cast<const ACEBelow *>(t)) {
      rt_.has_ace_cond = true;
      return emit(COND_ACE_BELOW, c->threshold());
    }
    if (const auto *c = dynamic_cast<const ACEAbove *>(t)) {
      rt_.has_ace_cond = true;
      return emit(COND_ACE_ABOVE, c->threshold());
    }
    if (const auto *c = dynamic_cast<const WheelAbove *>(t)) {
      return emit(COND_WHEEL_ABOVE, c->threshold());
    }
    if (const auto *c = dynamic_cast<const WheelBelow *>(t)) {
      return emit(COND_WHEEL_BELOW, c->threshold());
    }
    if (const auto *c = dynamic_cast<const CovarianceAbove *>(t)) {
      return emit(COND_COV_ABOVE, c->threshold());
    }
    if (const auto *c = dynamic_cast<const CovarianceBelow *>(t)) {
      return emit(COND_COV_BELOW, c->threshold());
    }
    if (const auto *c = dynamic_cast<const MissionTimeAfter *>(t)) {
      return emit(COND_MISSION_TIME_AFTER, c->time_s());
    }
    if (const auto *c = dynamic_cast<const AltitudeBelow *>(t)) {
      return emit(COND_ALT_BELOW, c->alt_m());
    }
    if (const auto *c = dynamic_cast<const AltitudeAbove *>(t)) {
      return emit(COND_ALT_ABOVE, c->alt_m());
    }
    if (const auto *c = dynamic_cast<const WheelSaturationBelow *>(t)) {
      return emit(COND_WHEEL_SAT_BELOW, c->fraction());
    }
    if (const auto *c = dynamic_cast<const WheelSaturationAbove *>(t)) {
      return emit(COND_WHEEL_SAT_ABOVE, c->fraction());
    }
    if (const auto *c = dynamic_cast<const RateErrorBelow *>(t)) {
      rt_.has_rate_err_cond = true;
      return emit(COND_RATE_ERR_BELOW, c->threshold());
    }
    if (const auto *c = dynamic_cast<const RateErrorAbove *>(t)) {
      rt_.has_rate_err_cond = true;
      return emit(COND_RATE_ERR_ABOVE, c->threshold());
    }
    if (const auto *c = dynamic_cast<const InEclipse *>(t)) {
      rt_.has_eclipse_cond = true;
      return emit_flag(COND_IN_ECLIPSE, c->negate());
    }
    if (const auto *c = dynamic_cast<const EstimatorValid *>(t)) {
      return emit_flag(COND_EST_VALID, c->negate());
    }
    if (const auto *c = dynamic_cast<const EstimatorFailed *>(t)) {
      return emit_flag(COND_EST_FAILED, c->negate());
    }
    throw std::invalid_argument("unsupported condition trigger");
  }

  void emit_flag(int kind, bool negate) {
    emit(kind);
    if (negate) {
      emit(COND_NOT);
    }
  }

  OBCRuntime &rt_;
};

struct TelecommandRow {
  int priority;
  int code;
  int target;
  int goal;
  std::vector<std::int8_t> sensor_mask;
  ActuatorMasks actuators;
};
struct FovRow {
  int priority;
  PlaceECEF ecef;
  double limit_rad;
  bool negate;
  int target;
  int goal;
};
struct FdirRow {
  int priority;
  int monitor;
  int target;
};
struct ConditionRow {
  int priority;
  std::pair<int, int> operations;
  int target;
};

template <typename Row> using PerState = std::vector<std::vector<Row>>;

// Transitions per OBC state, one table for each kind of trigger.
struct Transitions {
  explicit Transitions(std::size_t n_states)
      : telecommand(n_states), fov(n_states), fdir(n_states),
        condition(n_states) {}

  PerState<TelecommandRow> telecommand;
  PerState<FovRow> fov;
  PerState<FdirRow> fdir;
  PerState<ConditionRow> condition;
};

template <typename Row>
void add_row(PerState<Row> &table, const std::vector<int> &sources,
             const Row &row) {
  for (const int source : sources) {
    table[static_cast<std::size_t>(source)].push_back(row);
  }
}

std::vector<Timer> completion_timers(const Transition &tr,
                                     const ModeTree &tree) {
  const int target = tree.target(tr.target);
  const std::vector<int> sources = tree.sources(tr.source);
  const auto named = tree.by_name.find(tr.source);
  if (named != tree.by_name.end() && !named->second->submodes.empty() &&
      named->second->duration) {
    // The parent's own duration, counted from the entry of the parent.
    return {{*named->second->duration, target, tr.priority, sources}};
  }
  // One clock per source leaf, each with that leaf's duration.
  std::vector<Timer> timers;
  for (const int source : sources) {
    const auto idx = static_cast<std::size_t>(source);
    if (!tree.modes[idx]->duration) {
      throw std::invalid_argument(
          completion_error(tr.source, tr.target, tree.names[idx]));
    }
    timers.push_back({*tree.modes[idx]->duration, target, tr.priority,
                      std::vector<int>{source}});
  }
  return timers;
}

int monitor_index(const OBCSubsystem &obc,
                  const std::optional<std::string> &name) {
  if (!name) {
    return -1;
  }
  if (obc.fdir) {
    const auto &monitors = obc.fdir->monitors();
    for (std::size_t i = monitors.size(); i-- > 0;) {
      if (monitors[i]->name() == *name) {
        return static_cast<int>(i);
      }
    }
  }
  throw std::invalid_argument("FDIRTriggered references unknown monitor: " +
                              *name);
}

// Sort the transitions by trigger kind and source state. Timed transitions go
// to conditions.after_timers: they share one list of clocks with the After
// triggers inside conditions.
Transitions collect_transitions(const OBCSubsystem &obc, const ModeTree &tree,
                                const Devices &devices, CommandCodes &commands,
                                GoalTable &goals,
                                ConditionCompiler &conditions) {
  Transitions table(tree.size());
  for (const Transition &tr : obc.state_machine->transitions) {
    const std::vector<int> sources = tree.sources(tr.source);
    const int target = tree.target(tr.target);
    const Trigger *trigger = tr.trigger.get();
    if (const auto *command = dynamic_cast<const Telecommand *>(trigger)) {
      const int code = commands.code(command->command());
      const int goal =
          command->goal() ? goals.register_goal(command->goal()) : -1;
      add_row(table.telecommand, sources,
              TelecommandRow{tr.priority, code, target, goal,
                             devices.sensor_mask(command->sensors()),
                             devices.actuator_masks(command->actuators())});
    } else if (const auto *fov = dynamic_cast<const InFOV *>(trigger)) {
      const auto place = std::make_shared<omni::hardware::goals::CoordinateGoal>(
          fov->lat(), fov->lon(), fov->alt_km());
      int goal = -1;
      if (fov->goal()) {
        goal = goals.register_goal(fov->goal());
      } else if (!fov->negate()) {
        goal = goals.register_goal(place);
      }
      add_row(table.fov, sources,
              FovRow{tr.priority, place_ecef(*place), radians(fov->max_off_nadir_deg()),
                     fov->negate(), target, goal});
    } else if (dynamic_cast<const Completion *>(trigger) != nullptr) {
      for (Timer &timer : completion_timers(tr, tree)) {
        conditions.after_timers.push_back(std::move(timer));
      }
    } else if (const auto *after = dynamic_cast<const After *>(trigger)) {
      conditions.after_timers.push_back(
          {after->duration(), target, tr.priority, sources});
    } else if (const auto *fdir =
                   dynamic_cast<const FDIRTriggered *>(trigger)) {
      add_row(table.fdir, sources,
              FdirRow{tr.priority, monitor_index(obc, fdir->monitor()), target});
    } else if (trigger != nullptr) {
      add_row(table.condition, sources,
              ConditionRow{tr.priority, conditions.compile(*trigger, sources),
                           target});
    }
  }
  return table;
}

// Store the start and end row of each state and append its rows, from high to
// low priority. Equal priorities keep the order of the state machine.
template <typename Row, typename Append>
void flatten(PerState<Row> &table, std::vector<int> &start,
             std::vector<int> &end, Append append) {
  int cursor = 0;
  for (std::vector<Row> &rows : table) {
    std::stable_sort(rows.begin(), rows.end(), [](const Row &a, const Row &b) {
      return a.priority > b.priority;
    });
    start.push_back(cursor);
    for (const Row &row : rows) {
      append(row);
    }
    cursor += static_cast<int>(rows.size());
    end.push_back(cursor);
  }
}

void set_transitions(Transitions &table, OBCRuntime &rt) {
  flatten(table.telecommand, rt.tc_trans_start, rt.tc_trans_end, [&rt](const TelecommandRow &row) {
    rt.tc_trans_code.push_back(row.code);
    rt.tc_trans_target.push_back(row.target);
    rt.tc_trans_goal.push_back(row.goal);
    rt.tc_trans_sensor_mask.push_back(row.sensor_mask);
    rt.tc_trans_rw_mask.push_back(row.actuators.rw);
    rt.tc_trans_mtq_mask.push_back(row.actuators.mtq);
    rt.tc_trans_thruster_mask.push_back(row.actuators.thruster);
  });
  flatten(table.fov, rt.fov_trans_start, rt.fov_trans_end, [&rt](const FovRow &row) {
    rt.fov_ecef.push_back(row.ecef);
    rt.fov_limit_rad.push_back(row.limit_rad);
    rt.fov_negate.push_back(row.negate);
    rt.fov_target.push_back(row.target);
    rt.fov_goal.push_back(row.goal);
  });
  flatten(table.fdir, rt.fdir_trans_start, rt.fdir_trans_end, [&rt](const FdirRow &row) {
    rt.fdir_trans_monitor.push_back(row.monitor);
    rt.fdir_trans_target.push_back(row.target);
  });
  flatten(table.condition, rt.cond_trans_start, rt.cond_trans_end, [&rt](const ConditionRow &row) {
    rt.cond_trans_op_start.push_back(row.operations.first);
    rt.cond_trans_op_end.push_back(row.operations.second);
    rt.cond_trans_target.push_back(row.target);
  });
}

// Merge the timelines of the OBC and its state machine, sorted by time.
void set_command_timeline(const OBCSubsystem &obc, CommandCodes &commands,
                          GoalTable &goals, OBCRuntime &rt) {
  std::vector<TimelineEntry> entries = obc.state_machine->timeline;
  entries.insert(entries.end(), obc.timeline.begin(), obc.timeline.end());
  std::stable_sort(entries.begin(), entries.end(),
                   [](const TimelineEntry &a, const TimelineEntry &b) {
                     return std::get<0>(a) < std::get<0>(b);
                   });
  for (const TimelineEntry &entry : entries) {
    const auto &goal = std::get<2>(entry);
    rt.tc_times.push_back(std::get<0>(entry));
    rt.tc_codes.push_back(commands.code(std::get<1>(entry)));
    rt.tc_goals.push_back(goal ? goals.register_goal(goal) : -1);
  }
  rt.tc_times.push_back(std::numeric_limits<double>::infinity());
  rt.tc_codes.push_back(-1);
  rt.tc_goals.push_back(-1);
}

// Mark states whose full name, own name or top-level mode is in `names`.
std::vector<bool> states_named(const std::vector<std::string> &names,
                               const ModeTree &tree) {
  std::vector<bool> marked(tree.size(), false);
  for (const std::string &name : names) {
    bool found = false;
    for (std::size_t i = 0; i < tree.size(); ++i) {
      const Mode *parent = tree.parents[i];
      if (name == tree.names[i] || name == tree.modes[i]->name ||
          (parent != nullptr && name == parent->name)) {
        marked[i] = true;
        found = true;
      }
    }
    if (!found) {
      throw std::invalid_argument("ACEMonitor.modes contains unknown mode '" + name + "'");
    }
  }
  return marked;
}

// Fill the monitor table; ACE clocks start at work slot `ace_timer_base`.
void set_fdir(const OBCSubsystem &obc, const ModeTree &tree, int ace_timer_base,
              OBCRuntime &rt) {
  if (!obc.fdir || obc.fdir->monitors().empty()) {
    return;
  }
  rt.fdir_enabled = true;
  rt.fdir_safe_state = tree.target(obc.fdir->safe_mode());
  int n_ace_timers = 0;
  for (const auto &monitor : obc.fdir->monitors()) {
    const auto add = [&](int kind, double threshold,
                         const std::optional<std::string> &target) {
      rt.fdir_monitor_kinds.push_back(kind);
      rt.fdir_monitor_thresholds.push_back(threshold);
      rt.fdir_monitor_targets.push_back(target ? tree.target(*target)
                                               : rt.fdir_safe_state);
    };
    double duration = 0.0;
    int ace_slot = -1;
    std::vector<bool> scope(tree.size(), true);
    if (const auto *rate =
            dynamic_cast<const AngularRateMonitor *>(monitor.get())) {
      add(FDIR_ANGULAR_RATE, rate->max_rate(), rate->target_mode());
    } else if (const auto *wheel =
                   dynamic_cast<const WheelSaturationMonitor *>(
                       monitor.get())) {
      add(FDIR_WHEEL_SAT, wheel->max_fraction(), wheel->target_mode());
    } else if (const auto *ace =
                   dynamic_cast<const ACEMonitor *>(monitor.get())) {
      add(FDIR_ACE, ace->max_ace(), ace->target_mode());
      rt.has_ace_cond = true;
      duration = ace->duration();
      if (duration > 0.0) {
        ace_slot = ace_timer_base + n_ace_timers++;
      }
      if (ace->modes()) {
        scope = states_named(*ace->modes(), tree);
      }
    } else if (const auto *covariance =
                   dynamic_cast<const CovarianceMonitor *>(monitor.get())) {
      add(FDIR_COV, covariance->max_trace(), covariance->target_mode());
    } else {
      throw std::invalid_argument("unsupported FDIR monitor");
    }
    rt.fdir_monitor_durations.push_back(duration);
    rt.fdir_monitor_ace_slot.push_back(ace_slot);
    rt.fdir_monitor_scope.push_back(std::move(scope));
  }
}

void set_timers(const std::vector<Timer> &timers,
                const std::vector<std::vector<int>> &hold_sources,
                OBCRuntime &rt) {
  const auto ns = static_cast<std::size_t>(rt.n_states);
  const auto mark = [ns](std::vector<std::uint8_t> &mask, std::size_t row,
                         const std::vector<int> &sources) {
    for (const int source : sources) {
      mask[row * ns + static_cast<std::size_t>(source)] = 1;
    }
  };
  rt.n_after_timers = static_cast<int>(timers.size());
  rt.after_src_mask.assign(timers.size() * ns, 0);
  for (std::size_t i = 0; i < timers.size(); ++i) {
    mark(rt.after_src_mask, i, timers[i].sources);
    rt.after_duration.push_back(timers[i].duration);
    rt.after_target.push_back(timers[i].target);
    rt.after_priority.push_back(timers[i].priority);
  }
  rt.n_hold_timers = static_cast<int>(hold_sources.size());
  rt.hold_src_mask.assign(hold_sources.size() * ns, 0);
  for (std::size_t i = 0; i < hold_sources.size(); ++i) {
    mark(rt.hold_src_mask, i, hold_sources[i]);
  }
}

} // namespace

// The Python and Rust versions have the same steps under the same names. Goals
// and command codes are numbered in the order of these steps.
OBCRuntime prepare_obc(const OBCSubsystem *obc,
                       const std::map<std::string, int> &adcs_mode_to_id,
                       GoalTable *goal_table,
                       const std::vector<std::string> &sensor_names,
                       const std::vector<std::string> &rw_names,
                       const std::vector<std::string> &mtq_names,
                       const std::vector<std::string> &thruster_names,
                       const std::vector<double> &rw_max_momentum) {
  if (obc == nullptr || !obc->state_machine) {
    return disabled_runtime();
  }

  const StateMachine &sm = *obc->state_machine;
  GoalTable local_goals;
  GoalTable &goals = goal_table != nullptr ? *goal_table : local_goals;
  const Devices devices{sensor_names, rw_names, mtq_names, thruster_names};
  const ModeTree tree(sm.modes);

  OBCRuntime rt;
  rt.enabled = true;
  rt.rw_max_momentum = rw_max_momentum;
  rt.initial_state = tree.target(sm.initial);
  rt.n_states = static_cast<int>(tree.size());
  rt.mode_names = tree.names;

  const std::vector<Timer> mode_timers = duration_timers(sm, tree);
  set_state_bindings(tree, adcs_mode_to_id, devices, goals, rt);
  CommandCodes commands;
  ConditionCompiler conditions(rt);
  Transitions transitions =
      collect_transitions(*obc, tree, devices, commands, goals, conditions);
  set_transitions(transitions, rt);
  set_command_timeline(*obc, commands, goals, rt);

  // The index of a timer is the work slot of its clock. Mode.duration timers
  // go last, so a Completion on the same mode wins a tie against that mode's
  // auto_target.
  std::vector<Timer> timers = std::move(conditions.after_timers);
  timers.insert(timers.end(), mode_timers.begin(), mode_timers.end());
  set_timers(timers, conditions.hold_sources, rt);
  set_fdir(*obc, tree,
           static_cast<int>(OBC_WORK_BASE) + rt.n_hold_timers +
               rt.n_after_timers,
           rt);
  return rt;
}

void OBCRuntime::pause_for_commands(double elapsed_s, const Eigen::VectorXd &y,
                                    const std::vector<double> &work) {
  if (!session || !time_reached(elapsed_s, session->next_pause_s)) return;
  const auto [next, arrivals] =
      session->pause(elapsed_s, y, static_cast<int>(work[0]));
  session->next_pause_s = next;

  auto &sequences = session->sequences;
  if (sequences.empty()) sequences.assign(tc_times.size(), -1);
  const auto cursor = static_cast<std::size_t>(work[1]);
  for (const auto &[time, code, sequence] : arrivals) {
    // Keep the consumed prefix untouched. A tie follows all pending commands
    // at that time, including earlier submissions, before the +inf sentinel.
    const auto pos = std::upper_bound(tc_times.begin() + cursor,
                                      tc_times.end() - 1, time);
    const auto i = pos - tc_times.begin();
    tc_times.insert(pos, time);
    tc_codes.insert(tc_codes.begin() + i, code);
    tc_goals.insert(tc_goals.begin() + i, -1);
    sequences.insert(sequences.begin() + i, sequence);
  }
}

std::vector<double> init_obc_work(const OBCRuntime &runtime) {
  // Layout: [state, tc_idx, next_timed_t, fdir_latched, reserved, est_failed,
  // *hold_t, *after_t, *ace_t]. after_t[i] is the start time of timed
  // transition i (-1 while its source set is not occupied); next_timed_t is
  // the earliest deadline among the ones that can fire in the current state.
  const std::size_t n_ace = static_cast<std::size_t>(std::count_if(
      runtime.fdir_monitor_ace_slot.begin(), runtime.fdir_monitor_ace_slot.end(),
      [](int slot) { return slot >= 0; }));
  const std::size_t after_base =
      OBC_WORK_BASE + static_cast<std::size_t>(runtime.n_hold_timers);
  const auto n_after = static_cast<std::size_t>(runtime.n_after_timers);
  std::vector<double> work(after_base + n_after + n_ace, -1.0);
  work[0] = static_cast<double>(runtime.initial_state);
  work[1] = 0.0;
  work[2] = std::numeric_limits<double>::infinity();
  work[3] = 0.0;
  work[UNAVAILABLE_SLOT] = 0.0;
  work[ESTIMATOR_FAILED_SLOT] = 0.0;
  const auto ns = static_cast<std::size_t>(runtime.n_states);
  const auto init = static_cast<std::size_t>(runtime.initial_state);
  for (std::size_t i = 0; i < n_after; ++i) {
    if (runtime.after_src_mask[i * ns + init] != 0) {
      work[after_base + i] = 0.0;
      if (runtime.after_target[i] >= 0) {
        work[2] = std::min(work[2], runtime.after_duration[i]);
      }
    }
  }
  return work;
}

// Test the station elevation mask or the local horizon plus off-nadir cone.
static bool visible(const Eigen::Vector3d &sat, const PlaceECEF &place, double limit, int kind) {
  const Eigen::Vector3d rel = sat - place.position_m;
  const double distance = rel.norm();
  const double radius = sat.norm();
  constexpr double tol = 32.0 * std::numeric_limits<double>::epsilon();
  if (distance <= tol * radius || radius == 0.0) {
    return false;
  }
  // atan2 retains angular resolution near zenith and in very narrow cones.
  const double vertical = rel.dot(place.up);
  if (kind == COND_GS_ELEV_ABOVE) {
    return std::atan2(vertical, rel.cross(place.up).norm()) + tol >= limit;
  }
  return vertical >= -tol * distance &&
         std::atan2(rel.cross(sat).norm(), rel.dot(sat)) <= limit + tol;
}

static std::pair<Decision, bool>
eval_cond_rpn(int op_start, int op_end, const Eigen::Ref<const Eigen::VectorXd> &y,
              double elapsed_s, double epoch_jd, const OBCRuntime &obc, std::vector<double> &work,
              double ace_rad, double cov_trace, bool in_eclipse, double rate_err, double sun_x,
              double sun_y, double sun_z, bool est_valid, double body_rate,
              PendingReadings pending = {}) {
  Decision stack[kConditionStackSize] = {};
  // Distinguish an unknown waiting on the first sample from a missing
  // dependency. Only unresolved operands contribute to a strict error.
  bool missing[kConditionStackSize] = {};
  int sp = 0;
  double w_sq = 0.0;
  for (Eigen::Index j = 13; j < y.size(); ++j) {
    w_sq += y[j] * y[j];
  }
  const double wheel_norm = std::sqrt(w_sq);
  double max_sat = 0.0;
  bool has_sat = y.size() > 13 &&
                 obc.rw_max_momentum.size() == static_cast<std::size_t>(y.size() - 13) &&
                 !std::isnan(wheel_norm);
  if (has_sat) {
    const std::size_t n_check = std::min(
        static_cast<std::size_t>(y.size() - 13), obc.rw_max_momentum.size());
    for (std::size_t j = 0; j < n_check; ++j) {
      const double h_max = obc.rw_max_momentum[j];
      if (h_max > 0.0) {
        const double sat =
            std::abs(y[13 + static_cast<Eigen::Index>(j)]) / h_max;
        if (sat > max_sat) {
          max_sat = sat;
        }
      } else {
        has_sat = false;
        break;
      }
    }
  }
  const Eigen::Vector3d r_sat = y.segment<3>(7);
  const double r_norm = r_sat.norm();
  const double alt_m = r_norm - obc.reference_radius_m;
  for (int op_i = op_start; op_i < op_end; ++op_i) {
    const auto idx = static_cast<std::size_t>(op_i);
    const int kind = obc.cond_op_kind[idx];
    const double param = obc.cond_op_param[idx];
    const int previous = sp;
    switch (kind) {
    case COND_AND:
    case COND_OR: {
      --sp;
      const auto a = stack[sp - 1], b = stack[sp];
      missing[sp - 1] =
          (a == Decision::Unknown && missing[sp - 1]) || (b == Decision::Unknown && missing[sp]);
      stack[sp - 1] = kind == COND_AND ? std::min(a, b) : std::max(a, b);
      break;
    }
    case COND_NOT:
      if (stack[sp - 1] != Decision::Unknown)
        stack[sp - 1] = condition(stack[sp - 1] == Decision::False);
      break;
    case COND_UNAVAILABLE:
      stack[sp - 1] = condition(stack[sp - 1] == Decision::Unknown);
      break;
    case COND_RATE_BELOW:
      stack[sp++] = condition(body_rate < param, body_rate >= 0.0);
      break;
    case COND_RATE_ABOVE:
      stack[sp++] = condition(body_rate > param, body_rate >= 0.0);
      break;
    case COND_ACE_BELOW:
      stack[sp++] = condition(ace_rad < param, std::isfinite(ace_rad));
      break;
    case COND_ACE_ABOVE:
      stack[sp++] = condition(ace_rad > param, std::isfinite(ace_rad));
      break;
    case COND_WHEEL_ABOVE:
      stack[sp++] = condition(wheel_norm > param, y.size() > 13 && !std::isnan(wheel_norm));
      break;
    case COND_WHEEL_BELOW:
      stack[sp++] = condition(wheel_norm < param, y.size() > 13 && !std::isnan(wheel_norm));
      break;
    // NaN means unavailable. A positive overflow exceeds every finite threshold.
    case COND_COV_ABOVE:
      stack[sp++] = condition(cov_trace > param, cov_trace >= 0.0);
      break;
    case COND_COV_BELOW:
      stack[sp++] = condition(cov_trace < param, cov_trace >= 0.0);
      break;
    case COND_IN_ECLIPSE:
      stack[sp++] = condition(in_eclipse, std::isfinite(r_norm));
      break;
    case COND_AFTER: {
      // The clock of this transition, started when its source set was entered.
      const double start_t =
          work[OBC_WORK_BASE + static_cast<std::size_t>(obc.n_hold_timers) +
               static_cast<std::size_t>(obc.cond_op_fov_idx[idx])];
      stack[sp++] = condition(start_t >= 0.0 && time_reached(elapsed_s, start_t + param));
      break;
    }
    case COND_HOLD_FOR: {
      const std::size_t slot =
          OBC_WORK_BASE + static_cast<std::size_t>(obc.cond_op_fov_idx[idx]);
      if (stack[sp - 1] == Decision::True) {
        if (work[slot] < 0.0) {
          work[slot] = elapsed_s;
        }
        stack[sp - 1] = condition(time_reached(elapsed_s, work[slot] + param));
      } else {
        work[slot] = -1.0;
      }
      break;
    }
    case COND_MISSION_TIME_AFTER:
      stack[sp++] = condition(time_reached(elapsed_s, param));
      break;
    case COND_IN_FOV:
    case COND_GS_ELEV_ABOVE: {
      const auto site = static_cast<std::size_t>(obc.cond_op_fov_idx[idx]);
      const Eigen::Matrix3d rot = omni::frames::ecef_to_gcrf_matrix(epoch_jd, epoch_jd);
      const bool seen = visible(rot.transpose() * r_sat, obc.cond_fov_ecef[site],
                                obc.cond_fov_limit_rad[site], kind);
      stack[sp++] = condition(seen != obc.cond_fov_negate[site], std::isfinite(r_norm));
      break;
    }
    case COND_SUN_ANGLE_BELOW:
    case COND_SUN_ANGLE_ABOVE: {
      Decision result = Decision::Unknown;
      if (std::isfinite(sun_x) && std::isfinite(sun_y) &&
          std::isfinite(sun_z)) {
        const Eigen::Vector3d sun_rel(sun_x - r_sat[0], sun_y - r_sat[1],
                                      sun_z - r_sat[2]);
        const double s_norm = sun_rel.norm();
        if (s_norm > 0.0 && std::isfinite(s_norm)) {
          const Eigen::Vector3d u_sun_eci = sun_rel / s_norm;
          const double qw = y[0], qx = y[1], qy = y[2], qz = y[3];
          Eigen::Matrix3d dcm;
          dcm(0, 0) = qw * qw + qx * qx - qy * qy - qz * qz;
          dcm(0, 1) = 2.0 * (qx * qy - qw * qz);
          dcm(0, 2) = 2.0 * (qx * qz + qw * qy);
          dcm(1, 0) = 2.0 * (qx * qy + qw * qz);
          dcm(1, 1) = qw * qw - qx * qx + qy * qy - qz * qz;
          dcm(1, 2) = 2.0 * (qy * qz - qw * qx);
          dcm(2, 0) = 2.0 * (qx * qz - qw * qy);
          dcm(2, 1) = 2.0 * (qy * qz + qw * qx);
          dcm(2, 2) = qw * qw - qx * qx - qy * qy + qz * qz;
          const Eigen::Vector3d u_sun_body = dcm * u_sun_eci;
          const auto sidx = static_cast<std::size_t>(obc.cond_op_fov_idx[idx]);
          const double cos_ang = obc.cond_sun_boresights[sidx].dot(u_sun_body);
          const bool matches = kind == COND_SUN_ANGLE_BELOW ? cos_ang > obc.cond_sun_cos[sidx]
                                                            : cos_ang < obc.cond_sun_cos[sidx];
          result = condition(matches, std::isfinite(cos_ang));
        }
      }
      stack[sp++] = result;
      break;
    }
    case COND_ALT_BELOW:
      stack[sp++] = condition(alt_m < param, std::isfinite(alt_m));
      break;
    case COND_ALT_ABOVE:
      stack[sp++] = condition(alt_m > param, std::isfinite(alt_m));
      break;
    case COND_WHEEL_SAT_BELOW:
      stack[sp++] = condition(max_sat < param, has_sat);
      break;
    case COND_WHEEL_SAT_ABOVE:
      stack[sp++] = condition(max_sat > param, has_sat);
      break;
    case COND_RATE_ERR_BELOW:
      stack[sp++] = condition(rate_err < param, rate_err >= 0.0);
      break;
    case COND_RATE_ERR_ABOVE:
      stack[sp++] = condition(rate_err > param, rate_err >= 0.0);
      break;
    case COND_EST_FAILED:
      stack[sp++] = condition(work[ESTIMATOR_FAILED_SLOT] != 0.0);
      break;
    case COND_EST_VALID:
      stack[sp++] = condition(est_valid && work[ESTIMATOR_FAILED_SLOT] == 0.0);
      break;
    default:
      break;
    }
    if (sp > previous && stack[previous] == Decision::Unknown) {
      switch (kind) {
      case COND_WHEEL_ABOVE:
      case COND_WHEEL_BELOW:
      case COND_WHEEL_SAT_ABOVE:
      case COND_WHEEL_SAT_BELOW:
        missing[previous] = !pending.wheels;
        break;
      case COND_RATE_ABOVE:
      case COND_RATE_BELOW:
        missing[previous] = !pending.gyro;
        break;
      case COND_RATE_ERR_ABOVE:
      case COND_RATE_ERR_BELOW:
        missing[previous] = !pending.rate_error;
        break;
      default:
        missing[previous] = true;
      }
    }
  }
  return {sp > 0 ? stack[0] : Decision::False, stack[0] == Decision::Unknown && missing[0]};
}

// Evaluate a just-entered state's condition transitions without firing them.
// Only the side effect matters: a HoldFor whose condition holds at the entry
// tick starts its timer there, as After counts from the entry. Entries through
// a telecommand or a timed transition get this from step 4; FDIR, InFOV and
// condition entries return early and call this instead.
static void eval_entry_conditions(int state,
                                  const Eigen::Ref<const Eigen::VectorXd> &y,
                                  double elapsed_s, double epoch_jd,
                                  const OBCRuntime &obc,
                                  std::vector<double> &work, double ace_rad,
                                  double cov_trace, bool in_eclipse,
                                  double rate_err, double sun_x, double sun_y,
                                  double sun_z, bool est_valid, double body_rate) {
  const auto s = static_cast<std::size_t>(state);
  for (int k = obc.cond_trans_start[s]; k < obc.cond_trans_end[s]; ++k) {
    const auto ku = static_cast<std::size_t>(k);
    (void)eval_cond_rpn(obc.cond_trans_op_start[ku], obc.cond_trans_op_end[ku], y, elapsed_s,
                        epoch_jd, obc, work, ace_rad, cov_trace, in_eclipse, rate_err, sun_x, sun_y,
                        sun_z, est_valid, body_rate);
  }
}

std::tuple<int, int, int, int, int>
step_obc_core(const Eigen::Ref<const Eigen::VectorXd> &y, double elapsed_s, double epoch_jd,
              double /*dt_obc*/, const OBCRuntime &obc, std::vector<double> &work, double ace_rad,
              double cov_trace, bool in_eclipse, double rate_err, double sun_x, double sun_y,
              double sun_z, bool est_valid, std::optional<double> rate_magnitude,
              PendingReadings pending, const std::function<void(int, int)> &on_telecommand) {
  work[UNAVAILABLE_SLOT] = 0.0;
  // Standalone callers supply a state. Propagators pass the selected onboard speed.
  const double body_rate = rate_magnitude ? *rate_magnitude : rate_norm(y[4], y[5], y[6]);
  int state = static_cast<int>(work[0]);
  int cmd_mode = -1;
  int cmd_goal = -1;
  int entered_state = -1;
  int fired_tc_idx = -1;

  // 1. Fast FDIR check.
  if (obc.fdir_enabled && work[3] == 0.0) {
    for (std::size_t i = 0; i < obc.fdir_monitor_kinds.size(); ++i) {
      const int mkind = obc.fdir_monitor_kinds[i];
      const double limit = obc.fdir_monitor_thresholds[i];
      bool tripped = false;
      bool missing = false;
      if (mkind == FDIR_ANGULAR_RATE) {
        missing = std::isnan(body_rate) && !pending.gyro;
        tripped = body_rate > limit;
      } else if (mkind == FDIR_WHEEL_SAT) {
        missing =
            y.size() <= 13 || obc.rw_max_momentum.size() != static_cast<std::size_t>(y.size() - 13);
        if (y.size() > 13 && !obc.rw_max_momentum.empty()) {
          const std::size_t n_check = std::min(
              static_cast<std::size_t>(y.size() - 13), obc.rw_max_momentum.size());
          for (std::size_t j = 0; j < n_check; ++j) {
            const double h_max = obc.rw_max_momentum[j];
            const double momentum = y[13 + static_cast<Eigen::Index>(j)];
            if (h_max <= 0.0 || (std::isnan(momentum) && !pending.wheels)) {
              missing = true;
            } else if (std::abs(momentum) / h_max > limit) {
              tripped = true;
              break;
            }
          }
        }
      } else if (mkind == FDIR_ACE) {
        const int ace_slot = obc.fdir_monitor_ace_slot[i];
        if (!obc.fdir_monitor_scope[i][static_cast<std::size_t>(state)]) {
          if (ace_slot >= 0) {
            work[static_cast<std::size_t>(ace_slot)] = -1.0;
          }
        } else {
          missing = !std::isfinite(ace_rad);
          const bool above = !missing && ace_rad > limit;
          if (ace_slot >= 0) {
            // Debounce: the error must stay above the limit for the monitor
            // duration before commanding the target mode.
            double &slot = work[static_cast<std::size_t>(ace_slot)];
            if (above) {
              if (slot < 0.0) {
                slot = elapsed_s;
              }
              tripped = time_reached(
                  elapsed_s, slot + obc.fdir_monitor_durations[i]);
            } else {
              slot = -1.0;
            }
          } else {
            tripped = above;
          }
        }
      } else if (mkind == FDIR_COV) {
        missing = !(cov_trace >= 0.0);
        tripped = cov_trace > limit;
      }
      if (missing && !tripped && work[UNAVAILABLE_SLOT] == 0.0)
        work[UNAVAILABLE_SLOT] = -static_cast<double>(i + 1);
      if (tripped) {
        work[3] = 1.0;
        int fdir_target = obc.fdir_monitor_targets[i];
        const int f_start = obc.fdir_trans_start[static_cast<std::size_t>(state)];
        const int f_end = obc.fdir_trans_end[static_cast<std::size_t>(state)];
        for (int k = f_start; k < f_end; ++k) {
          const int mon_filter = obc.fdir_trans_monitor[static_cast<std::size_t>(k)];
          if (mon_filter < 0 || mon_filter == static_cast<int>(i)) {
            fdir_target = obc.fdir_trans_target[static_cast<std::size_t>(k)];
            break;
          }
        }
        const auto [st, cm, cg] = enter_state(fdir_target, elapsed_s, obc, work, -1);
        eval_entry_conditions(st, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace, in_eclipse,
                              rate_err, sun_x, sun_y, sun_z, est_valid, body_rate);
        return {st, cm, cg, st, -1};
      }
    }
  }

  // 2. Telecommand & auto-completion wake-up check.
  auto tc_idx = static_cast<std::size_t>(work[1]);
  const double next_tc_t = obc.tc_times[tc_idx];
  const double auto_t = work[2];
  if (time_reached(elapsed_s, next_tc_t) || time_reached(elapsed_s, auto_t)) {
    while (time_reached(elapsed_s, obc.tc_times[tc_idx])) {
      const int cmd = obc.tc_codes[tc_idx];
      const int tl_goal = obc.tc_goals[tc_idx];
      bool matched = false;
      ++tc_idx;
      work[1] = static_cast<double>(tc_idx);
      const int start = obc.tc_trans_start[static_cast<std::size_t>(state)];
      const int end = obc.tc_trans_end[static_cast<std::size_t>(state)];
      for (int k = start; k < end; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        if (obc.tc_trans_code[ku] == cmd) {
          const int target = obc.tc_trans_target[ku];
          if (target != state) {
            work[3] = 0.0;
          }
          const int tr_goal = obc.tc_trans_goal[ku];
          const int override_goal = (tl_goal >= 0) ? tl_goal : tr_goal;
          const auto [st, cm, cg] =
              enter_state(target, elapsed_s, obc, work, override_goal);
          state = st;
          entered_state = state;
          fired_tc_idx = k;
          // The summary returns only the last match. Apply each command's
          // switches before an unrelated later command can hide the change.
          if (on_telecommand)
            on_telecommand(state, k);
          matched = true;
          merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
          break;
        }
      }
      if (obc.session) {
        const int sequence = obc.session->sequences[tc_idx - 1];
        if (sequence >= 0) obc.session->handled(sequence, elapsed_s, matched);
      }
    }

    // Timed transitions (After, Completion, Mode.duration), one clock each.
    // Among the ones that are due the highest priority fires; ties go to the
    // earlier deadline, then to the clock that started first (the outer mode),
    // then to declaration order. None fires on a tick a telecommand already
    // switched the state.
    if (entered_state < 0 && time_reached(elapsed_s, work[2])) {
      const auto ns = static_cast<std::size_t>(obc.n_states);
      const auto n_after = static_cast<std::size_t>(obc.n_after_timers);
      const std::size_t after_base =
          OBC_WORK_BASE + static_cast<std::size_t>(obc.n_hold_timers);
      bool found = false;
      std::size_t best = 0;
      int best_prio = 0;
      double best_deadline = 0.0;
      double best_start = 0.0;
      for (std::size_t i = 0; i < n_after; ++i) {
        if (obc.after_target[i] < 0 ||
            obc.after_src_mask[i * ns + static_cast<std::size_t>(state)] == 0) {
          continue;
        }
        const double start_t = work[after_base + i];
        const double deadline = start_t + obc.after_duration[i];
        if (start_t < 0.0 || !time_reached(elapsed_s, deadline)) {
          continue;
        }
        const int prio = obc.after_priority[i];
        if (!found || prio > best_prio ||
            (prio == best_prio &&
             (!time_reached(deadline, best_deadline) ||
              (time_reached(best_deadline, deadline) && start_t < best_start)))) {
          found = true;
          best = i;
          best_prio = prio;
          best_deadline = deadline;
          best_start = start_t;
        }
      }
      if (found) {
        const int auto_target = obc.after_target[best];
        if (auto_target != state) {
          work[3] = 0.0;
        }
        const auto [st, cm, cg] =
            enter_state(auto_target, elapsed_s, obc, work, -1);
        state = st;
        // The transition that fired starts again even when its target lies
        // inside its own source set.
        if (obc.after_src_mask[best * ns + static_cast<std::size_t>(state)] !=
            0) {
          work[after_base + best] = elapsed_s;
          refresh_next_timed(state, obc, work);
        }
        entered_state = state;
        merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
      }
    }
  }

  // 3. Like other conditions, direct visibility cannot fire or report
  // missing inputs on entry. Step 4 still seeds HoldFor timers below.
  const int fov_start = obc.fov_trans_start[static_cast<std::size_t>(state)];
  const int fov_end = obc.fov_trans_end[static_cast<std::size_t>(state)];
  const bool check_fov = entered_state < 0 && fov_start < fov_end;
  if (check_fov && !y.segment<3>(7).allFinite()) {
    if (work[UNAVAILABLE_SLOT] == 0.0)
      work[UNAVAILABLE_SLOT] = static_cast<double>(obc.cond_trans_target.size() +
                                                   static_cast<std::size_t>(fov_start) + 1);
  } else if (check_fov) {
    const Eigen::Matrix3d rot = omni::frames::ecef_to_gcrf_matrix(epoch_jd, epoch_jd);
    const Eigen::Vector3d sat_ecef = rot.transpose() * y.segment<3>(7);
    for (int k = fov_start; k < fov_end; ++k) {
      const auto ku = static_cast<std::size_t>(k);
      const bool in_cone = visible(sat_ecef, obc.fov_ecef[ku], obc.fov_limit_rad[ku], COND_IN_FOV);
      const bool triggered = obc.fov_negate[ku] ? (!in_cone) : in_cone;
      if (triggered) {
        const int fov_target = obc.fov_target[ku];
        if (fov_target != state) {
          work[3] = 0.0;
        }
        const auto [st, cm, cg] = enter_state(fov_target, elapsed_s, obc, work,
                                              obc.fov_goal[ku]);
        state = st;
        entered_state = state;
        merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
        eval_entry_conditions(state, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace,
                              in_eclipse, rate_err, sun_x, sun_y, sun_z, est_valid, body_rate);
        return {state, cmd_mode, cmd_goal, entered_state, fired_tc_idx};
      }
    }
  }

  // 4. General boolean/threshold condition transitions. These are evaluated
  // even on the tick a state was entered so a HoldFor timer starts at entry;
  // the transition itself only fires when the state was not entered this tick.
  // A state entered here gets the same entry-tick evaluation.
  {
    const int c_start = obc.cond_trans_start[static_cast<std::size_t>(state)];
    const int c_end = obc.cond_trans_end[static_cast<std::size_t>(state)];
    for (int k = c_start; k < c_end; ++k) {
      const auto ku = static_cast<std::size_t>(k);
      const auto [decision, missing] =
          eval_cond_rpn(obc.cond_trans_op_start[ku], obc.cond_trans_op_end[ku], y, elapsed_s,
                        epoch_jd, obc, work, ace_rad, cov_trace, in_eclipse, rate_err, sun_x, sun_y,
                        sun_z, est_valid, body_rate, pending);
      if (missing && entered_state < 0 && work[UNAVAILABLE_SLOT] == 0.0)
        work[UNAVAILABLE_SLOT] = static_cast<double>(k + 1);
      if (decision == Decision::True) {
        if (entered_state < 0) {
          const int c_target = obc.cond_trans_target[ku];
          if (c_target != state) {
            work[3] = 0.0;
          }
          const auto [st, cm, cg] =
              enter_state(c_target, elapsed_s, obc, work, -1);
          state = st;
          restart_fired_timers(obc.cond_trans_op_start[ku],
                               obc.cond_trans_op_end[ku], state, elapsed_s, obc,
                               work);
          entered_state = state;
          merge_adcs_command(cmd_mode, cmd_goal, cm, cg);
          eval_entry_conditions(state, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace,
                                in_eclipse, rate_err, sun_x, sun_y, sun_z, est_valid, body_rate);
          return {state, cmd_mode, cmd_goal, entered_state, fired_tc_idx};
        }
      }
    }
  }

  return {state, cmd_mode, cmd_goal, entered_state, fired_tc_idx};
}

std::tuple<int, int, int> step_obc(const Eigen::Ref<const Eigen::VectorXd> &y,
                                   double elapsed_s, double epoch_jd,
                                   double dt_obc, const OBCRuntime &obc,
                                   std::vector<double> &work) {
  const auto [state, cmd_mode, cmd_goal, entered, tc_idx] =
      step_obc_core(y, elapsed_s, epoch_jd, dt_obc, obc, work);
  (void)entered;
  (void)tc_idx;
  return {state, cmd_mode, cmd_goal};
}

} // namespace omni::hardware::obc
