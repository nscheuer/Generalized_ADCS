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

// Count live operands in evaluation order. A flat And or Or reduces each
// pair immediately, whereas right-nested expressions retain earlier values.
void check_condition_stack(const std::vector<int> &ops, int start, int end) {
  int depth = 0;
  for (int i = start; i < end; ++i) {
    const int kind = ops[static_cast<std::size_t>(i)];
    if (kind == COND_AND || kind == COND_OR) {
      --depth;
    } else if (kind != COND_NOT && kind != COND_HOLD_FOR) {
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
  work[4] = elapsed_s;
  work[5] = elapsed_s;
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
  // ACE debounce timers restart when the top-level mode changes.
  if (obc.state_root[prev] != obc.state_root[tgt]) {
    for (std::size_t i = after_base + n_after; i < work.size(); ++i) {
      work[i] = -1.0;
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

  GoalTable local_table;
  GoalTable &gt = (goal_table != nullptr) ? *goal_table : local_table;

  const StateMachine &sm = *obc->state_machine;
  std::map<std::string, const Mode *> modes_by_name;
  for (const auto &m : sm.modes) {
    modes_by_name[m.name] = &m;
  }

  std::vector<std::string> leaf_names;
  std::vector<const Mode *> leaf_modes;
  std::vector<const Mode *> leaf_parents;
  std::vector<int> leaf_roots;
  for (std::size_t root_idx = 0; root_idx < sm.modes.size(); ++root_idx) {
    const auto &m = sm.modes[root_idx];
    if (!m.submodes.empty()) {
      for (const auto &sub : m.submodes) {
        leaf_names.push_back(m.name + "." + sub.name);
        leaf_modes.push_back(&sub);
        leaf_parents.push_back(&m);
        leaf_roots.push_back(static_cast<int>(root_idx));
      }
    } else {
      leaf_names.push_back(m.name);
      leaf_modes.push_back(&m);
      leaf_parents.push_back(nullptr);
      leaf_roots.push_back(static_cast<int>(root_idx));
    }
  }

  std::map<std::string, int> leaf_ids;
  for (std::size_t i = 0; i < leaf_names.size(); ++i) {
    leaf_ids[leaf_names[i]] = static_cast<int>(i);
  }
  const int n_states = static_cast<int>(leaf_names.size());
  const int initial_state = resolve_target(sm.initial, modes_by_name, leaf_ids);

  std::map<std::string, int> cmd_to_code;
  auto get_cmd_code = [&](const std::string &cmd) -> int {
    auto it = cmd_to_code.find(cmd);
    if (it != cmd_to_code.end()) {
      return it->second;
    }
    const int code = static_cast<int>(cmd_to_code.size());
    cmd_to_code[cmd] = code;
    return code;
  };

  OBCRuntime rt;
  rt.enabled = true;
  rt.rw_max_momentum = rw_max_momentum;
  rt.initial_state = initial_state;
  rt.n_states = n_states;
  rt.mode_names = leaf_names;

  const auto ns = static_cast<std::size_t>(n_states);
  // Timed transitions; the index is the work slot of the clock. Mode.duration
  // timers go last, so a Completion on the same mode wins a tie against that
  // mode's auto_target.
  struct AfterTimer {
    double duration;
    int target;
    int priority;
    std::vector<int> sources;
  };
  std::vector<AfterTimer> after_timers;
  std::vector<AfterTimer> mode_auto_timers;
  for (const auto &m : sm.modes) {
    if (!m.submodes.empty() && m.duration.has_value() &&
        m.auto_target.has_value()) {
      const std::string prefix = m.name + ".";
      std::vector<int> srcs;
      for (const auto &n : leaf_names) {
        if (n.rfind(prefix, 0) == 0) {
          srcs.push_back(leaf_ids.at(n));
        }
      }
      mode_auto_timers.push_back(AfterTimer{
          *m.duration, resolve_target(*m.auto_target, modes_by_name, leaf_ids),
          0, srcs});
    }
  }
  rt.state_adcs_mode.assign(ns, -1);
  rt.state_adcs_goal.assign(ns, -1);
  rt.state_sensor_mask.assign(ns, std::vector<std::int8_t>(sensor_names.size(), -1));
  rt.state_rw_mask.assign(ns, std::vector<std::int8_t>(rw_names.size(), -1));
  rt.state_mtq_mask.assign(ns, std::vector<std::int8_t>(mtq_names.size(), -1));
  rt.state_thruster_mask.assign(
      ns, std::vector<std::int8_t>(thruster_names.size(), -1));
  rt.state_root = leaf_roots;

  std::vector<std::string> non_rw_names = mtq_names;
  non_rw_names.insert(non_rw_names.end(), thruster_names.begin(),
                      thruster_names.end());
  std::vector<std::string> non_mtq_names = rw_names;
  non_mtq_names.insert(non_mtq_names.end(), thruster_names.begin(),
                       thruster_names.end());
  std::vector<std::string> non_thruster_names = rw_names;
  non_thruster_names.insert(non_thruster_names.end(), mtq_names.begin(),
                            mtq_names.end());

  for (int idx = 0; idx < n_states; ++idx) {
    const auto i = static_cast<std::size_t>(idx);
    const Mode *leaf = leaf_modes[i];
    const Mode *parent = leaf_parents[i];

    if (leaf->duration.has_value() && leaf->auto_target.has_value()) {
      std::string target_name = *leaf->auto_target;
      if (parent != nullptr && target_name.find('.') == std::string::npos &&
          leaf_ids.count(parent->name + "." + target_name) > 0) {
        target_name = parent->name + "." + target_name;
      }
      mode_auto_timers.push_back(AfterTimer{
          *leaf->duration, resolve_target(target_name, modes_by_name, leaf_ids),
          0, std::vector<int>{idx}});
    }

    std::optional<ADCSBinding> binding = leaf->bindings.adcs;
    if (!binding.has_value() && parent != nullptr) {
      binding = parent->bindings.adcs;
    }
    if (binding.has_value()) {
      if (const auto *mode_name = std::get_if<std::string>(&*binding)) {
        auto it = adcs_mode_to_id.find(*mode_name);
        if (it == adcs_mode_to_id.end()) {
          throw std::invalid_argument(
              "OBC binding references unknown ADCS mode: " + *mode_name);
        }
        rt.state_adcs_mode[i] = it->second;
      } else if (const auto *goal_ptr =
                     std::get_if<std::shared_ptr<omni::hardware::goals::Goal>>(
                         &*binding)) {
        rt.state_adcs_goal[i] = gt.register_goal(*goal_ptr);
      } else if (const auto *pair_val = std::get_if<
                     std::pair<std::string,
                               std::shared_ptr<omni::hardware::goals::Goal>>>(
                     &*binding)) {
        auto it = adcs_mode_to_id.find(pair_val->first);
        if (it == adcs_mode_to_id.end()) {
          throw std::invalid_argument(
              "OBC binding references unknown ADCS mode: " + pair_val->first);
        }
        rt.state_adcs_mode[i] = it->second;
        rt.state_adcs_goal[i] = gt.register_goal(pair_val->second);
      }
    }

    auto sensor_binding = leaf->bindings.sensors;
    if (!sensor_binding.has_value() && parent != nullptr) {
      sensor_binding = parent->bindings.sensors;
    }
    if (sensor_binding.has_value()) {
      rt.state_sensor_mask[i] = compile_mask(sensor_binding, sensor_names);
    }

    auto actuator_binding = leaf->bindings.actuators;
    if (!actuator_binding.has_value() && parent != nullptr) {
      actuator_binding = parent->bindings.actuators;
    }
    if (actuator_binding.has_value()) {
      rt.state_rw_mask[i] = compile_mask(
          actuator_binding, rw_names,
          {"*", "all", "actuators", "reaction_wheels", "ReactionWheel"},
          non_rw_names,
          {"magnetorquers", "Magnetorquer", "thrusters", "Thruster"},
          "reaction_wheel", {"magnetorquer", "thruster"});
      rt.state_mtq_mask[i] = compile_mask(
          actuator_binding, mtq_names,
          {"*", "all", "actuators", "magnetorquers", "Magnetorquer"},
          non_mtq_names,
          {"reaction_wheels", "ReactionWheel", "thrusters", "Thruster"},
          "magnetorquer", {"reaction_wheel", "thruster"});
      rt.state_thruster_mask[i] = compile_mask(
          actuator_binding, thruster_names,
          {"*", "all", "actuators", "thrusters", "Thruster"},
          non_thruster_names,
          {"reaction_wheels", "ReactionWheel", "magnetorquers", "Magnetorquer"},
          "thruster", {"reaction_wheel", "magnetorquer"});
    }
  }

  std::map<std::string, int> monitor_to_id;
  if (obc->fdir) {
    for (std::size_t i = 0; i < obc->fdir->monitors().size(); ++i) {
      monitor_to_id[obc->fdir->monitors()[i]->name()] = static_cast<int>(i);
    }
  }

  struct TCEntry {
    int priority;
    int code;
    int target;
    int goal;
    std::vector<std::int8_t> s_mask;
    std::vector<std::int8_t> rw_mask;
    std::vector<std::int8_t> mtq_mask;
    std::vector<std::int8_t> thruster_mask;
  };
  struct FOVEntry {
    int priority;
    Eigen::Vector3d ecef;
    double cos_limit;
    bool negate;
    int target;
    int goal;
  };
  struct FDIREntry {
    int priority;
    int mon_idx;
    int target;
  };
  struct CondEntry {
    int priority;
    int op_start;
    int op_end;
    int target;
  };

  std::vector<std::vector<TCEntry>> per_state_tc(ns);
  std::vector<std::vector<FOVEntry>> per_state_fov(ns);
  std::vector<std::vector<FDIREntry>> per_state_fdir(ns);
  std::vector<std::vector<CondEntry>> per_state_cond(ns);
  std::vector<std::vector<int>> hold_sources;
  std::vector<int> cond_sources;

  std::function<void(const Trigger *)> compile_cond = [&](const Trigger *trig) {
    if (const auto *a = dynamic_cast<const And *>(trig)) {
      const auto &ts = a->triggers();
      compile_cond(ts[0].get());
      for (std::size_t k = 1; k < ts.size(); ++k) {
        compile_cond(ts[k].get());
        rt.cond_op_kind.push_back(COND_AND);
        rt.cond_op_param.push_back(0.0);
        rt.cond_op_fov_idx.push_back(-1);
      }
    } else if (const auto *o = dynamic_cast<const Or *>(trig)) {
      const auto &ts = o->triggers();
      compile_cond(ts[0].get());
      for (std::size_t k = 1; k < ts.size(); ++k) {
        compile_cond(ts[k].get());
        rt.cond_op_kind.push_back(COND_OR);
        rt.cond_op_param.push_back(0.0);
        rt.cond_op_fov_idx.push_back(-1);
      }
    } else if (const auto *nt = dynamic_cast<const Not *>(trig)) {
      compile_cond(nt->trigger().get());
      rt.cond_op_kind.push_back(COND_NOT);
      rt.cond_op_param.push_back(0.0);
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *rb = dynamic_cast<const RateBelow *>(trig)) {
      rt.cond_op_kind.push_back(COND_RATE_BELOW);
      rt.cond_op_param.push_back(rb->threshold());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *ra = dynamic_cast<const RateAbove *>(trig)) {
      rt.cond_op_kind.push_back(COND_RATE_ABOVE);
      rt.cond_op_param.push_back(ra->threshold());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *ab = dynamic_cast<const ACEBelow *>(trig)) {
      rt.has_ace_cond = true;
      rt.cond_op_kind.push_back(COND_ACE_BELOW);
      rt.cond_op_param.push_back(ab->threshold());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *aa = dynamic_cast<const ACEAbove *>(trig)) {
      rt.has_ace_cond = true;
      rt.cond_op_kind.push_back(COND_ACE_ABOVE);
      rt.cond_op_param.push_back(aa->threshold());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *wa = dynamic_cast<const WheelAbove *>(trig)) {
      rt.cond_op_kind.push_back(COND_WHEEL_ABOVE);
      rt.cond_op_param.push_back(wa->threshold());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *wb = dynamic_cast<const WheelBelow *>(trig)) {
      rt.cond_op_kind.push_back(COND_WHEEL_BELOW);
      rt.cond_op_param.push_back(wb->threshold());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *ca = dynamic_cast<const CovarianceAbove *>(trig)) {
      rt.cond_op_kind.push_back(COND_COV_ABOVE);
      rt.cond_op_param.push_back(ca->threshold());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *cb = dynamic_cast<const CovarianceBelow *>(trig)) {
      rt.cond_op_kind.push_back(COND_COV_BELOW);
      rt.cond_op_param.push_back(cb->threshold());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *ec = dynamic_cast<const InEclipse *>(trig)) {
      rt.has_eclipse_cond = true;
      rt.cond_op_kind.push_back(COND_IN_ECLIPSE);
      rt.cond_op_param.push_back(0.0);
      rt.cond_op_fov_idx.push_back(-1);
      if (ec->negate()) {
        rt.cond_op_kind.push_back(COND_NOT);
        rt.cond_op_param.push_back(0.0);
        rt.cond_op_fov_idx.push_back(-1);
      }
    } else if (const auto *af = dynamic_cast<const After *>(trig)) {
      rt.cond_op_kind.push_back(COND_AFTER);
      rt.cond_op_param.push_back(af->duration());
      rt.cond_op_fov_idx.push_back(static_cast<int>(after_timers.size()));
      after_timers.push_back(AfterTimer{af->duration(), -1, 0, cond_sources});
    } else if (const auto *hf = dynamic_cast<const HoldFor *>(trig)) {
      compile_cond(hf->trigger().get());
      const int hold_idx = rt.n_hold_timers++;
      rt.cond_op_kind.push_back(COND_HOLD_FOR);
      rt.cond_op_param.push_back(hf->duration());
      rt.cond_op_fov_idx.push_back(hold_idx);
    } else if (const auto *mt = dynamic_cast<const MissionTimeAfter *>(trig)) {
      rt.cond_op_kind.push_back(COND_MISSION_TIME_AFTER);
      rt.cond_op_param.push_back(mt->time_s());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *fv = dynamic_cast<const InFOV *>(trig)) {
      auto coord = std::make_shared<omni::hardware::goals::CoordinateGoal>(
          fv->lat(), fv->lon(), fv->alt_km());
      const int fidx = static_cast<int>(rt.cond_fov_ecef.size());
      rt.cond_fov_ecef.push_back(coord->target_ecef_m());
      const double pi = std::acos(-1.0);
      rt.cond_fov_cos.push_back(std::cos(fv->max_off_nadir_deg() * pi / 180.0));
      rt.cond_fov_negate.push_back(fv->negate());
      rt.cond_op_kind.push_back(COND_IN_FOV);
      rt.cond_op_param.push_back(0.0);
      rt.cond_op_fov_idx.push_back(fidx);
    } else if (const auto *gs =
                   dynamic_cast<const GroundStationElevationAbove *>(trig)) {
      auto coord = std::make_shared<omni::hardware::goals::CoordinateGoal>(
          gs->lat(), gs->lon(), gs->alt_km());
      const int gs_idx = static_cast<int>(rt.cond_fov_ecef.size());
      rt.cond_fov_ecef.push_back(coord->target_ecef_m());
      const double pi = std::acos(-1.0);
      rt.cond_fov_cos.push_back(std::sin(gs->min_el_deg() * pi / 180.0));
      rt.cond_fov_negate.push_back(gs->negate());
      rt.cond_op_kind.push_back(COND_GS_ELEV_ABOVE);
      rt.cond_op_param.push_back(0.0);
      rt.cond_op_fov_idx.push_back(gs_idx);
    } else if (const auto *sb = dynamic_cast<const SunAngleBelow *>(trig)) {
      rt.has_sun_cond = true;
      Eigen::Vector3d b(sb->boresight()[0], sb->boresight()[1],
                        sb->boresight()[2]);
      b.normalize();
      const int sidx = static_cast<int>(rt.cond_sun_boresights.size());
      rt.cond_sun_boresights.push_back(b);
      const double pi = std::acos(-1.0);
      rt.cond_sun_cos.push_back(std::cos(sb->max_deg() * pi / 180.0));
      rt.cond_op_kind.push_back(COND_SUN_ANGLE_BELOW);
      rt.cond_op_param.push_back(0.0);
      rt.cond_op_fov_idx.push_back(sidx);
    } else if (const auto *sa = dynamic_cast<const SunAngleAbove *>(trig)) {
      rt.has_sun_cond = true;
      Eigen::Vector3d b(sa->boresight()[0], sa->boresight()[1],
                        sa->boresight()[2]);
      b.normalize();
      const int sidx = static_cast<int>(rt.cond_sun_boresights.size());
      rt.cond_sun_boresights.push_back(b);
      const double pi = std::acos(-1.0);
      rt.cond_sun_cos.push_back(std::cos(sa->min_deg() * pi / 180.0));
      rt.cond_op_kind.push_back(COND_SUN_ANGLE_ABOVE);
      rt.cond_op_param.push_back(0.0);
      rt.cond_op_fov_idx.push_back(sidx);
    } else if (const auto *alb = dynamic_cast<const AltitudeBelow *>(trig)) {
      rt.cond_op_kind.push_back(COND_ALT_BELOW);
      rt.cond_op_param.push_back(alb->alt_m());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *ala = dynamic_cast<const AltitudeAbove *>(trig)) {
      rt.cond_op_kind.push_back(COND_ALT_ABOVE);
      rt.cond_op_param.push_back(ala->alt_m());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *wsb =
                   dynamic_cast<const WheelSaturationBelow *>(trig)) {
      rt.cond_op_kind.push_back(COND_WHEEL_SAT_BELOW);
      rt.cond_op_param.push_back(wsb->fraction());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *wsa =
                   dynamic_cast<const WheelSaturationAbove *>(trig)) {
      rt.cond_op_kind.push_back(COND_WHEEL_SAT_ABOVE);
      rt.cond_op_param.push_back(wsa->fraction());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *reb = dynamic_cast<const RateErrorBelow *>(trig)) {
      rt.has_rate_err_cond = true;
      rt.cond_op_kind.push_back(COND_RATE_ERR_BELOW);
      rt.cond_op_param.push_back(reb->threshold());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *rea = dynamic_cast<const RateErrorAbove *>(trig)) {
      rt.has_rate_err_cond = true;
      rt.cond_op_kind.push_back(COND_RATE_ERR_ABOVE);
      rt.cond_op_param.push_back(rea->threshold());
      rt.cond_op_fov_idx.push_back(-1);
    } else if (const auto *ev = dynamic_cast<const EstimatorValid *>(trig)) {
      rt.cond_op_kind.push_back(COND_EST_VALID);
      rt.cond_op_param.push_back(0.0);
      rt.cond_op_fov_idx.push_back(-1);
      if (ev->negate()) {
        rt.cond_op_kind.push_back(COND_NOT);
        rt.cond_op_param.push_back(0.0);
        rt.cond_op_fov_idx.push_back(-1);
      }
    } else {
      throw std::invalid_argument("unsupported condition trigger");
    }
  };

  for (const auto &tr : sm.transitions) {
    const auto sources =
        resolve_sources(tr.source, modes_by_name, leaf_names, leaf_ids);
    const int target_id = resolve_target(tr.target, modes_by_name, leaf_ids);

    if (const auto *tc = dynamic_cast<const Telecommand *>(tr.trigger.get())) {
      const int code = get_cmd_code(tc->command());
      const int g_idx = tc->goal() ? gt.register_goal(tc->goal()) : -1;
      const auto s_m = compile_mask(tc->sensors(), sensor_names);
      const auto rw_m = compile_mask(
          tc->actuators(), rw_names,
          {"*", "all", "actuators", "reaction_wheels", "ReactionWheel"},
          non_rw_names,
          {"magnetorquers", "Magnetorquer", "thrusters", "Thruster"},
          "reaction_wheel", {"magnetorquer", "thruster"});
      const auto mtq_m = compile_mask(
          tc->actuators(), mtq_names,
          {"*", "all", "actuators", "magnetorquers", "Magnetorquer"},
          non_mtq_names,
          {"reaction_wheels", "ReactionWheel", "thrusters", "Thruster"},
          "magnetorquer", {"reaction_wheel", "thruster"});
      const auto thr_m = compile_mask(
          tc->actuators(), thruster_names,
          {"*", "all", "actuators", "thrusters", "Thruster"},
          non_thruster_names,
          {"reaction_wheels", "ReactionWheel", "magnetorquers", "Magnetorquer"},
          "thruster", {"reaction_wheel", "magnetorquer"});
      for (int src : sources) {
        per_state_tc[static_cast<std::size_t>(src)].push_back(TCEntry{
            tr.priority, code, target_id, g_idx, s_m, rw_m, mtq_m, thr_m});
      }
    } else if (const auto *fov = dynamic_cast<const InFOV *>(tr.trigger.get())) {
      auto coord = std::make_shared<omni::hardware::goals::CoordinateGoal>(
          fov->lat(), fov->lon(), fov->alt_km());
      const double pi = std::acos(-1.0);
      const double cos_limit = std::cos(fov->max_off_nadir_deg() * pi / 180.0);
      int g_idx = -1;
      if (fov->goal()) {
        g_idx = gt.register_goal(fov->goal());
      } else if (!fov->negate()) {
        g_idx = gt.register_goal(coord);
      }
      for (int src : sources) {
        per_state_fov[static_cast<std::size_t>(src)].push_back(
            FOVEntry{tr.priority, coord->target_ecef_m(), cos_limit,
                     fov->negate(), target_id, g_idx});
      }
    } else if (dynamic_cast<const Completion *>(tr.trigger.get()) != nullptr) {
      auto named = modes_by_name.find(tr.source);
      if (named != modes_by_name.end() && !named->second->submodes.empty() &&
          named->second->duration.has_value()) {
        // The parent's own duration, counted from the entry of the parent.
        after_timers.push_back(AfterTimer{*named->second->duration, target_id,
                                          tr.priority, sources});
      } else {
        // One clock per source leaf, each with that leaf's duration.
        for (int src : sources) {
          const auto s = static_cast<std::size_t>(src);
          if (!leaf_modes[s]->duration.has_value()) {
            throw std::invalid_argument(
                completion_error(tr.source, tr.target, leaf_names[s]));
          }
          after_timers.push_back(AfterTimer{*leaf_modes[s]->duration, target_id,
                                            tr.priority,
                                            std::vector<int>{src}});
        }
      }
    } else if (const auto *after =
                   dynamic_cast<const After *>(tr.trigger.get())) {
      after_timers.push_back(
          AfterTimer{after->duration(), target_id, tr.priority, sources});
    } else if (const auto *fdir_tr =
                   dynamic_cast<const FDIRTriggered *>(tr.trigger.get())) {
      int mon_idx = -1;
      if (fdir_tr->monitor().has_value()) {
        auto mit = monitor_to_id.find(*fdir_tr->monitor());
        if (mit == monitor_to_id.end()) {
          throw std::invalid_argument(
              "FDIRTriggered references unknown monitor: " +
              *fdir_tr->monitor());
        }
        mon_idx = mit->second;
      }
      for (int src : sources) {
        per_state_fdir[static_cast<std::size_t>(src)].push_back(
            FDIREntry{tr.priority, mon_idx, target_id});
      }
    } else if (tr.trigger != nullptr) {
      const int op_start = static_cast<int>(rt.cond_op_kind.size());
      const int hold_start = rt.n_hold_timers;
      cond_sources = sources;
      compile_cond(tr.trigger.get());
      const int op_end = static_cast<int>(rt.cond_op_kind.size());
      check_condition_stack(rt.cond_op_kind, op_start, op_end);
      for (int h = hold_start; h < rt.n_hold_timers; ++h) {
        hold_sources.push_back(sources);
      }
      for (int src : sources) {
        per_state_cond[static_cast<std::size_t>(src)].push_back(
            CondEntry{tr.priority, op_start, op_end, target_id});
      }
    }
  }

  rt.tc_trans_start.resize(ns);
  rt.tc_trans_end.resize(ns);
  int cursor = 0;
  for (std::size_t s = 0; s < ns; ++s) {
    rt.tc_trans_start[s] = cursor;
    std::stable_sort(per_state_tc[s].begin(), per_state_tc[s].end(),
                     [](const TCEntry &a, const TCEntry &b) {
                       return a.priority > b.priority;
                     });
    for (const auto &e : per_state_tc[s]) {
      rt.tc_trans_code.push_back(e.code);
      rt.tc_trans_target.push_back(e.target);
      rt.tc_trans_goal.push_back(e.goal);
      rt.tc_trans_sensor_mask.push_back(e.s_mask);
      rt.tc_trans_rw_mask.push_back(e.rw_mask);
      rt.tc_trans_mtq_mask.push_back(e.mtq_mask);
      rt.tc_trans_thruster_mask.push_back(e.thruster_mask);
      ++cursor;
    }
    rt.tc_trans_end[s] = cursor;
  }

  rt.fov_trans_start.resize(ns);
  rt.fov_trans_end.resize(ns);
  cursor = 0;
  for (std::size_t s = 0; s < ns; ++s) {
    rt.fov_trans_start[s] = cursor;
    std::stable_sort(per_state_fov[s].begin(), per_state_fov[s].end(),
                     [](const FOVEntry &a, const FOVEntry &b) {
                       return a.priority > b.priority;
                     });
    for (const auto &e : per_state_fov[s]) {
      rt.fov_ecef.push_back(e.ecef);
      rt.fov_cos_limit.push_back(e.cos_limit);
      rt.fov_negate.push_back(e.negate);
      rt.fov_target.push_back(e.target);
      rt.fov_goal.push_back(e.goal);
      ++cursor;
    }
    rt.fov_trans_end[s] = cursor;
  }

  rt.fdir_trans_start.resize(ns);
  rt.fdir_trans_end.resize(ns);
  cursor = 0;
  for (std::size_t s = 0; s < ns; ++s) {
    rt.fdir_trans_start[s] = cursor;
    std::stable_sort(per_state_fdir[s].begin(), per_state_fdir[s].end(),
                     [](const FDIREntry &a, const FDIREntry &b) {
                       return a.priority > b.priority;
                     });
    for (const auto &e : per_state_fdir[s]) {
      rt.fdir_trans_monitor.push_back(e.mon_idx);
      rt.fdir_trans_target.push_back(e.target);
      ++cursor;
    }
    rt.fdir_trans_end[s] = cursor;
  }

  rt.cond_trans_start.resize(ns);
  rt.cond_trans_end.resize(ns);
  cursor = 0;
  for (std::size_t s = 0; s < ns; ++s) {
    rt.cond_trans_start[s] = cursor;
    std::stable_sort(per_state_cond[s].begin(), per_state_cond[s].end(),
                     [](const CondEntry &a, const CondEntry &b) {
                       return a.priority > b.priority;
                     });
    for (const auto &e : per_state_cond[s]) {
      rt.cond_trans_op_start.push_back(e.op_start);
      rt.cond_trans_op_end.push_back(e.op_end);
      rt.cond_trans_target.push_back(e.target);
      ++cursor;
    }
    rt.cond_trans_end[s] = cursor;
  }

  std::vector<TimelineEntry> combined = sm.timeline;
  combined.insert(combined.end(), obc->timeline.begin(), obc->timeline.end());
  std::stable_sort(combined.begin(), combined.end(),
                   [](const TimelineEntry &a, const TimelineEntry &b) {
                     return std::get<0>(a) < std::get<0>(b);
                   });
  for (const auto &entry : combined) {
    rt.tc_times.push_back(std::get<0>(entry));
    rt.tc_codes.push_back(get_cmd_code(std::get<1>(entry)));
    const auto &g = std::get<2>(entry);
    rt.tc_goals.push_back(g ? gt.register_goal(g) : -1);
  }
  rt.tc_times.push_back(std::numeric_limits<double>::infinity());
  rt.tc_codes.push_back(-1);
  rt.tc_goals.push_back(-1);

  if (obc->fdir && !obc->fdir->monitors().empty()) {
    rt.fdir_enabled = true;
    rt.fdir_safe_state =
        resolve_target(obc->fdir->safe_mode(), modes_by_name, leaf_ids);
    const std::size_t n_mon = obc->fdir->monitors().size();
    rt.fdir_monitor_durations.assign(n_mon, 0.0);
    rt.fdir_monitor_ace_slot.assign(n_mon, -1);
    rt.fdir_monitor_scope.assign(n_mon, std::vector<bool>(leaf_names.size(), true));
    const std::size_t ace_timer_base =
        OBC_WORK_BASE + static_cast<std::size_t>(rt.n_hold_timers) +
        after_timers.size() + mode_auto_timers.size();
    std::size_t n_ace_timers = 0;
    std::size_t mon_idx = 0;
    for (const auto &mon : obc->fdir->monitors()) {
      int mkind = 0;
      double mthresh = 0.0;
      std::optional<std::string> tm;
      if (const auto *arm = dynamic_cast<const AngularRateMonitor *>(mon.get())) {
        mkind = FDIR_ANGULAR_RATE;
        mthresh = arm->max_rate();
        tm = arm->target_mode();
      } else if (const auto *wsm =
                     dynamic_cast<const WheelSaturationMonitor *>(mon.get())) {
        mkind = FDIR_WHEEL_SAT;
        mthresh = wsm->max_fraction();
        tm = wsm->target_mode();
      } else if (const auto *acm = dynamic_cast<const ACEMonitor *>(mon.get())) {
        rt.has_ace_cond = true;
        mkind = FDIR_ACE;
        mthresh = acm->max_ace();
        tm = acm->target_mode();
        rt.fdir_monitor_durations[mon_idx] = acm->duration();
        if (acm->duration() > 0.0) {
          rt.fdir_monitor_ace_slot[mon_idx] =
              static_cast<int>(ace_timer_base + n_ace_timers);
          ++n_ace_timers;
        }
        if (acm->modes().has_value()) {
          const auto &allowed = *acm->modes();
          for (std::size_t idx = 0; idx < leaf_names.size(); ++idx) {
            const std::string root_name =
                sm.modes[static_cast<std::size_t>(leaf_roots[idx])].name;
            bool in_scope = false;
            for (const auto &a : allowed) {
              if (a == leaf_names[idx] || a == leaf_modes[idx]->name ||
                  a == root_name) {
                in_scope = true;
                break;
              }
            }
            rt.fdir_monitor_scope[mon_idx][idx] = in_scope;
          }
        }
      } else if (const auto *cvm =
                     dynamic_cast<const CovarianceMonitor *>(mon.get())) {
        mkind = FDIR_COV;
        mthresh = cvm->max_trace();
        tm = cvm->target_mode();
      } else {
        throw std::invalid_argument("unsupported FDIR monitor");
      }
      rt.fdir_monitor_kinds.push_back(mkind);
      rt.fdir_monitor_thresholds.push_back(mthresh);
      rt.fdir_monitor_targets.push_back(
          tm.has_value() ? resolve_target(*tm, modes_by_name, leaf_ids)
                         : rt.fdir_safe_state);
      ++mon_idx;
    }
  }

  rt.hold_src_mask.assign(hold_sources.size() * ns, 0);
  for (std::size_t h = 0; h < hold_sources.size(); ++h) {
    for (int src : hold_sources[h]) {
      rt.hold_src_mask[h * ns + static_cast<std::size_t>(src)] = 1;
    }
  }

  after_timers.insert(after_timers.end(), mode_auto_timers.begin(),
                      mode_auto_timers.end());
  rt.n_after_timers = static_cast<int>(after_timers.size());
  rt.after_src_mask.assign(after_timers.size() * ns, 0);
  for (std::size_t a = 0; a < after_timers.size(); ++a) {
    for (int src : after_timers[a].sources) {
      rt.after_src_mask[a * ns + static_cast<std::size_t>(src)] = 1;
    }
    rt.after_duration.push_back(after_timers[a].duration);
    rt.after_target.push_back(after_timers[a].target);
    rt.after_priority.push_back(after_timers[a].priority);
  }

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
  // Layout: [state, tc_idx, next_timed_t, fdir_latched, next_fov_t, enter_t,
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
  work[4] = 0.0;
  work[5] = 0.0;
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

static bool eval_cond_rpn(int op_start, int op_end,
                          const Eigen::Ref<const Eigen::VectorXd> &y,
                          double elapsed_s, double epoch_jd,
                          const OBCRuntime &obc, std::vector<double> &work,
                          double ace_rad, double cov_trace,
                          bool in_eclipse, double rate_err, double sun_x,
                          double sun_y, double sun_z, bool est_valid) {
  bool stack[kConditionStackSize] = {};
  int sp = 0;
  const double body_rate = rate_norm(y[4], y[5], y[6]);
  double w_sq = 0.0;
  for (Eigen::Index j = 13; j < y.size(); ++j) {
    w_sq += y[j] * y[j];
  }
  const double wheel_norm = std::sqrt(w_sq);
  double max_sat = 0.0;
  bool has_sat = (y.size() > 13) && (!obc.rw_max_momentum.empty());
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
  const double alt_m = r_norm - R_EARTH_M;
  for (int op_i = op_start; op_i < op_end; ++op_i) {
    const auto idx = static_cast<std::size_t>(op_i);
    const int kind = obc.cond_op_kind[idx];
    const double param = obc.cond_op_param[idx];
    switch (kind) {
    case COND_AND:
      --sp;
      stack[sp - 1] = stack[sp - 1] && stack[sp];
      break;
    case COND_OR:
      --sp;
      stack[sp - 1] = stack[sp - 1] || stack[sp];
      break;
    case COND_NOT:
      stack[sp - 1] = !stack[sp - 1];
      break;
    case COND_RATE_BELOW:
      stack[sp++] = body_rate < param;
      break;
    case COND_RATE_ABOVE:
      stack[sp++] = body_rate > param;
      break;
    case COND_ACE_BELOW:
      stack[sp++] = std::isfinite(ace_rad) && (ace_rad < param);
      break;
    case COND_ACE_ABOVE:
      stack[sp++] = std::isfinite(ace_rad) && (ace_rad > param);
      break;
    case COND_WHEEL_ABOVE:
      stack[sp++] = (y.size() > 13) && (wheel_norm > param);
      break;
    case COND_WHEEL_BELOW:
      stack[sp++] = (y.size() > 13) && (wheel_norm < param);
      break;
    // NaN means unavailable. A positive overflow exceeds every finite threshold.
    case COND_COV_ABOVE:
      stack[sp++] = cov_trace > param;
      break;
    case COND_COV_BELOW:
      stack[sp++] = 0.0 <= cov_trace && cov_trace < param;
      break;
    case COND_IN_ECLIPSE:
      stack[sp++] = in_eclipse;
      break;
    case COND_AFTER: {
      // The clock of this transition, started when its source set was entered.
      const double start_t =
          work[OBC_WORK_BASE + static_cast<std::size_t>(obc.n_hold_timers) +
               static_cast<std::size_t>(obc.cond_op_fov_idx[idx])];
      stack[sp++] = start_t >= 0.0 && time_reached(elapsed_s, start_t + param);
      break;
    }
    case COND_HOLD_FOR: {
      const std::size_t slot =
          OBC_WORK_BASE + static_cast<std::size_t>(obc.cond_op_fov_idx[idx]);
      if (stack[sp - 1]) {
        if (work[slot] < 0.0) {
          work[slot] = elapsed_s;
        }
        stack[sp - 1] = time_reached(elapsed_s, work[slot] + param);
      } else {
        work[slot] = -1.0;
        stack[sp - 1] = false;
      }
      break;
    }
    case COND_MISSION_TIME_AFTER:
      stack[sp++] = time_reached(elapsed_s, param);
      break;
    case COND_IN_FOV: {
      const auto fidx = static_cast<std::size_t>(obc.cond_op_fov_idx[idx]);
      const Eigen::Vector3d &t_ecef = obc.cond_fov_ecef[fidx];
      const Eigen::Matrix3d rot =
          omni::frames::ecef_to_gcrf_matrix(epoch_jd, epoch_jd);
      const Eigen::Vector3d t_eci = rot * t_ecef;
      const Eigen::Vector3d rel = t_eci - r_sat;
      const double dist = rel.norm();
      const double rt_sq = t_ecef.squaredNorm();
      const double r_horizon = std::sqrt(std::max(0.0, r_norm * r_norm - rt_sq));
      bool in_cone = false;
      if (dist <= r_horizon) {
        const double cos_off = -rel.dot(r_sat) / (dist * r_norm);
        in_cone = cos_off >= obc.cond_fov_cos[fidx];
      }
      stack[sp++] = obc.cond_fov_negate[fidx] ? (!in_cone) : in_cone;
      break;
    }
    case COND_GS_ELEV_ABOVE: {
      const auto gs_idx = static_cast<std::size_t>(obc.cond_op_fov_idx[idx]);
      const Eigen::Vector3d &gs_ecef = obc.cond_fov_ecef[gs_idx];
      const Eigen::Matrix3d rot =
          omni::frames::ecef_to_gcrf_matrix(epoch_jd, epoch_jd);
      const Eigen::Vector3d gs_eci = rot * gs_ecef;
      const Eigen::Vector3d rel = r_sat - gs_eci;
      const double dist = rel.norm();
      const double gs_norm = gs_eci.norm();
      bool in_el = false;
      if (dist > 0.0 && gs_norm > 0.0) {
        const double sin_el = rel.dot(gs_eci) / (dist * gs_norm);
        in_el = sin_el >= obc.cond_fov_cos[gs_idx];
      }
      stack[sp++] = obc.cond_fov_negate[gs_idx] ? (!in_el) : in_el;
      break;
    }
    case COND_SUN_ANGLE_BELOW:
    case COND_SUN_ANGLE_ABOVE: {
      bool ok = false;
      if (std::isfinite(sun_x) && std::isfinite(sun_y) &&
          std::isfinite(sun_z)) {
        const Eigen::Vector3d sun_rel(sun_x - r_sat[0], sun_y - r_sat[1],
                                      sun_z - r_sat[2]);
        const double s_norm = sun_rel.norm();
        if (s_norm > 0.0) {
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
          ok = (kind == COND_SUN_ANGLE_BELOW)
                   ? (cos_ang > obc.cond_sun_cos[sidx])
                   : (cos_ang < obc.cond_sun_cos[sidx]);
        }
      }
      stack[sp++] = ok;
      break;
    }
    case COND_ALT_BELOW:
      stack[sp++] = alt_m < param;
      break;
    case COND_ALT_ABOVE:
      stack[sp++] = alt_m > param;
      break;
    case COND_WHEEL_SAT_BELOW:
      stack[sp++] = has_sat && (max_sat < param);
      break;
    case COND_WHEEL_SAT_ABOVE:
      stack[sp++] = has_sat && (max_sat > param);
      break;
    case COND_RATE_ERR_BELOW:
      stack[sp++] = 0.0 <= rate_err && rate_err < param;
      break;
    case COND_RATE_ERR_ABOVE:
      stack[sp++] = rate_err > param;
      break;
    case COND_EST_VALID:
      stack[sp++] = est_valid;
      break;
    default:
      break;
    }
  }
  return sp > 0 ? stack[0] : false;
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
                                  double sun_z, bool est_valid) {
  const auto s = static_cast<std::size_t>(state);
  for (int k = obc.cond_trans_start[s]; k < obc.cond_trans_end[s]; ++k) {
    const auto ku = static_cast<std::size_t>(k);
    (void)eval_cond_rpn(obc.cond_trans_op_start[ku], obc.cond_trans_op_end[ku],
                        y, elapsed_s, epoch_jd, obc, work, ace_rad,
                        cov_trace, in_eclipse, rate_err, sun_x, sun_y, sun_z,
                        est_valid);
  }
}

std::tuple<int, int, int, int, int>
step_obc_core(const Eigen::Ref<const Eigen::VectorXd> &y, double elapsed_s,
              double epoch_jd, double dt_obc, const OBCRuntime &obc,
              std::vector<double> &work, double ace_rad, double cov_trace,
              bool in_eclipse, double rate_err, double sun_x, double sun_y,
              double sun_z, bool est_valid) {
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
      if (mkind == FDIR_ANGULAR_RATE) {
        tripped = rate_norm(y[4], y[5], y[6]) > limit;
      } else if (mkind == FDIR_WHEEL_SAT) {
        if (y.size() > 13 && !obc.rw_max_momentum.empty()) {
          const std::size_t n_check = std::min(
              static_cast<std::size_t>(y.size() - 13), obc.rw_max_momentum.size());
          for (std::size_t j = 0; j < n_check; ++j) {
            const double h_max = obc.rw_max_momentum[j];
            if (h_max > 0.0 &&
                std::abs(y[13 + static_cast<Eigen::Index>(j)]) / h_max > limit) {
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
          const bool above = std::isfinite(ace_rad) && (ace_rad > limit);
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
        tripped = cov_trace > limit;
      }
      if (tripped) {
          work[3] = 1.0;
          int fdir_target = obc.fdir_monitor_targets[i];
          const int f_start =
              obc.fdir_trans_start[static_cast<std::size_t>(state)];
          const int f_end =
              obc.fdir_trans_end[static_cast<std::size_t>(state)];
          for (int k = f_start; k < f_end; ++k) {
            const int mon_filter =
                obc.fdir_trans_monitor[static_cast<std::size_t>(k)];
            if (mon_filter < 0 || mon_filter == static_cast<int>(i)) {
              fdir_target = obc.fdir_trans_target[static_cast<std::size_t>(k)];
              break;
            }
          }
          const auto [st, cm, cg] =
              enter_state(fdir_target, elapsed_s, obc, work, -1);
          eval_entry_conditions(st, y, elapsed_s, epoch_jd, obc, work, ace_rad,
                                cov_trace, in_eclipse, rate_err, sun_x, sun_y,
                                sun_z, est_valid);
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

  // 3. Active-state orbital/nadir swath (InFOV) check with spatial skip timer.
  const int fov_start = obc.fov_trans_start[static_cast<std::size_t>(state)];
  const int fov_end = obc.fov_trans_end[static_cast<std::size_t>(state)];
  if (fov_start < fov_end && time_reached(elapsed_s, work[4])) {
    const Eigen::Vector3d r_sat = y.segment<3>(7);
    const Eigen::Vector3d v_sat = y.segment<3>(10);
    const double r_norm = r_sat.norm();
    const double v_norm = v_sat.norm();
    const Eigen::Matrix3d rot =
        omni::frames::ecef_to_gcrf_matrix(epoch_jd, epoch_jd);
    double min_skip = std::numeric_limits<double>::infinity();

    for (int k = fov_start; k < fov_end; ++k) {
      const auto ku = static_cast<std::size_t>(k);
      const Eigen::Vector3d &t_ecef = obc.fov_ecef[ku];
      const Eigen::Vector3d t_eci = rot * t_ecef;
      const Eigen::Vector3d rel = t_eci - r_sat;
      const double dist = rel.norm();
      const double rt_sq = t_ecef.squaredNorm();
      const double r_horizon = std::sqrt(std::max(0.0, r_norm * r_norm - rt_sq));

      bool in_cone = false;
      if (dist > r_horizon) {
        in_cone = false;
        const double v_max = v_norm + OMEGA_EARTH * std::sqrt(rt_sq);
        const double dt_skip = (dist - r_horizon) / std::max(1.0, v_max);
        if (0.9 * dt_skip < min_skip) {
          min_skip = 0.9 * dt_skip;
        }
      } else {
        const double cos_off_nadir = -rel.dot(r_sat) / (dist * r_norm);
        in_cone = cos_off_nadir >= obc.fov_cos_limit[ku];
        min_skip = 0.0;
      }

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
        eval_entry_conditions(state, y, elapsed_s, epoch_jd, obc, work,
                              ace_rad, cov_trace, in_eclipse, rate_err, sun_x,
                              sun_y, sun_z, est_valid);
        return {state, cmd_mode, cmd_goal, entered_state, fired_tc_idx};
      }
    }

    if (min_skip > dt_obc && std::isfinite(min_skip)) {
      work[4] = elapsed_s + min_skip;
    } else {
      work[4] = elapsed_s + dt_obc;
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
      if (eval_cond_rpn(obc.cond_trans_op_start[ku], obc.cond_trans_op_end[ku],
                        y, elapsed_s, epoch_jd, obc, work, ace_rad,
                        cov_trace, in_eclipse, rate_err, sun_x, sun_y, sun_z,
                        est_valid)) {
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
          eval_entry_conditions(state, y, elapsed_s, epoch_jd, obc, work,
                                ace_rad, cov_trace, in_eclipse, rate_err, sun_x,
                                sun_y, sun_z, est_valid);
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
