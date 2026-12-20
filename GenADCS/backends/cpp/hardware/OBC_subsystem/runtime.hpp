#ifndef ADCS_OMNI_HARDWARE_OBC_SUBSYSTEM_RUNTIME_HPP
#define ADCS_OMNI_HARDWARE_OBC_SUBSYSTEM_RUNTIME_HPP

#include "condition_codes.hpp"
#include "helpers/math/frames/conversions.hpp"
#include "obc_subsystem.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace omni::hardware::obc {

inline constexpr double OMEGA_EARTH = omni::frames::kEarthRotationRateRadPerS;
// UNAVAILABLE_SLOT holds the signed, one-based index of the first unresolved
// decision on this tick. Monitors are negative. Conditions then direct InFOV
// transitions are positive. The work slots come from condition_codes.hpp.

class GoalTable {
public:
  GoalTable();
  int register_goal(const std::shared_ptr<omni::hardware::goals::Goal> &goal);

  std::vector<std::shared_ptr<omni::hardware::goals::Goal>> objects;
  std::vector<std::string> names;
};

// Optional input and acknowledgement hooks for a paused simulation. The
// integration stages never carry or call these hooks.
struct CommandSession {
  using Arrival = std::tuple<double, int, int>; // time, command code, sequence
  using Update = std::pair<double, std::vector<Arrival>>;
  std::function<Update(double, const Eigen::VectorXd &, int)> pause;
  std::function<void(int, double, bool)> handled;
  double next_pause_s = 0.0;
  std::vector<int> sequences; // parallel to tc_times, -1 for preset arrivals
};

struct PlaceECEF {
  Eigen::Vector3d position_m;
  Eigen::Vector3d up;
};

struct OBCRuntime {
  bool enabled = false;
  int initial_state = 0;
  int n_states = 0;

  // CSR-indexed telecommand transitions per state:
  std::vector<int> tc_trans_start;
  std::vector<int> tc_trans_end;
  std::vector<int> tc_trans_code;
  std::vector<int> tc_trans_target;
  std::vector<int> tc_trans_goal;

  // CSR-indexed orbital/nadir swath (InFOV) transitions per state:
  std::vector<int> fov_trans_start;
  std::vector<int> fov_trans_end;
  std::vector<PlaceECEF> fov_ecef;
  std::vector<double> fov_limit_rad;
  std::vector<bool> fov_negate;
  std::vector<int> fov_target;
  std::vector<int> fov_goal;

  // Timed transitions, one clock each: a top-level After, a Completion, a
  // Mode.duration with auto_target, or an After inside a condition (target -1,
  // only its clock is used). after_src_mask[i * n_states + s] != 0 when timer
  // i belongs to a transition (or mode) whose source set contains leaf state
  // s. A clock starts when its source set is entered and keeps running while
  // the old and the new state are both in the set (a parent-level timer across
  // a submode switch), the rule of the HoldFor timers below.
  int n_after_timers = 0;
  std::vector<std::uint8_t> after_src_mask;
  std::vector<double> after_duration;
  std::vector<int> after_target;
  std::vector<int> after_priority;

  // ADCS bindings per OBC state (-1 means no override):
  std::vector<int> state_adcs_mode;
  std::vector<int> state_adcs_goal;

  // Hardware enable/disable masks per OBC state (-1 unchanged, 0 off, 1 on):
  std::vector<std::vector<std::int8_t>> state_sensor_mask;
  std::vector<std::vector<std::int8_t>> state_rw_mask;
  std::vector<std::vector<std::int8_t>> state_mtq_mask;
  std::vector<std::vector<std::int8_t>> state_thruster_mask;
  // Top-level mode index per OBC state.
  std::vector<int> state_root;
  std::vector<std::vector<std::int8_t>> tc_trans_sensor_mask;
  std::vector<std::vector<std::int8_t>> tc_trans_rw_mask;
  std::vector<std::vector<std::int8_t>> tc_trans_mtq_mask;
  std::vector<std::vector<std::int8_t>> tc_trans_thruster_mask;

  // Sorted telecommand timeline (terminated by inf / -1):
  std::vector<double> tc_times;
  std::vector<int> tc_codes;
  std::vector<int> tc_goals;
  std::optional<CommandSession> session;
  void pause_for_commands(double elapsed_s, const Eigen::VectorXd &y,
                          const std::vector<double> &work);

  // FDIR configuration:
  bool fdir_enabled = false;
  bool inhibit_adcs_timeline = false;
  int fdir_safe_state = 0;
  std::vector<int> fdir_monitor_kinds;
  std::vector<double> fdir_monitor_thresholds;
  std::vector<int> fdir_monitor_targets;
  // Per-monitor ACE debounce (seconds, 0 = trip immediately) and the work slot
  // holding "above threshold since" (-1 when no debounce timer is needed):
  std::vector<double> fdir_monitor_durations;
  std::vector<int> fdir_monitor_ace_slot;
  // Per (monitor, state) scope: true while the monitor is evaluated in that state:
  std::vector<std::vector<bool>> fdir_monitor_scope;

  // CSR-indexed FDIRTriggered transitions per state:
  std::vector<int> fdir_trans_start;
  std::vector<int> fdir_trans_end;
  std::vector<int> fdir_trans_monitor;
  std::vector<int> fdir_trans_target;

  // CSR-indexed boolean condition transitions (RPN bytecode) per state:
  std::vector<int> cond_trans_start;
  std::vector<int> cond_trans_end;
  std::vector<int> cond_trans_op_start;
  std::vector<int> cond_trans_op_end;
  std::vector<int> cond_trans_target;
  std::vector<int> cond_op_kind;
  std::vector<double> cond_op_param;
  std::vector<int> cond_op_fov_idx;
  std::vector<PlaceECEF> cond_fov_ecef;
  std::vector<double> cond_fov_limit_rad;
  std::vector<bool> cond_fov_negate;
  std::vector<Eigen::Vector3d> cond_sun_boresights;
  std::vector<double> cond_sun_cos;
  double reference_radius_m = R_EARTH_M;
  std::vector<double> rw_max_momentum;
  int n_hold_timers = 0;
  // hold_src_mask[i * n_states + s] != 0 when HoldFor timer i belongs to a
  // transition whose source set contains leaf state s. Entering a state
  // restarts every timer except those whose transition is active in both the
  // old and the new state (a parent-level HoldFor across a submode switch).
  std::vector<std::uint8_t> hold_src_mask;
  bool has_ace_cond = false;
  bool has_eclipse_cond = false;
  bool has_sun_cond = false;
  bool has_rate_err_cond = false;

  // Human-readable state names:
  std::vector<std::string> mode_names;
};

OBCRuntime prepare_obc(
    const OBCSubsystem *obc,
    const std::map<std::string, int> &adcs_mode_to_id = {},
    GoalTable *goal_table = nullptr,
    const std::vector<std::string> &sensor_names = {},
    const std::vector<std::string> &rw_names = {},
    const std::vector<std::string> &mtq_names = {},
    const std::vector<std::string> &thruster_names = {},
    const std::vector<double> &rw_max_momentum = {});

std::vector<double> init_obc_work(const OBCRuntime &runtime);

// Avoid overflow and underflow from squaring the components before comparison.
inline double rate_norm(double x, double y, double z) {
  return std::hypot(std::hypot(x, y), z);
}

// Merge commands both within an OBC tick and between ADCS ticks.
// A mode replaces the whole command. A goal alone keeps the queued mode.
inline void merge_adcs_command(int &pending_mode, int &pending_goal, int mode,
                               int goal) {
  if (mode >= 0) {
    pending_mode = mode;
    pending_goal = goal;
  } else if (goal >= 0) {
    pending_goal = goal;
  }
}

// Direct measurements whose first sampling opportunity follows this OBC tick.
struct PendingReadings {
  bool wheels = false;
  bool gyro = false;
  bool rate_error = false; // Gyro pending, but the reference rate is available.
};

std::tuple<int, int, int, int, int>
step_obc_core(const Eigen::Ref<const Eigen::VectorXd> &y, double elapsed_s,
              double epoch_jd, double dt_obc, const OBCRuntime &obc,
              std::vector<double> &work,
              double ace_rad = std::numeric_limits<double>::quiet_NaN(),
              double cov_trace = std::numeric_limits<double>::quiet_NaN(),
              bool in_eclipse = false,
              double rate_err = std::numeric_limits<double>::quiet_NaN(),
              double sun_x = std::numeric_limits<double>::quiet_NaN(),
              double sun_y = std::numeric_limits<double>::quiet_NaN(),
              double sun_z = std::numeric_limits<double>::quiet_NaN(), bool est_valid = true,
              std::optional<double> rate_magnitude = std::nullopt, PendingReadings pending = {},
              const std::function<void(int, int)> &on_telecommand = {});

std::tuple<int, int, int>
step_obc(const Eigen::Ref<const Eigen::VectorXd> &y, double elapsed_s,
         double epoch_jd, double dt_obc, const OBCRuntime &obc,
         std::vector<double> &work);

} // namespace omni::hardware::obc

#endif
