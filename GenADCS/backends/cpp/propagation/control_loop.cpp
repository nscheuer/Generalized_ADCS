#include "../hardware/ADCS_subsystem/state_layout.hpp"

#include "control_loop.hpp"

#include "../environment/native_models.hpp"
#include "../helpers/math/time/conversions.hpp"
#include "../helpers/math/time/time_grid.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace omni::propagation {
namespace layout = omni::hardware::layout;

namespace {

namespace control_log {
constexpr int kGoal = 1;
constexpr int kFeedforwardTorque = 2;
constexpr int kFeedforwardAttitude = 4;
constexpr int kFeedforwardRate = 8;
constexpr int kReferenceTorque = 16;
constexpr int kCommandedWheelTorque = 32;
constexpr int kCommandedMagneticDipole = 64;
} // namespace control_log

bool needs_wheel_momentum(const omni::hardware::controllers::ControllerRuntime &controllers,
                          std::size_t index) {
  namespace ctrl = omni::hardware::controllers;
  const auto kind = controllers.kinds.at(index);
  const bool magnetic = kind == ctrl::CTRL_LOVERA || kind == ctrl::CTRL_WISNIEWSKI ||
                        kind == ctrl::CTRL_WISNIEWSKI_PD;
  return kind == ctrl::CTRL_ATTITUDE ||
         (magnetic && controllers.params(static_cast<Eigen::Index>(index), 1) != 0.0);
}

bool can_compare_goal(const omni::hardware::ADCSSMRuntime &machine, int goal, bool attitude_valid) {
  if (goal <= 0 || static_cast<std::size_t>(goal) >= machine.goal_objects.size())
    return false;
  return attitude_valid ||
         !machine.goal_objects[static_cast<std::size_t>(goal)]->rate_requires_attitude();
}

Eigen::Vector3d
controller_goal_axis(const omni::hardware::controllers::ControllerRuntime &controllers,
                     std::size_t controller, const omni::hardware::ADCSSMRuntime &machine,
                     int goal) {
  if (controller >= controllers.kinds.size() ||
      controllers.kinds[controller] != omni::hardware::controllers::CTRL_MAGSPIN || goal <= 0 ||
      static_cast<std::size_t>(goal) >= machine.goal_objects.size()) {
    return Eigen::Vector3d::UnitZ();
  }
  const auto index = static_cast<std::size_t>(goal);
  if (machine.goal_kinds[index] == omni::hardware::GOAL_QUATERNION) {
    throw std::invalid_argument(
        "MagSpin is a vector-pointing controller and cannot be used with QuaternionGoal");
  }
  return machine.goal_objects[index]->pointing_axis();
}

Eigen::Vector3d obc_sun_position_m(const omni::hardware::goals::GoalRuntime &runtime,
                                   double utc_jd) {
  try {
    if (runtime.ephemeris == nullptr) {
      throw std::invalid_argument("missing ephemeris");
    }
    return 1000.0 * runtime.ephemeris->position(0, omni::time::utc_jd_to_tdb_jd(utc_jd));
  } catch (const std::logic_error &error) {
    // Time conversion throws invalid_argument and DE421 throws invalid_argument.
    // Report both as bad simulation inputs with the actual OBC tick.
    std::ostringstream message;
    message.precision(std::numeric_limits<double>::max_digits10);
    message << "OBC Sun position unavailable at UTC JD " << utc_jd << ": " << error.what();
    throw std::invalid_argument(message.str());
  }
}

bool needs_orbit(int kind) {
  return kind != omni::hardware::GOAL_NONE && kind != omni::hardware::GOAL_QUATERNION &&
         kind != omni::hardware::GOAL_ANGULAR_RATE && kind != omni::hardware::GOAL_VECTOR &&
         kind != omni::hardware::GOAL_TWO_VECTOR;
}

int goal_kind(const omni::hardware::ADCSSMRuntime &machine, int goal) {
  return goal > 0 ? machine.goal_kinds.at(static_cast<std::size_t>(goal))
                  : omni::hardware::GOAL_NONE;
}

std::string mode_name(const std::vector<std::string> &names, int mode) {
  const auto index = static_cast<std::size_t>(mode);
  return index < names.size() ? names[index] : std::to_string(mode);
}

// The OBC records the unresolved condition or monitor, not every missing
// input. Report the dependencies of that decision only.
std::string unavailable_signal(const omni::hardware::obc::OBCRuntime &rules, double slot) {
  namespace obc = omni::hardware::obc;
  const auto index = static_cast<std::size_t>(std::abs(slot)) - 1;
  if (slot < 0) {
    switch (rules.fdir_monitor_kinds.at(index)) {
    case obc::FDIR_ANGULAR_RATE:
      return "angular_rate";
    case obc::FDIR_COV:
      return "covariance";
    case obc::FDIR_WHEEL_SAT:
      return "wheel_momentum";
    default:
      return "attitude or orbit reference";
    }
  }
  if (index >= rules.cond_trans_target.size())
    return "orbit"; // Direct InFOV transition.
  std::string signal;
  for (int op = rules.cond_trans_op_start[index]; op < rules.cond_trans_op_end[index]; ++op) {
    const char *input;
    switch (rules.cond_op_kind[static_cast<std::size_t>(op)]) {
    case obc::COND_RATE_ABOVE:
    case obc::COND_RATE_BELOW:
      input = "angular_rate";
      break;
    case obc::COND_ACE_ABOVE:
    case obc::COND_ACE_BELOW:
      input = "attitude or orbit reference";
      break;
    case obc::COND_RATE_ERR_ABOVE:
    case obc::COND_RATE_ERR_BELOW:
      input = "angular_rate or attitude/orbit reference";
      break;
    case obc::COND_ALT_ABOVE:
    case obc::COND_ALT_BELOW:
    case obc::COND_IN_FOV:
    case obc::COND_IN_ECLIPSE:
    case obc::COND_GS_ELEV_ABOVE:
      input = "orbit";
      break;
    case obc::COND_SUN_ANGLE_BELOW:
    case obc::COND_SUN_ANGLE_ABOVE:
      input = "attitude or orbit";
      break;
    case obc::COND_COV_ABOVE:
    case obc::COND_COV_BELOW:
      input = "covariance";
      break;
    case obc::COND_WHEEL_ABOVE:
    case obc::COND_WHEEL_BELOW:
    case obc::COND_WHEEL_SAT_ABOVE:
    case obc::COND_WHEEL_SAT_BELOW:
      input = "wheel_momentum";
      break;
    default:
      continue;
    }
    if (!signal.empty() && signal != input)
      return "compound condition input (attitude, angular_rate, orbit, wheel_momentum or "
             "covariance)";
    signal = input;
  }
  return signal.empty() ? "condition input" : signal;
}

void apply_obc_masks(ControlLoopContext &ctx, int state_id, int tc_idx = -1) {
  const auto &rt = ctx.obc_rt;
  const auto state = static_cast<std::size_t>(state_id);
  if (state < rt.state_sensor_mask.size()) {
    omni::hardware::apply_hw_mask(rt.state_sensor_mask[state], ctx.sensor_enabled);
    omni::hardware::apply_hw_mask(rt.state_rw_mask[state], ctx.rw_enabled);
    omni::hardware::apply_hw_mask(rt.state_mtq_mask[state], ctx.mtq_enabled);
    omni::hardware::apply_hw_mask(rt.state_thruster_mask[state], ctx.thruster_enabled);
  }
  // A command overrides its destination mode only for the devices it names.
  const auto tc = static_cast<std::size_t>(tc_idx);
  if (tc < rt.tc_trans_sensor_mask.size()) {
    omni::hardware::apply_hw_mask(rt.tc_trans_sensor_mask[tc], ctx.sensor_enabled);
    omni::hardware::apply_hw_mask(rt.tc_trans_rw_mask[tc], ctx.rw_enabled);
    omni::hardware::apply_hw_mask(rt.tc_trans_mtq_mask[tc], ctx.mtq_enabled);
    omni::hardware::apply_hw_mask(rt.tc_trans_thruster_mask[tc], ctx.thruster_enabled);
  }
}

// The OBC uses the last completed update (or the initial mode's prior).
// Preserve unknown signals for condition logic, including negation and timers.
auto decide_obc(ControlLoopContext &ctx, const Vector &y, const Runtime &runtime,
                const SimulationSampler &sampler, double time, double jd, double dt, int goal,
                bool has_estimator, bool valid, bool rate_valid, Eigen::Vector4d q,
                Eigen::Vector3d rate, double trace) {
  namespace obc = omni::hardware::obc;
  const auto &machine = ctx.adcs_sm_rt;
  const auto &rules = ctx.obc_rt;
  const auto &policy = runtime.onboard_inputs;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const bool orbit_available = !sampler.missing_orbit();
  obc::PendingReadings pending;
  bool attitude_available = valid;
  Vector selected;
  if (policy) {
    if (time == 0.0) {
      // A determination has no rate prior. Defer only an installed gyro,
      // never an absent estimator, orbit or goal.
      pending.gyro = !policy->ideal_rate && has_estimator && !rate_valid &&
                     std::any_of(ctx.ctrl_sensor_config.begin(), ctx.ctrl_sensor_config.end(),
                                 [](const auto &sensor) {
                                   return sensor.code == omni::hardware::SENSOR_GYROSCOPE;
                                 });
      pending.wheels = sampler.wheel_speeds().size() > 0;
    }
    selected = sampler.goal_state(y);
    valid = valid && has_estimator;
    attitude_available = policy->ideal_attitude || valid;
    if (policy->ideal_attitude)
      q = y.head<4>();
    else if (!attitude_available)
      q.setConstant(nan);
    if (policy->ideal_rate)
      rate = y.segment<3>(layout::RATES);
    else if (!has_estimator || !rate_valid)
      rate.setConstant(nan);
    selected.head<4>() = q;
    selected.segment<3>(layout::RATES) = rate;
    const auto &speeds = sampler.wheel_speeds();
    if (speeds.size()) {
      // This is the last completed sample, unavailable before the first ADCS
      // tick. A partial wheel vector cannot establish an aggregate threshold.
      const auto &inertias =
          ctx.wheel_inertias.size() ? ctx.wheel_inertias : runtime.wheel_inertias;
      if (speeds.allFinite())
        selected.tail(speeds.size()) = inertias.cwiseProduct(speeds);
      else
        selected.tail(speeds.size()).setConstant(nan);
    }
  }
  const Vector &state = policy ? selected : y;
  double ace = nan;
  double rate_err = nan;
  if ((rules.has_ace_cond || rules.has_rate_err_cond) &&
      can_compare_goal(machine, goal, attitude_available) &&
      (orbit_available || !needs_orbit(goal_kind(machine, goal)))) {
    // Goal constructors validate all 13 components. Fill only the unused
    // arguments of a goal whose actual dependencies were checked above.
    Eigen::Matrix<double, 13, 1> reference = state.head<13>();
    if (attitude_available)
      reference.head<4>() = q;
    else if (policy)
      reference.head<4>() = Eigen::Vector4d::UnitX();
    if (!orbit_available)
      reference.tail<6>().setZero();
    if (policy && !rate.allFinite())
      reference.segment<3>(layout::RATES).setZero();
    const auto [gq, gw] =
        omni::hardware::evaluate_goal(goal, machine, reference, jd, ctx.goal_runtime);
    if (rules.has_ace_cond && attitude_available && std::isfinite(gq[0]))
      ace = 2.0 * std::acos(std::min(1.0, std::abs(q.dot(gq))));
    pending.rate_error = pending.gyro && gw.allFinite();
    if (rules.has_rate_err_cond && std::isfinite(gw[0]))
      rate_err = obc::rate_norm(rate[0] - gw[0], rate[1] - gw[1], rate[2] - gw[2]);
  }
  bool eclipse = false;
  Eigen::Vector3d sun = Eigen::Vector3d::Constant(nan);
  if (orbit_available && (rules.has_eclipse_cond || rules.has_sun_cond)) {
    sun = obc_sun_position_m(ctx.goal_runtime, jd);
    if (rules.has_eclipse_cond) {
      const auto [sf, umbra, penumbra] =
          omni::environment::eclipse_state(Eigen::Vector3d(state.segment<3>(layout::POSITION)), sun,
                                           runtime.radius, omni::environment::kSunRadiusM);
      (void)sf;
      eclipse = umbra || penumbra;
    }
  }
  ctx.obc_work[obc::ESTIMATOR_FAILED_SLOT] = sampler.estimator_failed() ? 1.0 : 0.0;
  const auto [mode, command, target, entered, tc] = obc::step_obc_core(
      state, time, jd, dt * ctx.obc_every, rules, ctx.obc_work, ace, trace, eclipse, rate_err,
      sun[0], sun[1], sun[2], valid, obc::rate_norm(rate[0], rate[1], rate[2]), pending,
      [&ctx](int destination, int index) { apply_obc_masks(ctx, destination, index); });
  const double missing = ctx.obc_work[obc::UNAVAILABLE_SLOT];
  if (policy && !policy->inhibit && missing != 0.0)
    policy->missing(time, "OBC", mode_name(rules.mode_names, ctx.active_obc_mode),
                    "unavailable " + unavailable_signal(rules, missing));
  // Each telecommand applies its own switches on entry. If a future poll
  // can also take a timed exit, apply the final mode's switches as well.
  if (entered >= 0 && tc < 0)
    apply_obc_masks(ctx, entered);
  return std::make_tuple(mode, command, target, entered >= 0);
}

// Consume entries on both clocks, including the OBC poll that releases the
// latch. Otherwise a command can survive a recovery between two ADCS ticks.
void discard_fault_timeline(ControlLoopContext &ctx, double now, bool was_latched) {
  if (!ctx.obc_rt.inhibit_adcs_timeline || (!was_latched && ctx.obc_work[3] == 0.0))
    return;
  auto &next = ctx.adcs_work[2];
  const auto &times = ctx.adcs_sm_rt.tl_times;
  while (static_cast<std::size_t>(next) < times.size() && time_reached(now, times[next]))
    ++next;
}

void apply_adcs_mode_masks(int mode_id, const omni::hardware::ADCSSMRuntime &adcs_sm_rt,
                           std::vector<bool> &sensor_enabled, std::vector<bool> &rw_enabled,
                           std::vector<bool> &mtq_enabled, std::vector<bool> &thruster_enabled) {
  if (!adcs_sm_rt.enabled || mode_id < 0 ||
      static_cast<std::size_t>(mode_id) >= adcs_sm_rt.mode_sensor_mask.size()) {
    return;
  }
  const auto idx = static_cast<std::size_t>(mode_id);
  omni::hardware::apply_hw_mask(adcs_sm_rt.mode_sensor_mask[idx], sensor_enabled);
  omni::hardware::apply_hw_mask(adcs_sm_rt.mode_rw_mask[idx], rw_enabled);
  omni::hardware::apply_hw_mask(adcs_sm_rt.mode_mtq_mask[idx], mtq_enabled);
  omni::hardware::apply_hw_mask(adcs_sm_rt.mode_thruster_mask[idx], thruster_enabled);
}

} // namespace

void ControlLoopContext::apply_plant_limits(Runtime &runtime) const {
  // Keep the request for telemetry and the next estimator prediction.
  const auto deliver = [](const Vector &request, const Vector &limits, Vector &applied) {
    applied.resize(limits.size());
    for (Eigen::Index i = 0; i < limits.size(); ++i)
      applied[i] = std::clamp(request[i], -limits[i], limits[i]);
  };
  deliver(runtime.requested_wheel(), plant_wheel_max, runtime.applied_wheel);
  deliver(runtime.requested_dipole(), plant_mtq_max, runtime.applied_dipole);
}

void ControlLoopContext::allocate(Eigen::Index rows, Eigen::Index n_wheels, Eigen::Index n_mtqs,
                                  const std::set<std::string> &fields) {
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  last_ff_torque = Eigen::Vector3d::Constant(nan_v);
  last_ff_q = Eigen::Vector4d::Constant(nan_v);
  last_ff_w = Eigen::Vector3d::Constant(nan_v);
  last_ref_torque = Eigen::Vector3d::Constant(nan_v);

  record_obc_mode = fields.count("obc_mode") > 0;
  record_adcs_mode = fields.count("adcs_mode") > 0;
  record_adcs_goal = fields.count("adcs_goal") > 0;

  ctrl_log_flags =
      ((fields.count("goal_attitude") || fields.count("goal_rate")) ? control_log::kGoal : 0) |
      (fields.count("feedforward_torque") ? control_log::kFeedforwardTorque : 0) |
      (fields.count("feedforward_attitude") ? control_log::kFeedforwardAttitude : 0) |
      (fields.count("feedforward_rate") ? control_log::kFeedforwardRate : 0) |
      (fields.count("reference_torque") ? control_log::kReferenceTorque : 0) |
      (fields.count("commanded_wheel_torque") ? control_log::kCommandedWheelTorque : 0) |
      (fields.count("commanded_magnetic_dipole") ? control_log::kCommandedMagneticDipole : 0);

  if (record_obc_mode)
    output["obc_mode"] = Eigen::MatrixXd::Zero(rows, 1);
  if (record_adcs_mode)
    output["adcs_mode"] = Eigen::MatrixXd::Zero(rows, 1);
  if (record_adcs_goal)
    output["adcs_goal"] = Eigen::MatrixXd::Zero(rows, 1);
  if (fields.count("goal_attitude"))
    output["goal_attitude"] = Eigen::MatrixXd::Constant(rows, 4, nan_v);
  if (fields.count("goal_rate"))
    output["goal_rate"] = Eigen::MatrixXd::Constant(rows, 3, nan_v);
  if (fields.count("feedforward_torque"))
    output["feedforward_torque"] = Eigen::MatrixXd::Constant(rows, 3, nan_v);
  if (fields.count("feedforward_attitude"))
    output["feedforward_attitude"] = Eigen::MatrixXd::Constant(rows, 4, nan_v);
  if (fields.count("feedforward_rate"))
    output["feedforward_rate"] = Eigen::MatrixXd::Constant(rows, 3, nan_v);
  if (fields.count("reference_torque"))
    output["reference_torque"] = Eigen::MatrixXd::Constant(rows, 3, nan_v);
  if (fields.count("commanded_wheel_torque"))
    output["commanded_wheel_torque"] = Eigen::MatrixXd::Zero(rows, n_wheels);
  if (fields.count("commanded_magnetic_dipole"))
    output["commanded_magnetic_dipole"] = Eigen::MatrixXd::Zero(rows, n_mtqs);
  record_thruster_enabled = fields.count("thruster_enabled") > 0;
  if (record_thruster_enabled)
    output["thruster_enabled"] =
        Eigen::MatrixXd::Zero(rows, static_cast<Eigen::Index>(thruster_enabled.size()));
}

void ControlLoopContext::on_init(const Vector &y, double initial_jd, double dt, int sensor_every,
                                 Runtime &runtime, SimulationSampler &sampler) {
  active_obc_mode = (obc_every > 0 && !obc_work.empty()) ? static_cast<int>(obc_work[0]) : 0;
  active_adcs_mode = adcs_work[0];
  active_adcs_goal = adcs_work[1];
  prev_ctrl_idx = -1;
  hold_remaining = 0;
  sampler.set_estimator_recovery(recover_estimator);
  pending_cmd_mode = -1;
  pending_cmd_goal = -1;

  bool hw_dirty = true;
  if (obc_every > 0) {
    const std::size_t n_ace = static_cast<std::size_t>(
        std::count_if(obc_rt.fdir_monitor_ace_slot.begin(), obc_rt.fdir_monitor_ace_slot.end(),
                      [](int slot) { return slot >= 0; }));
    if (obc_work.size() < omni::hardware::obc::OBC_WORK_BASE +
                              static_cast<std::size_t>(obc_rt.n_hold_timers) +
                              static_cast<std::size_t>(obc_rt.n_after_timers) + n_ace) {
      obc_work = omni::hardware::obc::init_obc_work(obc_rt);
    }
    active_obc_mode = static_cast<int>(obc_work[0]);
    if (obc_rt.session)
      obc_rt.pause_for_commands(0.0, y, obc_work);
    const int init_state = active_obc_mode;
    pending_cmd_mode = obc_rt.state_adcs_mode[static_cast<std::size_t>(init_state)];
    pending_cmd_goal = obc_rt.state_adcs_goal[static_cast<std::size_t>(init_state)];
    apply_obc_masks(*this, init_state);
    // t=0 runs the same order as every later tick: the OBC (and its masks),
    // then the ADCS state machine (and its masks), then the sensors and the
    // controller. Preview the goal and estimator together, without loading a
    // filter that the first OBC decision may replace before any sampling.
    int init_mode = active_adcs_mode;
    int init_goal = active_adcs_goal;
    if (adcs_sm_every > 0) {
      auto probe = adcs_work;
      std::tie(init_mode, init_goal) =
          omni::hardware::step_adcs_sm(0.0, adcs_sm_rt, probe, pending_cmd_mode, pending_cmd_goal);
    }
    bool init_has_estimator = sampler.has_estimator();
    bool init_ev = sampler.estimator_valid();
    Eigen::Vector4d init_q =
        sampler.has_estimator() ? sampler.estimate().quaternion : Eigen::Vector4d(y.head<4>());
    Eigen::Vector3d init_rate = sampler.has_estimator() && init_ev
                                    ? sampler.estimate().rate
                                    : Eigen::Vector3d(y.segment<3>(layout::RATES));
    double init_cov = sampler.has_estimator() && init_ev ? sampler.estimate().covariance.trace()
                                                         : std::numeric_limits<double>::quiet_NaN();
    if (adcs_sm_rt.enabled && !adcs_sm_rt.mode_default_estimator.empty()) {
      namespace est = omni::hardware::estimator;
      const auto *prior =
          adcs_sm_rt.mode_default_estimator.at(static_cast<std::size_t>(init_mode)).get();
      init_has_estimator = prior != nullptr;
      // Determinations need their first solution before either guard is usable.
      init_ev = !dynamic_cast<const est::AttitudeQUEST *>(prior) &&
                !dynamic_cast<const est::AttitudeTRIAD *>(prior) &&
                !dynamic_cast<const est::AttitudeREQUEST *>(prior);
      init_q = prior ? prior->quaternion : Eigen::Vector4d(y.head<4>());
      // QUEST, TRIAD and REQUEST have no rate prior before their first sample.
      init_rate = prior && init_ev ? prior->rate : Eigen::Vector3d(y.segment<3>(layout::RATES));
      init_cov =
          prior && init_ev ? prior->covariance.trace() : std::numeric_limits<double>::quiet_NaN();
    }
    if (!init_ev)
      init_rate.setConstant(std::numeric_limits<double>::quiet_NaN());
    const auto [st, cm, cg, entered] =
        decide_obc(*this, y, runtime, sampler, 0.0, initial_jd, dt, init_goal, init_has_estimator,
                   init_ev, init_ev, init_q, init_rate, init_cov);
    active_obc_mode = st;
    (void)entered;
    omni::hardware::obc::merge_adcs_command(pending_cmd_mode, pending_cmd_goal, cm, cg);
    hw_dirty = true;
  }

  if (adcs_sm_every > 0) {
    discard_fault_timeline(*this, 0.0, false);
    const auto [am, ag] = omni::hardware::step_adcs_sm(0.0, adcs_sm_rt, adcs_work, pending_cmd_mode,
                                                       pending_cmd_goal);
    active_adcs_mode = am;
    active_adcs_goal = ag;
    pending_cmd_mode = -1;
    pending_cmd_goal = -1;
    apply_adcs_mode_masks(active_adcs_mode, adcs_sm_rt, sensor_enabled, rw_enabled, mtq_enabled,
                          thruster_enabled);
    hw_dirty = true;
  }

  if (hw_dirty) {
    sampler.set_sensor_enabled(sensor_enabled);
    for (std::size_t i = 0; i < ctrl_sensor_config.size() && i < sensor_enabled.size(); ++i) {
      ctrl_sensor_config[i].enabled = sensor_enabled[i];
    }
    omni::hardware::controllers::sync_actuator_enable(rw_enabled, mtq_enabled, base_wheel_max,
                                                      base_mtq_max, ctrl_rt, runtime.wheel_commands,
                                                      runtime.dipole_commands);
    apply_plant_limits(runtime);
    runtime.thruster_enabled = thruster_enabled;
  }

  if (sensor_every > 0) {
    if (adcs_sm_rt.enabled && !adcs_sm_rt.mode_default_estimator.empty()) {
      for (const auto &mode_est : adcs_sm_rt.mode_default_estimator) {
        sampler.validate_estimator(mode_est.get());
      }
      const auto &est_ptr =
          adcs_sm_rt.mode_default_estimator[static_cast<std::size_t>(active_adcs_mode)];
      // The initial mode's estimator starts from its own initial state.
      if (est_ptr.get() != prev_est_ptr) {
        sampler.switch_estimator(est_ptr.get(), true);
        prev_est_ptr = est_ptr.get();
      }
      prev_est_mode = active_adcs_mode;
    }
    sampler.sample(y, 0.0, 0, active_adcs_mode);
    run_controller(y, initial_jd, dt * sensor_every, runtime, sampler);
  }
}

void ControlLoopContext::run_controller(const Vector &y, double epoch, double dt_adcs,
                                        Runtime &runtime, const SimulationSampler &sampler,
                                        double time) {
  if (!ctrl_rt.enabled)
    return;
  const std::size_t ctrl_idx =
      adcs_sm_rt.enabled
          ? static_cast<std::size_t>(
                adcs_sm_rt.mode_default_controller[static_cast<std::size_t>(active_adcs_mode)])
          : default_ctrl_idx;
  if (ctrl_idx < ctrl_rt.kinds.size() &&
      ctrl_rt.kinds[ctrl_idx] == omni::hardware::controllers::CTRL_MAGSPIN &&
      active_adcs_goal >= 0 &&
      static_cast<std::size_t>(active_adcs_goal) < adcs_sm_rt.goal_kinds.size() &&
      adcs_sm_rt.goal_kinds[static_cast<std::size_t>(active_adcs_goal)] ==
          omni::hardware::GOAL_QUATERNION) {
    throw std::invalid_argument(
        "MagSpin is a vector-pointing controller and cannot be used with QuaternionGoal");
  }
  const bool changed = static_cast<int>(ctrl_idx) != prev_ctrl_idx;
  if (changed) {
    ctrl_work.setZero();
    prev_ctrl_idx = static_cast<int>(ctrl_idx);
  }
  // A hold is armed only by a usable estimate and never crosses a
  // controller change. Count the first loss as the first held ADCS tick.
  const bool failed = sampler.estimator_failed();
  if (!failed)
    hold_remaining = sampler.estimator_valid() ? estimator_hold_ticks : 0;
  else if (changed)
    hold_remaining = 0;
  const bool hold = failed && hold_remaining > 0 && !changed;
  if (failed && hold_remaining > 0)
    --hold_remaining;
  const int kind = ctrl_rt.kinds.at(ctrl_idx);
  const bool independent = kind == omni::hardware::controllers::CTRL_NONE ||
                           kind == omni::hardware::controllers::CTRL_BDOT ||
                           kind == omni::hardware::controllers::CTRL_BCROSS;
  const auto &policy = runtime.onboard_inputs;
  const int goal = policy && independent ? 0 : active_adcs_goal;
  const int target = goal_kind(adcs_sm_rt, goal);
  const bool attitude = sampler.has_estimator() && sampler.estimator_valid();
  const bool rate =
      sampler.has_estimator() && sampler.rate_available() && sampler.estimate().rate.allFinite();
  // A numerical failure still follows the configured estimator recovery
  // policy. Missing inputs during acquisition are handled independently.
  bool suppress = !sampler.estimator_valid();
  const bool needs_attitude =
      target != omni::hardware::GOAL_NONE && target != omni::hardware::GOAL_ANGULAR_RATE;
  const bool uses_estimate =
      !policy || !policy->ideal_rate || (needs_attitude && !policy->ideal_attitude);
  const bool apply_recovery = failed && (uses_estimate || sampler.estimator_blocked());
  if (policy && !independent && !apply_recovery) {
    const char *missing = nullptr;
    if (needs_attitude && !policy->ideal_attitude && !attitude)
      missing = "attitude";
    else if (!policy->ideal_rate && !rate)
      missing = "angular_rate";
    else if (needs_orbit(target) && sampler.missing_orbit())
      missing = "orbit";
    else if (needs_wheel_momentum(ctrl_rt, ctrl_idx) && !sampler.wheel_speeds().allFinite())
      missing = "wheel_momentum";
    if (missing && !policy->inhibit)
      policy->missing(time, "ADCS", mode_name(adcs_sm_rt.mode_names, active_adcs_mode),
                      std::string("controller needs ") + missing);
    suppress = missing != nullptr;
  }
  if (!independent && suppress) {
    if (!hold || !apply_recovery) {
      runtime.wheel_commands.setZero();
      runtime.dipole_commands.setZero();
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    last_ff_torque.setConstant(nan);
    last_ff_q.setConstant(nan);
    last_ff_w.setConstant(nan);
    last_ref_torque.setConstant(nan);
    apply_plant_limits(runtime);
    return;
  }
  Eigen::Vector4d q_est = Eigen::Vector4d::UnitX();
  Eigen::Vector3d w_est = Eigen::Vector3d::Zero();
  if (policy ? policy->ideal_attitude : !sampler.has_estimator())
    q_est = y.head<4>();
  else if (!policy || attitude)
    q_est = sampler.estimate().quaternion;
  if (policy ? policy->ideal_rate : !sampler.has_estimator())
    w_est = y.segment<3>(layout::RATES);
  else if (!policy || rate)
    w_est = sampler.estimate().rate;

  if (!policy && !independent && needs_orbit(target))
    sampler.require_controller_orbit(active_adcs_mode);
  auto goal_state = sampler.goal_state(y);
  if (policy || sampler.estimator_valid())
    goal_state.head<4>() = q_est;
  if (policy) {
    goal_state.segment<3>(layout::RATES) = w_est;
    // Only a goal independent of navigation can reach this point without a fix.
    if (sampler.missing_orbit())
      goal_state.segment<6>(layout::POSITION).setZero();
  }
  const auto [gq, gw] =
      omni::hardware::evaluate_goal(goal, adcs_sm_rt, goal_state, epoch, goal_runtime);
  const auto &speeds = sampler.wheel_speeds();
  Eigen::VectorXd h_wheels;
  if (speeds.size()) {
    const auto &inertias = wheel_inertias.size() ? wheel_inertias : runtime.wheel_inertias;
    h_wheels = inertias.cwiseProduct(speeds);
  } else {
    h_wheels = y.tail(y.size() - layout::BASE_SIZE);
  }
  const auto controller_output = omni::hardware::controllers::step_controller(
      ctrl_idx, dt_adcs, q_est, w_est, gq, gw, h_wheels, sampler.readings(), ctrl_sensor_config,
      ctrl_rt, ctrl_work, runtime.wheel_commands, runtime.dipole_commands,
      controller_goal_axis(ctrl_rt, ctrl_idx, adcs_sm_rt, active_adcs_goal));
  last_ff_torque = controller_output.feedforward_torque;
  last_ff_q = controller_output.feedforward_attitude;
  last_ff_w = controller_output.feedforward_rate;
  last_ref_torque = controller_output.reference_torque;
  apply_plant_limits(runtime);
}

std::vector<const omni::hardware::estimator::AttitudeEstimator *>
ControlLoopContext::mode_estimators() const {
  std::vector<const omni::hardware::estimator::AttitudeEstimator *> out;
  if (active && adcs_sm_rt.enabled)
    for (const auto &e : adcs_sm_rt.mode_default_estimator)
      out.push_back(e.get());
  return out;
}

bool ControlLoopContext::on_step_pre_record(const Vector &y, std::size_t completed,
                                            std::size_t full_steps, double dt, double initial_jd,
                                            int sensor_every, bool sensor_tick, Runtime &runtime,
                                            SimulationSampler &sampler) {
  const double elapsed_now = static_cast<double>(completed) * dt;
  const double epoch_now = initial_jd + elapsed_now / 86400.0;
  bool hw_dirty = false;
  const bool was_latched = obc_rt.inhibit_adcs_timeline && obc_work[3] != 0.0;

  if (obc_every > 0 && completed <= full_steps &&
      completed % static_cast<std::size_t>(obc_every) == 0) {
    if (obc_rt.session)
      obc_rt.pause_for_commands(elapsed_now, y, obc_work);
    // Use the last completed update, before sampling sensors on this tick.
    Eigen::Vector3d rate = y.segment<3>(layout::RATES);
    if (!sampler.rate_available())
      rate.setConstant(std::numeric_limits<double>::quiet_NaN());
    else if (sampler.has_estimator())
      rate = sampler.estimate().rate;
    const Eigen::Vector4d q =
        sampler.has_estimator() ? sampler.estimate().quaternion : Eigen::Vector4d(y.head<4>());
    const double trace = sampler.has_estimator() && sampler.estimator_valid()
                             ? sampler.estimate().covariance.trace()
                             : std::numeric_limits<double>::quiet_NaN();
    const auto [st, cm, cg, entered] =
        decide_obc(*this, y, runtime, sampler, elapsed_now, epoch_now, dt, active_adcs_goal,
                   sampler.has_estimator(), sampler.estimator_valid(), sampler.rate_available(), q,
                   rate, trace);
    active_obc_mode = st;
    hw_dirty = entered;
    omni::hardware::obc::merge_adcs_command(pending_cmd_mode, pending_cmd_goal, cm, cg);
  }

  discard_fault_timeline(*this, elapsed_now, was_latched);
  if (adcs_sm_every > 0 && completed <= full_steps &&
      completed % static_cast<std::size_t>(adcs_sm_every) == 0) {
    const int prev_am = active_adcs_mode;
    const auto [am, ag] = omni::hardware::step_adcs_sm(elapsed_now, adcs_sm_rt, adcs_work,
                                                       pending_cmd_mode, pending_cmd_goal);
    active_adcs_mode = am;
    active_adcs_goal = ag;
    pending_cmd_mode = -1;
    pending_cmd_goal = -1;
    if (active_adcs_mode != prev_am) {
      apply_adcs_mode_masks(active_adcs_mode, adcs_sm_rt, sensor_enabled, rw_enabled, mtq_enabled,
                            thruster_enabled);
      hw_dirty = true;
    }
  }

  if (hw_dirty) {
    // The plant has already integrated up to elapsed_now with the old mask.
    // Snapshot commands before sync_actuator_enable can zero them.
    if (sensor_every > 0)
      sampler.remember_actuator_switch(y, elapsed_now, rw_enabled, mtq_enabled, thruster_enabled);
    sampler.set_sensor_enabled(sensor_enabled);
    for (std::size_t i = 0; i < ctrl_sensor_config.size() && i < sensor_enabled.size(); ++i) {
      ctrl_sensor_config[i].enabled = sensor_enabled[i];
    }
    omni::hardware::controllers::sync_actuator_enable(rw_enabled, mtq_enabled, base_wheel_max,
                                                      base_mtq_max, ctrl_rt, runtime.wheel_commands,
                                                      runtime.dipole_commands);
    apply_plant_limits(runtime);
    runtime.thruster_enabled = thruster_enabled;
  }

  if (sensor_tick) {
    if (adcs_sm_rt.enabled && !adcs_sm_rt.mode_default_estimator.empty() &&
        active_adcs_mode != prev_est_mode) {
      const auto &est_ptr =
          adcs_sm_rt.mode_default_estimator[static_cast<std::size_t>(active_adcs_mode)];
      const bool reset_est =
          adcs_sm_rt.mode_reset_estimator[static_cast<std::size_t>(active_adcs_mode)];
      if (est_ptr.get() != prev_est_ptr || reset_est) {
        sampler.switch_estimator(est_ptr.get(), reset_est);
        prev_est_ptr = est_ptr.get();
      }
      prev_est_mode = active_adcs_mode;
    }
    sampler.sample(y, elapsed_now, completed / static_cast<std::size_t>(sensor_every),
                   active_adcs_mode);
    run_controller(y, epoch_now, dt * sensor_every, runtime, sampler, elapsed_now);
  }
  return hw_dirty || (sensor_tick && ctrl_rt.enabled);
}

void ControlLoopContext::record_row(Eigen::Index row, const Vector &y, double epoch_jd,
                                    const Runtime &runtime) {
  if (record_obc_mode)
    output.at("obc_mode")(row, 0) = static_cast<double>(active_obc_mode);
  if (record_adcs_mode)
    output.at("adcs_mode")(row, 0) = static_cast<double>(active_adcs_mode);
  if (record_adcs_goal)
    output.at("adcs_goal")(row, 0) = static_cast<double>(active_adcs_goal);

  if (ctrl_log_flags & control_log::kGoal) {
    const auto [gq, gw] =
        omni::hardware::evaluate_goal(active_adcs_goal, adcs_sm_rt, y, epoch_jd, goal_runtime);
    if (output.count("goal_attitude"))
      output.at("goal_attitude").row(row) = gq.transpose();
    if (output.count("goal_rate"))
      output.at("goal_rate").row(row) = gw.transpose();
  }
  if (ctrl_log_flags & control_log::kFeedforwardTorque)
    output.at("feedforward_torque").row(row) = last_ff_torque.transpose();
  if (ctrl_log_flags & control_log::kFeedforwardAttitude)
    output.at("feedforward_attitude").row(row) = last_ff_q.transpose();
  if (ctrl_log_flags & control_log::kFeedforwardRate)
    output.at("feedforward_rate").row(row) = last_ff_w.transpose();
  if (ctrl_log_flags & control_log::kReferenceTorque)
    output.at("reference_torque").row(row) = last_ref_torque.transpose();
  if ((ctrl_log_flags & control_log::kCommandedWheelTorque) && runtime.requested_wheel().size() > 0)
    output.at("commanded_wheel_torque").row(row) = runtime.requested_wheel().transpose();
  if ((ctrl_log_flags & control_log::kCommandedMagneticDipole) &&
      runtime.requested_dipole().size() > 0)
    output.at("commanded_magnetic_dipole").row(row) = runtime.requested_dipole().transpose();
  if (record_thruster_enabled) {
    // The flags the dynamics use over the step that starts at this row.
    Eigen::MatrixXd &log = output.at("thruster_enabled");
    for (Eigen::Index i = 0; i < log.cols(); ++i) {
      const auto k = static_cast<std::size_t>(i);
      log(row, i) =
          (k < runtime.thruster_enabled.size() && runtime.thruster_enabled[k]) ? 1.0 : 0.0;
    }
  }
}

} // namespace omni::propagation
