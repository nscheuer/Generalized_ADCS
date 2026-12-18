#include "control_loop.hpp"

#include "../environment/native_models.hpp"
#include "../helpers/math/time/conversions.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace omni::propagation {

namespace {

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

Eigen::Vector3d obc_sun_position_m(
    const omni::hardware::goals::GoalRuntime &runtime, double utc_jd) {
  try {
    if (runtime.ephemeris == nullptr) {
      throw std::invalid_argument("missing ephemeris");
    }
    return 1000.0 * runtime.ephemeris->position(
                        0, omni::time::utc_jd_to_tdb_jd(utc_jd));
  } catch (const std::logic_error &error) {
    // Time conversion throws invalid_argument and DE421 throws out_of_range.
    // Report both as bad simulation inputs with the actual OBC tick.
    std::ostringstream message;
    message.precision(std::numeric_limits<double>::max_digits10);
    message << "OBC Sun position unavailable at UTC JD " << utc_jd << ": "
            << error.what();
    throw std::invalid_argument(message.str());
  }
}

void apply_obc_state_masks(
    int state_id, const omni::hardware::obc::OBCRuntime &obc_rt,
    std::vector<bool> &sensor_enabled, std::vector<bool> &rw_enabled,
    std::vector<bool> &mtq_enabled, std::vector<bool> &thruster_enabled) {
  if (state_id < 0 || static_cast<std::size_t>(state_id) >=
                          obc_rt.state_sensor_mask.size()) {
    return;
  }
  const auto idx = static_cast<std::size_t>(state_id);
  omni::hardware::apply_hw_mask(obc_rt.state_sensor_mask[idx], sensor_enabled);
  omni::hardware::apply_hw_mask(obc_rt.state_rw_mask[idx], rw_enabled);
  omni::hardware::apply_hw_mask(obc_rt.state_mtq_mask[idx], mtq_enabled);
  omni::hardware::apply_hw_mask(obc_rt.state_thruster_mask[idx],
                                thruster_enabled);
}

void apply_obc_tc_masks(
    int tc_idx, const omni::hardware::obc::OBCRuntime &obc_rt,
    std::vector<bool> &sensor_enabled, std::vector<bool> &rw_enabled,
    std::vector<bool> &mtq_enabled, std::vector<bool> &thruster_enabled) {
  if (tc_idx < 0 || static_cast<std::size_t>(tc_idx) >=
                        obc_rt.tc_trans_sensor_mask.size()) {
    return;
  }
  const auto idx = static_cast<std::size_t>(tc_idx);
  omni::hardware::apply_hw_mask(obc_rt.tc_trans_sensor_mask[idx],
                                sensor_enabled);
  omni::hardware::apply_hw_mask(obc_rt.tc_trans_rw_mask[idx], rw_enabled);
  omni::hardware::apply_hw_mask(obc_rt.tc_trans_mtq_mask[idx], mtq_enabled);
  omni::hardware::apply_hw_mask(obc_rt.tc_trans_thruster_mask[idx],
                                thruster_enabled);
}

void apply_adcs_mode_masks(
    int mode_id, const omni::hardware::ADCSSMRuntime &adcs_sm_rt,
    std::vector<bool> &sensor_enabled, std::vector<bool> &rw_enabled,
    std::vector<bool> &mtq_enabled, std::vector<bool> &thruster_enabled) {
  if (!adcs_sm_rt.enabled || mode_id < 0 ||
      static_cast<std::size_t>(mode_id) >= adcs_sm_rt.mode_sensor_mask.size()) {
    return;
  }
  const auto idx = static_cast<std::size_t>(mode_id);
  omni::hardware::apply_hw_mask(adcs_sm_rt.mode_sensor_mask[idx],
                                sensor_enabled);
  omni::hardware::apply_hw_mask(adcs_sm_rt.mode_rw_mask[idx], rw_enabled);
  omni::hardware::apply_hw_mask(adcs_sm_rt.mode_mtq_mask[idx], mtq_enabled);
  omni::hardware::apply_hw_mask(adcs_sm_rt.mode_thruster_mask[idx],
                                thruster_enabled);
}

} // namespace

void ControlLoopContext::apply_plant_limits(Runtime &runtime) const {
  // Keep the request for telemetry and the next estimator prediction.
  const auto deliver = [](const Vector &request, const Vector &limits,
                          Vector &applied) {
    applied.resize(limits.size());
    for (Eigen::Index i = 0; i < limits.size(); ++i)
      applied[i] = std::clamp(request[i], -limits[i], limits[i]);
  };
  deliver(runtime.requested_wheel(), plant_wheel_max, runtime.applied_wheel);
  deliver(runtime.requested_dipole(), plant_mtq_max, runtime.applied_dipole);
}

void ControlLoopContext::allocate(Eigen::Index rows, Eigen::Index n_wheels,
                                  Eigen::Index n_mtqs,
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
      ((fields.count("goal_attitude") || fields.count("goal_rate")) ? 1 : 0) |
      (fields.count("feedforward_torque") ? 2 : 0) |
      (fields.count("feedforward_attitude") ? 4 : 0) |
      (fields.count("feedforward_rate") ? 8 : 0) |
      (fields.count("reference_torque") ? 16 : 0) |
      (fields.count("commanded_wheel_torque") ? 32 : 0) |
      (fields.count("commanded_magnetic_dipole") ? 64 : 0);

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
    output["thruster_enabled"] = Eigen::MatrixXd::Zero(
        rows, static_cast<Eigen::Index>(thruster_enabled.size()));
}

void ControlLoopContext::on_init(const Vector &y, double initial_jd, double dt,
                                 int sensor_every, Runtime &runtime,
                                 SimulationSampler &sampler) {
  active_obc_mode =
      (obc_every > 0 && !obc_work.empty()) ? static_cast<int>(obc_work[0]) : 0;
  active_adcs_mode = adcs_work[0];
  active_adcs_goal = adcs_work[1];
  prev_ctrl_idx = -1;
  hold_remaining = 0;
  sampler.set_estimator_recovery(recover_estimator);
  pending_cmd_mode = -1;
  pending_cmd_goal = -1;

  bool hw_dirty = true;
  if (obc_every > 0) {
    const std::size_t n_ace = static_cast<std::size_t>(std::count_if(
        obc_rt.fdir_monitor_ace_slot.begin(), obc_rt.fdir_monitor_ace_slot.end(),
        [](int slot) { return slot >= 0; }));
    if (obc_work.size() < omni::hardware::obc::OBC_WORK_BASE +
                              static_cast<std::size_t>(obc_rt.n_hold_timers) +
                              static_cast<std::size_t>(obc_rt.n_after_timers) +
                              n_ace) {
      obc_work = omni::hardware::obc::init_obc_work(obc_rt);
    }
    active_obc_mode = static_cast<int>(obc_work[0]);
    if (obc_rt.session) obc_rt.pause_for_commands(0.0, y, obc_work);
    const int init_state = active_obc_mode;
    pending_cmd_mode = obc_rt.state_adcs_mode[static_cast<std::size_t>(init_state)];
    pending_cmd_goal = obc_rt.state_adcs_goal[static_cast<std::size_t>(init_state)];
    apply_obc_state_masks(init_state, obc_rt, sensor_enabled, rw_enabled,
                          mtq_enabled, thruster_enabled);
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
    bool init_ev = sampler.estimator_valid();
    Eigen::Vector4d init_q =
        sampler.has_estimator() ? sampler.estimate().quaternion : Eigen::Vector4d(y.head<4>());
    Eigen::Vector3d init_rate = sampler.has_estimator() && init_ev
                                    ? sampler.estimate().rate
                                    : Eigen::Vector3d(y.segment<3>(4));
    double init_cov = sampler.has_estimator() && init_ev ? sampler.estimate().covariance.trace()
                                                         : std::numeric_limits<double>::quiet_NaN();
    if (adcs_sm_rt.enabled && !adcs_sm_rt.mode_default_estimator.empty()) {
      namespace est = omni::hardware::estimator;
      const auto *prior =
          adcs_sm_rt.mode_default_estimator.at(static_cast<std::size_t>(init_mode)).get();
      // Determinations need their first solution before either guard is usable.
      init_ev = !dynamic_cast<const est::AttitudeQUEST *>(prior) &&
                !dynamic_cast<const est::AttitudeTRIAD *>(prior) &&
                !dynamic_cast<const est::AttitudeREQUEST *>(prior);
      init_q = prior ? prior->quaternion : Eigen::Vector4d(y.head<4>());
      // QUEST, TRIAD and REQUEST have no rate prior before their first sample.
      init_rate = prior && init_ev ? prior->rate : Eigen::Vector3d(y.segment<3>(4));
      init_cov =
          prior && init_ev ? prior->covariance.trace() : std::numeric_limits<double>::quiet_NaN();
    }
    if (!init_ev)
      init_rate.setConstant(std::numeric_limits<double>::quiet_NaN());
    double init_ace = std::numeric_limits<double>::quiet_NaN();
    double init_rate_err = std::numeric_limits<double>::quiet_NaN();
    if ((obc_rt.has_ace_cond || obc_rt.has_rate_err_cond) &&
        can_compare_goal(adcs_sm_rt, init_goal, init_ev)) {
      // Free roll is defined relative to the same attitude as the comparison.
      Eigen::Matrix<double, 13, 1> goal_state = y.head<13>();
      if (init_ev)
        goal_state.head<4>() = init_q;
      const auto [gq, gw] = omni::hardware::evaluate_goal(init_goal, adcs_sm_rt, goal_state,
                                                          initial_jd, goal_runtime);
      if (obc_rt.has_ace_cond && init_ev && std::isfinite(gq[0])) {
        const double dq = std::min(1.0, std::abs(init_q.dot(gq)));
        init_ace = 2.0 * std::acos(dq);
      }
      if (obc_rt.has_rate_err_cond && std::isfinite(gw[0])) {
        init_rate_err = omni::hardware::obc::rate_norm(init_rate[0] - gw[0], init_rate[1] - gw[1],
                                                       init_rate[2] - gw[2]);
      }
    }
    bool init_ecl = false;
    double init_sx = std::numeric_limits<double>::quiet_NaN();
    double init_sy = std::numeric_limits<double>::quiet_NaN();
    double init_sz = std::numeric_limits<double>::quiet_NaN();
    if (obc_rt.has_eclipse_cond || obc_rt.has_sun_cond) {
      const Eigen::Vector3d sun_pos =
          obc_sun_position_m(goal_runtime, initial_jd);
      init_sx = sun_pos[0];
      init_sy = sun_pos[1];
      init_sz = sun_pos[2];
      if (obc_rt.has_eclipse_cond) {
        const auto [sf, in_u, in_p] = omni::environment::eclipse_state(
            Eigen::Vector3d(y.segment<3>(7)), sun_pos, runtime.radius,
            omni::environment::kSunRadiusM);
        (void)sf;
        init_ecl = in_u || in_p;
      }
    }
    obc_work[omni::hardware::obc::ESTIMATOR_FAILED_SLOT] = sampler.estimator_failed() ? 1.0 : 0.0;
    const auto [st, cm, cg, entered_state, fired_tc_idx] = omni::hardware::obc::step_obc_core(
        y, 0.0, initial_jd, dt * obc_every, obc_rt, obc_work, init_ace, init_cov, init_ecl,
        init_rate_err, init_sx, init_sy, init_sz, init_ev,
        omni::hardware::obc::rate_norm(init_rate[0], init_rate[1], init_rate[2]));
    active_obc_mode = st;
    if (entered_state >= 0) {
      apply_obc_state_masks(entered_state, obc_rt, sensor_enabled, rw_enabled,
                            mtq_enabled, thruster_enabled);
    }
    if (fired_tc_idx >= 0) {
      apply_obc_tc_masks(fired_tc_idx, obc_rt, sensor_enabled, rw_enabled,
                         mtq_enabled, thruster_enabled);
    }
    omni::hardware::obc::merge_adcs_command(pending_cmd_mode, pending_cmd_goal,
                                            cm, cg);
    hw_dirty = true;
  }

  if (adcs_sm_every > 0) {
    const auto [am, ag] = omni::hardware::step_adcs_sm(
        0.0, adcs_sm_rt, adcs_work, pending_cmd_mode, pending_cmd_goal);
    active_adcs_mode = am;
    active_adcs_goal = ag;
    pending_cmd_mode = -1;
    pending_cmd_goal = -1;
    apply_adcs_mode_masks(active_adcs_mode, adcs_sm_rt, sensor_enabled,
                          rw_enabled, mtq_enabled, thruster_enabled);
    hw_dirty = true;
  }

  if (hw_dirty) {
    sampler.set_sensor_enabled(sensor_enabled);
    for (std::size_t i = 0; i < ctrl_sensor_config.size() && i < sensor_enabled.size(); ++i) {
      ctrl_sensor_config[i].enabled = sensor_enabled[i];
    }
    omni::hardware::controllers::sync_actuator_enable(
        rw_enabled, mtq_enabled, base_wheel_max, base_mtq_max, ctrl_rt,
        runtime.wheel_commands, runtime.dipole_commands);
    apply_plant_limits(runtime);
    runtime.thruster_enabled = thruster_enabled;
  }

  if (sensor_every > 0) {
    if (adcs_sm_rt.enabled && !adcs_sm_rt.mode_default_estimator.empty()) {
      for (const auto &mode_est : adcs_sm_rt.mode_default_estimator) {
        sampler.validate_estimator(mode_est.get());
      }
      const auto &est_ptr =
          adcs_sm_rt.mode_default_estimator[static_cast<std::size_t>(
              active_adcs_mode)];
      // The initial mode's estimator starts from its own initial state.
      if (est_ptr.get() != prev_est_ptr) {
        sampler.switch_estimator(est_ptr.get(), true);
        prev_est_ptr = est_ptr.get();
      }
      prev_est_mode = active_adcs_mode;
    }
    sampler.sample(y, 0.0, 0);
    run_controller(y, initial_jd, dt * sensor_every, runtime, sampler);
  }
}

void ControlLoopContext::run_controller(const Vector &y, double epoch, double dt_adcs,
                                        Runtime &runtime, const SimulationSampler &sampler) {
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
  if (!independent && !sampler.estimator_valid()) {
    if (!hold) {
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
  const Eigen::Vector4d q_est =
      sampler.has_estimator() ? sampler.estimate().quaternion : Eigen::Vector4d(y.head<4>());
  const Eigen::Vector3d w_est =
      sampler.has_estimator() ? sampler.estimate().rate : Eigen::Vector3d(y.segment<3>(4));
  // Check the selected goal after the receiver update. Unused goals and
  // the independent geometric log do not need a navigation solution.
  if (!independent && active_adcs_goal > 0) {
    const int goal = adcs_sm_rt.goal_kinds.at(static_cast<std::size_t>(active_adcs_goal));
    if (goal != omni::hardware::GOAL_NONE && goal != omni::hardware::GOAL_QUATERNION &&
        goal != omni::hardware::GOAL_ANGULAR_RATE && goal != omni::hardware::GOAL_VECTOR &&
        goal != omni::hardware::GOAL_TWO_VECTOR) {
      sampler.require_controller_orbit(active_adcs_mode);
    }
  }
  auto goal_state = sampler.goal_state(y);
  if (sampler.estimator_valid())
    goal_state.head<4>() = q_est;
  const auto [gq, gw] =
      omni::hardware::evaluate_goal(active_adcs_goal, adcs_sm_rt, goal_state, epoch, goal_runtime);
  const Eigen::VectorXd h_wheels =
      (y.size() > 13) ? Eigen::VectorXd(y.tail(y.size() - 13)) : Eigen::VectorXd::Zero(0);
  std::tie(last_ff_torque, last_ff_q, last_ff_w, last_ref_torque) =
      omni::hardware::controllers::step_controller(
          ctrl_idx, dt_adcs, q_est, w_est, gq, gw, h_wheels, sampler.readings(), ctrl_sensor_config,
          ctrl_rt, ctrl_work, runtime.wheel_commands, runtime.dipole_commands,
          controller_goal_axis(ctrl_rt, ctrl_idx, adcs_sm_rt, active_adcs_goal));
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

bool ControlLoopContext::on_step_pre_record(
    const Vector &y, std::size_t completed, std::size_t full_steps, double dt,
    double initial_jd, int sensor_every, bool sensor_tick, Runtime &runtime,
    SimulationSampler &sampler) {
  const double elapsed_now = static_cast<double>(completed) * dt;
  const double epoch_now = initial_jd + elapsed_now / 86400.0;
  bool hw_dirty = false;

  if (obc_every > 0 && completed <= full_steps &&
      completed % static_cast<std::size_t>(obc_every) == 0) {
    if (obc_rt.session) obc_rt.pause_for_commands(elapsed_now, y, obc_work);
    // Use the last completed update, before sampling sensors on this tick.
    Eigen::Vector3d rate = y.segment<3>(4);
    if (!sampler.rate_available())
      rate.setConstant(std::numeric_limits<double>::quiet_NaN());
    else if (sampler.has_estimator())
      rate = sampler.estimate().rate;
    double ace_rad = std::numeric_limits<double>::quiet_NaN();
    double rate_err = std::numeric_limits<double>::quiet_NaN();
    if ((obc_rt.has_ace_cond || obc_rt.has_rate_err_cond) &&
        can_compare_goal(adcs_sm_rt, active_adcs_goal, sampler.estimator_valid())) {
      Eigen::Matrix<double, 13, 1> goal_state = y.head<13>();
      if (sampler.has_estimator() && sampler.estimator_valid())
        goal_state.head<4>() = sampler.estimate().quaternion;
      const auto [gq, gw] = omni::hardware::evaluate_goal(active_adcs_goal, adcs_sm_rt, goal_state,
                                                          epoch_now, goal_runtime);
      if (obc_rt.has_ace_cond && sampler.estimator_valid() && std::isfinite(gq[0])) {
        const double dq = std::min(1.0, std::abs(goal_state.head<4>().dot(gq)));
        ace_rad = 2.0 * std::acos(dq);
      }
      if (obc_rt.has_rate_err_cond && std::isfinite(gw[0])) {
        rate_err =
            omni::hardware::obc::rate_norm(rate[0] - gw[0], rate[1] - gw[1], rate[2] - gw[2]);
      }
    }
    const double cov_trace = sampler.has_estimator() && sampler.estimator_valid()
                                 ? sampler.estimate().covariance.trace()
                                 : std::numeric_limits<double>::quiet_NaN();
    bool in_eclipse = false;
    double sun_x = std::numeric_limits<double>::quiet_NaN();
    double sun_y = std::numeric_limits<double>::quiet_NaN();
    double sun_z = std::numeric_limits<double>::quiet_NaN();
    if (obc_rt.has_eclipse_cond || obc_rt.has_sun_cond) {
      const Eigen::Vector3d sun_pos =
          obc_sun_position_m(goal_runtime, epoch_now);
      sun_x = sun_pos[0];
      sun_y = sun_pos[1];
      sun_z = sun_pos[2];
      if (obc_rt.has_eclipse_cond) {
        const auto [sf, in_u, in_p] = omni::environment::eclipse_state(
            Eigen::Vector3d(y.segment<3>(7)), sun_pos, runtime.radius,
            omni::environment::kSunRadiusM);
        (void)sf;
        in_eclipse = in_u || in_p;
      }
    }
    obc_work[omni::hardware::obc::ESTIMATOR_FAILED_SLOT] = sampler.estimator_failed() ? 1.0 : 0.0;
    const bool est_valid = sampler.estimator_valid();
    const auto [st, cm, cg, entered_state, fired_tc_idx] = omni::hardware::obc::step_obc_core(
        y, elapsed_now, epoch_now, dt * obc_every, obc_rt, obc_work, ace_rad, cov_trace, in_eclipse,
        rate_err, sun_x, sun_y, sun_z, est_valid,
        omni::hardware::obc::rate_norm(rate[0], rate[1], rate[2]));
    active_obc_mode = st;
    if (entered_state >= 0) {
      apply_obc_state_masks(entered_state, obc_rt, sensor_enabled, rw_enabled,
                            mtq_enabled, thruster_enabled);
      hw_dirty = true;
    }
    if (fired_tc_idx >= 0) {
      apply_obc_tc_masks(fired_tc_idx, obc_rt, sensor_enabled, rw_enabled,
                         mtq_enabled, thruster_enabled);
      hw_dirty = true;
    }
    omni::hardware::obc::merge_adcs_command(pending_cmd_mode, pending_cmd_goal,
                                            cm, cg);
  }

  if (adcs_sm_every > 0 && completed <= full_steps &&
      completed % static_cast<std::size_t>(adcs_sm_every) == 0) {
    const int prev_am = active_adcs_mode;
    const auto [am, ag] = omni::hardware::step_adcs_sm(
        elapsed_now, adcs_sm_rt, adcs_work, pending_cmd_mode, pending_cmd_goal);
    active_adcs_mode = am;
    active_adcs_goal = ag;
    pending_cmd_mode = -1;
    pending_cmd_goal = -1;
    if (active_adcs_mode != prev_am) {
      apply_adcs_mode_masks(active_adcs_mode, adcs_sm_rt, sensor_enabled,
                            rw_enabled, mtq_enabled, thruster_enabled);
      hw_dirty = true;
    }
  }

  if (hw_dirty) {
    // The plant has already integrated up to elapsed_now with the old mask.
    // Snapshot commands before sync_actuator_enable can zero them.
    if (sensor_every > 0 && runtime.thruster_enabled != thruster_enabled)
      sampler.remember_thruster_switch(y, elapsed_now, thruster_enabled);
    sampler.set_sensor_enabled(sensor_enabled);
    for (std::size_t i = 0; i < ctrl_sensor_config.size() && i < sensor_enabled.size(); ++i) {
      ctrl_sensor_config[i].enabled = sensor_enabled[i];
    }
    omni::hardware::controllers::sync_actuator_enable(
        rw_enabled, mtq_enabled, base_wheel_max, base_mtq_max, ctrl_rt,
        runtime.wheel_commands, runtime.dipole_commands);
    apply_plant_limits(runtime);
    runtime.thruster_enabled = thruster_enabled;
  }

  if (sensor_tick) {
    if (adcs_sm_rt.enabled && !adcs_sm_rt.mode_default_estimator.empty() &&
        active_adcs_mode != prev_est_mode) {
      const auto &est_ptr =
          adcs_sm_rt.mode_default_estimator[static_cast<std::size_t>(
              active_adcs_mode)];
      const bool reset_est =
          adcs_sm_rt.mode_reset_estimator[static_cast<std::size_t>(
              active_adcs_mode)];
      if (est_ptr.get() != prev_est_ptr || reset_est) {
        sampler.switch_estimator(est_ptr.get(), reset_est);
        prev_est_ptr = est_ptr.get();
      }
      prev_est_mode = active_adcs_mode;
    }
    sampler.sample(y, elapsed_now,
                   completed / static_cast<std::size_t>(sensor_every));
    run_controller(y, epoch_now, dt * sensor_every, runtime, sampler);
  }
  return hw_dirty || (sensor_tick && ctrl_rt.enabled);
}

void ControlLoopContext::record_row(Eigen::Index row, const Vector &y,
                                    double epoch_jd, const Runtime &runtime) {
  if (record_obc_mode)
    output.at("obc_mode")(row, 0) = static_cast<double>(active_obc_mode);
  if (record_adcs_mode)
    output.at("adcs_mode")(row, 0) = static_cast<double>(active_adcs_mode);
  if (record_adcs_goal)
    output.at("adcs_goal")(row, 0) = static_cast<double>(active_adcs_goal);

  if (ctrl_log_flags & 1) {
    const auto [gq, gw] = omni::hardware::evaluate_goal(
        active_adcs_goal, adcs_sm_rt, y, epoch_jd, goal_runtime);
    if (output.count("goal_attitude"))
      output.at("goal_attitude").row(row) = gq.transpose();
    if (output.count("goal_rate"))
      output.at("goal_rate").row(row) = gw.transpose();
  }
  if (ctrl_log_flags & 2)
    output.at("feedforward_torque").row(row) = last_ff_torque.transpose();
  if (ctrl_log_flags & 4)
    output.at("feedforward_attitude").row(row) = last_ff_q.transpose();
  if (ctrl_log_flags & 8)
    output.at("feedforward_rate").row(row) = last_ff_w.transpose();
  if (ctrl_log_flags & 16)
    output.at("reference_torque").row(row) = last_ref_torque.transpose();
  if ((ctrl_log_flags & 32) && runtime.requested_wheel().size() > 0)
    output.at("commanded_wheel_torque").row(row) =
        runtime.requested_wheel().transpose();
  if ((ctrl_log_flags & 64) && runtime.requested_dipole().size() > 0)
    output.at("commanded_magnetic_dipole").row(row) =
        runtime.requested_dipole().transpose();
  if (record_thruster_enabled) {
    // The flags the dynamics use over the step that starts at this row.
    Eigen::MatrixXd &log = output.at("thruster_enabled");
    for (Eigen::Index i = 0; i < log.cols(); ++i) {
      const auto k = static_cast<std::size_t>(i);
      log(row, i) =
          (k < runtime.thruster_enabled.size() && runtime.thruster_enabled[k])
              ? 1.0
              : 0.0;
    }
  }
}

} // namespace omni::propagation
