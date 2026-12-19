#include "../hardware/ADCS_subsystem/state_layout.hpp"

#include "uncoupled.hpp"
#include "../helpers/math/time/time_grid.hpp"
#include "attitude_propagators/simulation_sampling.hpp"

#include "orbital_propagators/keplerian_orbit_propagator.hpp"
#include "attitude_propagators/reference_attitude_propagator.hpp"
#include "attitude_propagators/rk4_attitude_propagator.hpp"
#include "../environment/native_models.hpp"
#include "../helpers/math/time/conversions.hpp"

#include "coupled_propagators/coupled_rk4_propagator.hpp"
#include "coupled_propagators/integrate.hpp"
#include "member_threads.hpp"
#include <numeric>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

namespace omni::propagation {
namespace layout = omni::hardware::layout;
namespace {
// Set once, when the Python module is imported.
ProgressWriter progress_writer = nullptr;
} // namespace

void set_progress_writer(ProgressWriter writer) { progress_writer = writer; }

void write_progress(const std::string &text) {
  if (progress_writer) {
    progress_writer(text);
  } else {
    std::cerr << text << std::flush;
  }
}

void write_progress_line(const std::string &label, std::size_t completed, std::size_t total,
                         double seconds) {
  std::ostringstream line;
  line << '\r' << label << ": " << completed << '/' << total << " steps ("
       << completed / std::max(seconds, 1e-9) << " step/s)";
  write_progress(line.str());
}

void require_sgp4_orbit(const Runtime &runtime, bool ignore_thruster_force) {
  const char *dropped = nullptr;
  const char *hint = "";
  if ((runtime.zonals.array() != 0.0).any()) {
    dropped = "zonal gravity terms";
  } else if (runtime.srp_force) {
    dropped = "an SRP force";
  } else if (runtime.third_body) {
    dropped = "a third-body force";
  } else if (!ignore_thruster_force &&
             (runtime.thruster_thrust.array() != 0.0).any()) {
    dropped = "thruster thrust";
    hint = ", or set Solver(ignore_thruster_force=True) to apply thruster "
           "torque only";
  }
  if (dropped) {
    throw std::invalid_argument(
        std::string("SGP4 includes its own WGS-72 J2-J4 gravity and B* drag; "
                    "it cannot apply ") + dropped + hint);
  }
}

void require_two_body_orbit(const Runtime &runtime,
                            bool ignore_thruster_force) {
  const char *dropped = nullptr;
  const char *hint = "";
  if ((runtime.zonals.array() != 0.0).any()) {
    dropped = "zonal gravity terms";
  } else if (runtime.drag_force) {
    dropped = "a drag force";
  } else if (runtime.srp_force) {
    dropped = "an SRP force";
  } else if (runtime.third_body) {
    dropped = "a third-body force";
  } else if (!ignore_thruster_force &&
             (runtime.thruster_thrust.array() != 0.0).any()) {
    dropped = "thruster thrust";
    hint = ", or set Solver(ignore_thruster_force=True) to apply thruster "
           "torque only";
  }
  if (dropped) {
    throw std::invalid_argument(
        std::string("the split (Keplerian) solver flies a two-body orbit and "
                    "cannot apply ") + dropped + "; use a CoupledSolver" +
        hint);
  }
}

namespace {
// The split solver flies a two-body Keplerian orbit, so it cannot apply a
// body-fixed force. Its torque alone can be given as a ConstantTorqueModel.
void reject_body_fixed_force(const Runtime &runtime) {
  if (runtime.body_fixed_force) {
    throw std::invalid_argument(
        "the split (Keplerian) solver flies a two-body orbit and cannot apply "
        "a body-fixed force; use a CoupledSolver, or a ConstantTorqueModel for "
        "its torque alone");
  }
}
} // namespace

SeparateTrajectory integrate_uncoupled(
    const Eigen::VectorXd &initial, double mu, double initial_julian_date,
    double dt, double tf, int record_every, const std::string &mode,
    const SeparateProgress &progress, Runtime *runtime,
    SimulationSampler *sampler, int sensor_every,
    ControlLoopContext *ctrl_ctx, bool ignore_thruster_force,
    const Sgp4Record *sgp4, const SignalCheck &check_signal,
    double sgp4_residual_s) {
  if (sampler && sensor_every < 1)
    throw std::invalid_argument("sensor_every must be positive");
  const bool rk4 = mode == "rk4";
  // Prescribed attitude still runs and records the ADCS loop. Only RK4
  // integrates the actuator commands into the spacecraft state.
  const bool run_control = ctrl_ctx && ctrl_ctx->active;
  if (run_control && (!runtime || !sampler))
    throw std::invalid_argument("control requires a prepared runtime and sampler");
  if (rk4 && !runtime)
    throw std::invalid_argument("RK4 requires a prepared runtime");
  if (runtime) {
    if (!sgp4) require_two_body_orbit(*runtime, ignore_thruster_force);
    reject_body_fixed_force(*runtime);
  }
  if (!std::isfinite(dt) || dt <= 0.0) {
    throw std::invalid_argument("dt must be finite and positive seconds");
  }
  if (!std::isfinite(tf) || tf < 0.0) {
    throw std::invalid_argument("tf must be finite and nonnegative seconds");
  }
  if (record_every < 1) {
    throw std::invalid_argument("record_every must be a positive integer");
  }
  if (initial.size() < layout::BASE_SIZE) {
    throw std::invalid_argument("packed state must contain at least 13 values");
  }

  const ReferenceAttitudeMode reference_mode = rk4
      ? ReferenceAttitudeMode::Nadir
      : ReferenceAttitudePropagator::parse_mode(mode);
  const ReferenceAttitudePropagator reference(dt, reference_mode);
  std::shared_ptr<const omni::environment::DE421> ephemeris;
  if (!rk4 && reference_mode == ReferenceAttitudeMode::Sun) {
    ephemeris = runtime ? runtime->load_ephemeris()
                        : std::make_shared<const omni::environment::DE421>();
  }
  // The orbit advances with its independent Keplerian or SGP4 model; SGP4 is
  // evaluated at the absolute time, so steps do not accumulate error.
  const double sgp4_offset = sgp4 ? (initial_julian_date - sgp4->elements.epoch_jd) * 1440.0 : 0.0;
  auto orbit_after = [&](const Eigen::VectorXd &from, double elapsed, double h,
                         Eigen::Vector3d &next_velocity) -> Eigen::Vector3d {
    if (!sgp4) {
      return keplerian_position_velocity_step(from.segment<3>(layout::POSITION),
                                              from.segment<3>(layout::VELOCITY), mu, h,
                                              next_velocity);
    }
    Eigen::Vector3d next_position;
    const double t = sgp4_residual_s + elapsed + h;
    throw_if_sgp4_error(sgp4_gcrf_tsince(*sgp4, sgp4_offset + t / 60.0,
                                         initial_julian_date + t / 86400.0, next_position,
                                         next_velocity));
    return next_position;
  };

  auto apply_reference = [&](Eigen::VectorXd &state, double elapsed) {
    Eigen::Vector3d sun_position = Eigen::Vector3d::Zero();
    Eigen::Vector3d sun_velocity = Eigen::Vector3d::Zero();
    if (ephemeris) {
      const double tdb = omni::time::utc_jd_to_tdb_jd(initial_julian_date + elapsed / 86400.0);
      sun_position = 1000.0 * ephemeris->position(0, tdb);
      sun_velocity = 1000.0 * ephemeris->velocity(0, tdb);
    }
    ReferenceAttitude attitude;
    if (sgp4) {
      // SGP4 velocity defines the tangent but can differ from dr/dt.
      // The offsets are independent of the simulation and recording intervals.
      constexpr double h = 0.2;
      Eigen::Vector3d v0, v1;
      const auto r0 = orbit_after(state, elapsed, -h, v0);
      const auto r1 = orbit_after(state, elapsed, h, v1);
      attitude = reference.attitude_with_rates(
          state.segment<3>(layout::POSITION), state.segment<3>(layout::VELOCITY),
          (r1 - r0) / (2.0 * h), (v1 - v0) / (2.0 * h), sun_position, sun_velocity);
    } else {
      attitude =
          reference.attitude(state.segment<3>(layout::POSITION), state.segment<3>(layout::VELOCITY),
                             mu, sun_position, sun_velocity);
    }
    state.head<4>() = attitude.quaternion;
    state.segment<3>(layout::RATES) = attitude.angular_velocity;
  };

  Eigen::VectorXd state = initial;
  const double quaternion_norm = state.head<4>().norm();
  if (!std::isfinite(quaternion_norm) || quaternion_norm <= 0.0) {
    throw std::invalid_argument("attitude quaternion must have nonzero norm");
  }
  state.head<4>() /= quaternion_norm;
  if (sgp4) {
    if (runtime) require_sgp4_orbit(*runtime, ignore_thruster_force);
    Eigen::Vector3d v0;
    state.segment<3>(layout::POSITION) = orbit_after(state, 0.0, 0.0, v0);
    state.segment<3>(layout::VELOCITY) = v0;
  }
  if (runtime && runtime->wheel_commands.size() != 0) {
    if (state.size() != layout::BASE_SIZE + runtime->wheel_commands.size()) {
      throw std::invalid_argument("state has incompatible wheel momentum size");
    }
    project(state, *runtime);
  }
  if (!rk4) apply_reference(state, 0.0);
  check_integration_state(state, runtime ? runtime->radius : 0.0, 0.0);

  const auto [full_steps, remainder] = split_duration(tf, dt);
  const std::size_t total_steps = full_steps + (remainder > 0.0 ? 1 : 0);
  const auto stride = static_cast<std::size_t>(record_every);
  const std::size_t sample_count =
      1 + total_steps / stride + (total_steps % stride != 0 ? 1 : 0);
  SeparateTrajectory trajectory;
  trajectory.first.reserve(sample_count);
  trajectory.second.resize(static_cast<Eigen::Index>(sample_count), state.size());
  trajectory.first.push_back(0.0);
  trajectory.second.row(0) = state.transpose();
  if (sampler) {
    sampler->set_ignore_thruster_force(ignore_thruster_force);
    sampler->allocate(static_cast<Eigen::Index>(sample_count));
    if (run_control) {
      ctrl_ctx->on_init(state, initial_julian_date, dt, sensor_every, *runtime,
                        *sampler);
      ctrl_ctx->record_row(0, state, initial_julian_date, *runtime);
    } else {
      sampler->sample(state, 0.0, 0);
    }
    sampler->record(0);
  }

  for (std::size_t step = 0; step < total_steps; ++step) {
    const double step_dt = step == full_steps ? remainder : dt;
    if (runtime) refresh_body_disturbances(*runtime, step);
    const double step_start = static_cast<double>(step) * dt;
    Eigen::Vector3d next_velocity;
    const Eigen::Vector3d next_position =
        orbit_after(state, step_start, step_dt, next_velocity);
    if (rk4) {
      // Each attitude RK4 stage sees the orbit at its own stage time.
      Eigen::Vector3d mid_velocity;
      const Eigen::Vector3d mid_position =
          orbit_after(state, step_start, 0.5 * step_dt, mid_velocity);
      const auto sample = [&](double offset) {
        Eigen::Vector3d velocity;
        const auto position = orbit_after(state, step_start, offset, velocity);
        return orbit_sample(position, velocity);
      };
      state = rk4_attitude_step_on_orbit(state, initial_julian_date + step_start / 86400.0, step_dt,
                                         *runtime, mid_position, mid_velocity, next_position,
                                         next_velocity, sample);
    }
    state.segment<3>(layout::POSITION) = next_position;
    state.segment<3>(layout::VELOCITY) = next_velocity;
    const double elapsed = std::min(static_cast<double>(step + 1) * dt, tf);
    check_integration_state(state, runtime ? runtime->radius : 0.0, elapsed);
    if (!rk4) apply_reference(state, elapsed);

    const std::size_t completed = step + 1;
    const bool sensor_tick = sampler && completed <= full_steps &&
        completed % static_cast<std::size_t>(sensor_every) == 0;
    if (run_control) {
      ctrl_ctx->on_step_pre_record(state, completed, full_steps, dt,
                                   initial_julian_date, sensor_every,
                                   sensor_tick, *runtime, *sampler);
    } else if (sensor_tick) {
      sampler->sample(state, completed * dt, completed / sensor_every);
    }
    if (completed % stride == 0 || completed == total_steps) {
      const auto row = static_cast<Eigen::Index>(trajectory.first.size());
      trajectory.second.row(row) = state.transpose();
      if (sensor_tick) sampler->record(row);
      if (run_control) {
        const double t_now = completed == total_steps
            ? tf : std::min(static_cast<double>(completed) * dt, tf);
        ctrl_ctx->record_row(row, state, initial_julian_date + t_now / 86400.0,
                             *runtime);
      }
      trajectory.first.push_back(completed == total_steps
          ? tf : std::min(static_cast<double>(completed) * dt, tf));
    }
    if (progress) {
      progress(1);
    }
    if (check_signal && (step + 1) % 256 == 0) check_signal();
  }
  return trajectory;
}

SeparateTrajectory integrate_separate_reference(
    const Eigen::VectorXd &initial, double mu, double initial_julian_date,
    double dt, double tf, int record_every, const std::string &mode,
    const SeparateProgress &progress, const SignalCheck &check_signal) {
  return integrate_uncoupled(initial, mu, initial_julian_date, dt, tf,
                             record_every, mode, progress, nullptr, nullptr,
                             1, nullptr, false, nullptr, check_signal);
}

SeparateTrajectory integrate_separate_rk4(
    const Eigen::VectorXd &initial, double mu, double initial_julian_date,
    double dt, double tf, int record_every, Runtime &runtime,
    const SeparateProgress &progress, SimulationSampler *sampler,
    int sensor_every, ControlLoopContext *ctrl_ctx,
    const SignalCheck &check_signal) {
  if (sampler && sensor_every < 1)
    throw std::invalid_argument("sensor_every must be positive");
  require_two_body_orbit(runtime);
  if (!std::isfinite(dt) || dt <= 0.0) {
    throw std::invalid_argument("dt must be finite and positive seconds");
  }
  if (!std::isfinite(tf) || tf < 0.0) {
    throw std::invalid_argument("tf must be finite and nonnegative seconds");
  }
  if (record_every < 1) {
    throw std::invalid_argument("record_every must be a positive integer");
  }
  if (initial.size() != layout::BASE_SIZE + runtime.wheel_commands.size()) {
    throw std::invalid_argument("state has incompatible wheel momentum size");
  }
  reject_body_fixed_force(runtime);
  Vector state = initial;
  const double norm = state.head<4>().norm();
  if (!std::isfinite(norm) || norm <= 0.0) {
    throw std::invalid_argument("attitude quaternion must have nonzero norm");
  }
  state.head<4>() /= norm;
  if (runtime.wheel_commands.size() != 0) {
    project(state, runtime);
  }
  check_integration_state(state, runtime.radius, 0.0);

  const auto [full_steps, remainder] = split_duration(tf, dt);
  const std::size_t total_steps = full_steps + (remainder > 0.0 ? 1 : 0);
  const auto stride = static_cast<std::size_t>(record_every);
  const std::size_t sample_count =
      1 + total_steps / stride + (total_steps % stride != 0 ? 1 : 0);
  SeparateTrajectory trajectory;
  trajectory.first.reserve(sample_count);
  trajectory.second.resize(static_cast<Eigen::Index>(sample_count), state.size());
  trajectory.first.push_back(0.0);
  trajectory.second.row(0) = state.transpose();

  if (sampler) {
    sampler->allocate(static_cast<Eigen::Index>(sample_count));
    if (ctrl_ctx && ctrl_ctx->active) {
      ctrl_ctx->on_init(state, initial_julian_date, dt, sensor_every, runtime,
                        *sampler);
      ctrl_ctx->record_row(0, state, initial_julian_date, runtime);
    } else {
      sampler->sample(state, 0.0, 0);
    }
    sampler->record(0);
  }
  for (std::size_t step = 0; step < total_steps; ++step) {
    const double step_dt = step == full_steps ? remainder : dt;
    refresh_body_disturbances(runtime, step);
    // Match the Python split step: Keplerian propagation advances the orbit,
    // and each attitude RK4 stage sees that orbit at its own stage time.
    Eigen::Vector3d next_velocity;
    const Eigen::Vector3d next_position = keplerian_position_velocity_step(
        state.segment<3>(layout::POSITION), state.segment<3>(layout::VELOCITY), mu, step_dt,
        next_velocity);
    Eigen::Vector3d mid_velocity;
    const Eigen::Vector3d mid_position = keplerian_position_velocity_step(
        state.segment<3>(layout::POSITION), state.segment<3>(layout::VELOCITY), mu, 0.5 * step_dt,
        mid_velocity);
    const auto sample = [&](double offset) {
      Eigen::Vector3d velocity;
      const auto position = keplerian_position_velocity_step(state.segment<3>(layout::POSITION),
                                                             state.segment<3>(layout::VELOCITY), mu,
                                                             offset, velocity);
      return orbit_sample(position, velocity);
    };
    state = rk4_attitude_step_on_orbit(
        state, initial_julian_date + static_cast<double>(step) * dt / 86400.0, step_dt, runtime,
        mid_position, mid_velocity, next_position, next_velocity, sample);
    state.segment<3>(layout::POSITION) = next_position;
    state.segment<3>(layout::VELOCITY) = next_velocity;
    check_integration_state(state, runtime.radius,
                            std::min(static_cast<double>(step + 1) * dt, tf));

    const std::size_t completed = step + 1;
    const bool sensor_tick = sampler && completed <= full_steps &&
        completed % static_cast<std::size_t>(sensor_every) == 0;
    if (ctrl_ctx && ctrl_ctx->active && sampler) {
      ctrl_ctx->on_step_pre_record(state, completed, full_steps, dt,
                                   initial_julian_date, sensor_every,
                                   sensor_tick, runtime, *sampler);
    } else if (sensor_tick) {
      sampler->sample(state, completed * dt, completed / sensor_every);
    }
    if (completed % stride == 0 || completed == total_steps) {
      const auto row = static_cast<Eigen::Index>(trajectory.first.size());
      trajectory.second.row(row) = state.transpose();
      if (sensor_tick) sampler->record(row);
      if (ctrl_ctx && ctrl_ctx->active) {
        const double t_now = completed == total_steps
            ? tf : std::min(static_cast<double>(completed) * dt, tf);
        ctrl_ctx->record_row(row, state, initial_julian_date + t_now / 86400.0,
                             runtime);
      }
      trajectory.first.push_back(completed == total_steps
          ? tf : std::min(static_cast<double>(completed) * dt, tf));
    }
    if (progress) {
      progress(1);
    }
    if (check_signal && (step + 1) % 256 == 0) check_signal();
  }
  return trajectory;
}
SeparateSimulation simulate_uncoupled(
    const Eigen::VectorXd &initial, double mu, double epoch, double dt, double tf,
    int record_every, Runtime &runtime, std::vector<omni::hardware::Sensor> sensors,
    const omni::hardware::estimator::AttitudeEstimator *estimator,
    int sensor_every, std::uint64_t seed, std::set<std::string> fields,
    const std::string &attitude_mode,
    bool progress, std::size_t chunk_steps,
    ControlLoopContext *ctrl_ctx, bool ignore_thruster_force,
    const Sgp4Record *sgp4,
    const omni::hardware::estimator::orbit::OrbitEstimator *orbit_estimator,
    bool use_estimated_orbit, const SignalCheck &check_signal,
    double sgp4_residual_s) {
  if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(tf) || tf < 0 ||
      record_every < 1 || sensor_every < 1 || chunk_steps == 0)
    throw std::invalid_argument("invalid separate simulation time or sampling interval");
  if (sgp4) require_sgp4_orbit(runtime, ignore_thruster_force);
  const auto [full_steps, remainder] = split_duration(tf, dt);
  const std::size_t total_steps = full_steps + (remainder > 0.0 ? 1 : 0);
  const auto stride = static_cast<std::size_t>(record_every);
  const std::size_t sample_count =
      1 + total_steps / stride + (total_steps % stride != 0 ? 1 : 0);
  if (ctrl_ctx && ctrl_ctx->active) {
    ctrl_ctx->allocate(static_cast<Eigen::Index>(sample_count),
                       runtime.wheel_commands.size(),
                       runtime.dipole_commands.size(), fields);
  }
  SimulationSampler sampler(
      runtime, std::move(sensors), estimator, epoch, seed, std::move(fields),
      ctrl_ctx ? ctrl_ctx->mode_estimators()
               : std::vector<const omni::hardware::estimator::AttitudeEstimator *>{},
      orbit_estimator, use_estimated_orbit, ctrl_ctx ? &ctrl_ctx->estimator_models : nullptr,
      ctrl_ctx ? &ctrl_ctx->gnss_model : nullptr, dt * sensor_every);
  std::size_t completed = 0;
  const auto started = std::chrono::steady_clock::now();
  SeparateProgress update;
  if (progress)
    update = [&](std::size_t count) {
      completed += count;
      if (completed % chunk_steps == 0 || time_reached(completed * dt, tf)) {
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        write_progress_line("Running C++ (native)", completed, step_count(tf, dt), seconds);
      }
    };
  auto trajectory = integrate_uncoupled(initial, mu, epoch, dt, tf, record_every, attitude_mode,
                                        update, &runtime, &sampler, sensor_every, ctrl_ctx,
                                        ignore_thruster_force, sgp4, check_signal, sgp4_residual_s);
  if (progress)
    write_progress("\n");
  if (ctrl_ctx && ctrl_ctx->active) {
    for (auto &[k, v] : ctrl_ctx->output) {
      sampler.output[k] = std::move(v);
    }
  }
  return {std::move(trajectory.first), std::move(trajectory.second),
          std::move(sampler.output)};
}
SeparateSimulation simulate_coupled(
    const Eigen::VectorXd &initial, double epoch, double dt, double tf,
    int record_every, Runtime &runtime, std::vector<omni::hardware::Sensor> sensors,
    const omni::hardware::estimator::AttitudeEstimator *estimator,
    int sensor_every, std::uint64_t seed, std::set<std::string> fields,
    bool adaptive, double rtol, Vector atol, double max_step, double min_step,
    bool progress, std::size_t chunk_steps,
    ControlLoopContext *ctrl_ctx,
    const omni::hardware::estimator::orbit::OrbitEstimator *orbit_estimator,
    bool use_estimated_orbit, const SignalCheck &check_signal) {
  if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(tf) || tf < 0 ||
      record_every < 1 || sensor_every < 0 ||
      (ctrl_ctx && ctrl_ctx->active && sensor_every < 1) || chunk_steps == 0)
    throw std::invalid_argument("invalid coupled simulation interval");
  // Only DOP853 needs extra stops for the flight-computer clocks.
  // Every RK4 step already reaches the observer, recorded or not.
  // Observation times are handled by dense output. Only the physical
  // clocks determine when integration must stop for a control update.
  int stop_every = 0;
  if (adaptive) {
    if (sensor_every > 0) stop_every = std::gcd(stop_every, sensor_every);
    if (ctrl_ctx && ctrl_ctx->active) {
      if (ctrl_ctx->obc_every > 0)
        stop_every = std::gcd(stop_every, ctrl_ctx->obc_every);
      if (ctrl_ctx->adcs_sm_every > 0)
        stop_every = std::gcd(stop_every, ctrl_ctx->adcs_sm_every);
    }
  }
  const auto full_steps = split_duration(tf, dt).first;
  // Include t=0 and reserve one extra row for a possible off-grid end.
  const Eigen::Index alloc_rows =
      static_cast<Eigen::Index>(full_steps / record_every) + 2;
  if (ctrl_ctx && ctrl_ctx->active) {
    ctrl_ctx->allocate(alloc_rows, runtime.wheel_commands.size(),
                       runtime.dipole_commands.size(), fields);
  }
  SimulationSampler sampler(
      runtime, std::move(sensors), estimator, epoch, seed, std::move(fields),
      ctrl_ctx ? ctrl_ctx->mode_estimators()
               : std::vector<const omni::hardware::estimator::AttitudeEstimator *>{},
      orbit_estimator, use_estimated_orbit, ctrl_ctx ? &ctrl_ctx->estimator_models : nullptr,
      ctrl_ctx ? &ctrl_ctx->gnss_model : nullptr, dt * sensor_every);
  sampler.allocate(alloc_rows);
  Eigen::Index row = 0;
  long long last_tick = -1;
  Observer observe = [&](double time, const Vector &state, bool recorded,
                         long long step) -> bool {
    if (row == 0 && last_tick == -1) {
      if (ctrl_ctx && ctrl_ctx->active) {
        ctrl_ctx->on_init(state, epoch, dt, sensor_every, runtime, sampler);
        ctrl_ctx->record_row(0, state, epoch, runtime);
      } else {
        sampler.sample(state, 0.0, 0);
      }
      last_tick = 0;
      if (recorded) {
        sampler.record(row);
        ++row;
      }
      return false;
    }
    // Ticks follow the integrator's whole step count, never time / dt, which
    // matches it only to within an ulp (more than 1e-9 past 2^23 steps).
    const bool on_step = step >= 0;
    const auto completed = static_cast<std::size_t>(on_step ? step : 0);
    long long tick = 0;
    bool is_sensor_grid = false;
    if (sensor_every > 0) {
      const auto every = static_cast<std::size_t>(sensor_every);
      tick = static_cast<long long>(completed / every);
      is_sensor_grid = on_step && completed % every == 0;
    }
    const bool sensor_tick = is_sensor_grid && (tick != last_tick) &&
                             (completed <= full_steps);
    if (sensor_tick) {
      last_tick = tick;
    }
    bool mutated = false;
    if (ctrl_ctx && ctrl_ctx->active) {
      if (on_step) {
        mutated = ctrl_ctx->on_step_pre_record(
            state, completed, full_steps, dt, epoch, sensor_every,
            sensor_tick, runtime, sampler);
      }
    } else if (sensor_tick) {
      sampler.sample(state, time, static_cast<std::uint64_t>(tick));
    }
    if (recorded) {
      if (is_sensor_grid) sampler.record(row);
      if (ctrl_ctx && ctrl_ctx->active) {
        ctrl_ctx->record_row(row, state, epoch + time / 86400.0, runtime);
      }
      ++row;
    }
    return mutated;
  };
  std::size_t completed = 0, reported = 0;
  const auto started = std::chrono::steady_clock::now();
  Progress update;
  if (progress)
    update = [&](std::size_t count) {
      completed += count;
      if (completed - reported >= chunk_steps || time_reached(completed * dt, tf)) {
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        write_progress_line("Running C++ (native)", completed, step_count(tf, dt), seconds);
        reported = completed;
      }
    };
  auto trajectory =
      adaptive ? integrate_dop853(initial, epoch, dt, tf, runtime, rtol, atol, max_step, min_step,
                                  update, record_every, observe, check_signal, stop_every)
               : integrate_rk4(initial, epoch, dt, tf, runtime, update, record_every, observe,
                               check_signal);
  if (progress)
    write_progress("\n");
  Eigen::MatrixXd states(trajectory.states.size(), initial.size());
  for (Eigen::Index i = 0; i < states.rows(); ++i)
    states.row(i) = trajectory.states[i].transpose();
  for (auto &[name, values] : sampler.output) values.conservativeResize(row, Eigen::NoChange);
  if (ctrl_ctx && ctrl_ctx->active) {
    for (auto &[k, v] : ctrl_ctx->output) {
      v.conservativeResize(row, Eigen::NoChange);
      sampler.output[k] = std::move(v);
    }
  }
  return {std::move(trajectory.times), std::move(states), std::move(sampler.output)};
}

std::vector<SeparateSimulation>
simulate_constellation_coupled(std::vector<ConstellationMember> &members, double epoch, double dt,
                               double tf, int record_every, std::set<std::string> fields,
                               bool progress, std::size_t chunk_steps,
                               const SignalCheck &check_signal, std::size_t threads) {
  if (members.empty())
    throw std::invalid_argument("constellation must contain at least one satellite");
  if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(tf) || tf < 0 ||
      record_every < 1 || chunk_steps == 0)
    throw std::invalid_argument("invalid constellation simulation interval");

  for (const auto &m : members) {
    if (m.sensor_every < 0 || (m.ctrl_ctx && m.ctrl_ctx->active && m.sensor_every < 1))
      throw std::invalid_argument("invalid sensor_every for constellation member");
  }

  // Named one by one: C++17 lambdas cannot capture structured bindings.
  const auto split = split_duration(tf, dt);
  const std::size_t full_steps = split.first;
  const double remainder = split.second;
  const std::size_t total_steps = full_steps + (remainder > 0.0 ? 1 : 0);
  const Eigen::Index alloc_rows =
      static_cast<Eigen::Index>(full_steps / record_every) + 2;
  const std::size_t n_sats = members.size();

  std::vector<SimulationSampler> samplers;
  samplers.reserve(n_sats);
  std::vector<Vector> states;
  states.reserve(n_sats);
  std::vector<std::vector<Vector>> recorded_states(n_sats);
  std::vector<long long> last_ticks(n_sats, -1);

  for (std::size_t s = 0; s < n_sats; ++s) {
    auto &m = members[s];
    if (m.ctrl_ctx && m.ctrl_ctx->active) {
      m.ctrl_ctx->allocate(alloc_rows, m.runtime.wheel_commands.size(),
                           m.runtime.dipole_commands.size(), fields);
    }
    samplers.emplace_back(m.runtime, std::move(m.sensors), m.estimator, epoch, m.seed, fields,
                          m.ctrl_ctx
                              ? m.ctrl_ctx->mode_estimators()
                              : std::vector<const omni::hardware::estimator::AttitudeEstimator *>{},
                          m.orbit_estimator, m.use_estimated_orbit,
                          m.ctrl_ctx ? &m.ctrl_ctx->estimator_models : nullptr,
                          m.ctrl_ctx ? &m.ctrl_ctx->gnss_model : nullptr, dt * m.sensor_every);
    samplers.back().set_satellite_index(s);
    samplers.back().allocate(alloc_rows);
    Vector y = m.initial;
    project(y, m.runtime);
    check_integration_state(y, m.runtime.radius, 0.0);
    states.push_back(std::move(y));
    recorded_states[s].reserve(static_cast<std::size_t>(alloc_rows));
  }

  std::vector<double> times;
  times.reserve(static_cast<std::size_t>(alloc_rows));
  times.push_back(0.0);

  for (std::size_t s = 0; s < n_sats; ++s) {
    auto &m = members[s];
    refresh_body_disturbances(m.runtime, 0);
    if (m.ctrl_ctx && m.ctrl_ctx->active) {
      m.ctrl_ctx->on_init(states[s], epoch, dt, m.sensor_every, m.runtime, samplers[s]);
      m.ctrl_ctx->record_row(0, states[s], epoch, m.runtime);
    } else {
      samplers[s].sample(states[s], 0.0, 0);
    }
    last_ticks[s] = 0;
    samplers[s].record(0);
    recorded_states[s].push_back(states[s]);
  }

  // Members do not interact, so each one runs its whole span on one thread. A
  // member writes only its own state, sampler and control context. Everything
  // the members share (ephemeris tables, estimator settings) is read-only here.
  for (std::size_t step = 1; step <= total_steps; ++step) {
    if (step % record_every == 0 || step == total_steps)
      times.push_back(std::min(static_cast<double>(step) * dt, tf));
  }
  std::vector<RK4Workspace> workspaces(n_sats);
  std::vector<Eigen::Index> rows(n_sats, 1);
  const auto advance = [&](std::size_t s, std::size_t step) {
    auto &m = members[s];
    const double elapsed = static_cast<double>(step) * dt;
    const double h = (step == full_steps) ? remainder : dt;
    const double jd_step = epoch + elapsed / 86400.0;
    const double next_time = std::min(static_cast<double>(step + 1) * dt, tf);
    const bool recorded = (step + 1) % record_every == 0 || step + 1 == total_steps;
    // Ticks follow the whole step count, never next_time / dt, which matches it
    // only to within an ulp (more than 1e-9 past 2^23 steps). The tf remainder
    // step ends off the dt grid.
    const bool on_step = step < full_steps;
    const std::size_t completed = on_step ? step + 1 : 0;

    rk4_step(states[s], jd_step, h, m.runtime, workspaces[s]);
    check_integration_state(states[s], m.runtime.radius, next_time);
    if (on_step)
      refresh_body_disturbances(m.runtime, completed);

    long long tick = 0;
    bool is_sensor_grid = false;
    if (m.sensor_every > 0) {
      const auto every = static_cast<std::size_t>(m.sensor_every);
      tick = static_cast<long long>(completed / every);
      is_sensor_grid = on_step && completed % every == 0;
    }
    const bool sensor_tick = is_sensor_grid && (tick != last_ticks[s]);
    if (sensor_tick)
      last_ticks[s] = tick;

    if (m.ctrl_ctx && m.ctrl_ctx->active) {
      if (on_step) {
        m.ctrl_ctx->on_step_pre_record(states[s], completed, full_steps, dt, epoch, m.sensor_every,
                                       sensor_tick, m.runtime, samplers[s]);
      }
    } else if (sensor_tick) {
      samplers[s].sample(states[s], next_time, static_cast<std::uint64_t>(tick));
    }

    if (recorded) {
      if (is_sensor_grid)
        samplers[s].record(rows[s]);
      if (m.ctrl_ctx && m.ctrl_ctx->active) {
        m.ctrl_ctx->record_row(rows[s], states[s], epoch + next_time / 86400.0, m.runtime);
      }
      recorded_states[s].push_back(states[s]);
      ++rows[s];
    }
  };

  const auto started = std::chrono::steady_clock::now();
  std::size_t reported = 0;
  run_members(n_sats, total_steps, threads, advance, [&](std::size_t member_steps) {
    if (check_signal)
      check_signal();
    const std::size_t completed = member_steps / n_sats;
    if (!progress || completed == reported ||
        (completed - reported < chunk_steps && completed != total_steps))
      return;
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    write_progress_line("Running C++ constellation (" + std::to_string(n_sats) + " sats)",
                        completed, total_steps, seconds);
    reported = completed;
  });
  const auto row = static_cast<Eigen::Index>(times.size());
  if (progress)
    write_progress("\n");
  if (!times.empty())
    times.back() = tf;

  std::vector<SeparateSimulation> out;
  out.reserve(n_sats);
  for (std::size_t s = 0; s < n_sats; ++s) {
    Eigen::MatrixXd mat(recorded_states[s].size(), members[s].initial.size());
    for (Eigen::Index r = 0; r < mat.rows(); ++r) mat.row(r) = recorded_states[s][r].transpose();
    for (auto &[name, values] : samplers[s].output) values.conservativeResize(row, Eigen::NoChange);
    if (members[s].ctrl_ctx && members[s].ctrl_ctx->active) {
      for (auto &[k, v] : members[s].ctrl_ctx->output) {
        v.conservativeResize(row, Eigen::NoChange);
        samplers[s].output[k] = std::move(v);
      }
    }
    out.emplace_back(times, std::move(mat), std::move(samplers[s].output));
  }
  return out;
}

// The step index is an integer, so the selection keeps its resolution on long
// runs. Use the same tolerance as split_duration to exclude a partial step.
std::vector<Eigen::Index> recorded_rows(const Eigen::VectorXd &times, double dt,
                                        int every) {
  if (!std::isfinite(dt) || dt <= 0 || every < 1)
    throw std::invalid_argument("dt must be positive and every a positive integer");
  std::vector<Eigen::Index> rows;
  rows.reserve(static_cast<std::size_t>(times.size()));
  for (Eigen::Index row = 0; row < times.size(); ++row) {
    const double time = times[row];
    const long long step = std::llround(time / dt);
    if (step % every == 0 && matches_tick(time, static_cast<double>(step), dt))
      rows.push_back(row);
  }
  return rows;
}
} // namespace omni::propagation
