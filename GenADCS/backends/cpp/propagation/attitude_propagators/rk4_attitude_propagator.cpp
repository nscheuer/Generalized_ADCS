#include "../../hardware/ADCS_subsystem/state_layout.hpp"

#include "../../helpers/math/time/time_grid.hpp"
#include "rk4_attitude_propagator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace omni::propagation {
namespace layout = omni::hardware::layout;
namespace {
constexpr double seconds_per_day = 86400.0;

Vector normalized(Vector state, const Runtime &runtime) {
  const double norm = state.segment<4>(0).norm();
  if (!std::isfinite(norm) || norm <= 0.0) {
    throw std::invalid_argument("attitude quaternion must have nonzero norm");
  }
  state.segment<4>(0) /= norm;
  if (runtime.wheel_commands.size() != 0) {
    project(state, runtime);
  }
  return state;
}
} // namespace

Vector rk4_attitude_step(const Vector &input, double jd, double dt,
                         const Runtime &runtime) {
  if (input.size() < layout::BASE_SIZE) {
    throw std::invalid_argument("state has incompatible wheel momentum size");
  }
  return rk4_attitude_step_on_orbit(input, jd, dt, runtime, input.segment<3>(layout::POSITION),
                                    input.segment<3>(layout::VELOCITY),
                                    input.segment<3>(layout::POSITION),
                                    input.segment<3>(layout::VELOCITY));
}

Vector rk4_attitude_step_on_orbit(const Vector &input, double jd, double dt, const Runtime &runtime,
                                  const Eigen::Vector3d &mid_position,
                                  const Eigen::Vector3d &mid_velocity,
                                  const Eigen::Vector3d &end_position,
                                  const Eigen::Vector3d &end_velocity, const OrbitAt &sample) {
  if (!std::isfinite(dt) || dt <= 0.0) {
    throw std::invalid_argument("dt must be finite and positive seconds");
  }
  if (input.size() != layout::BASE_SIZE + runtime.wheel_commands.size()) {
    throw std::invalid_argument("state has incompatible wheel momentum size");
  }
  Vector result = normalized(input, runtime);
  const auto mid = orbit_sample(mid_position, mid_velocity);
  const auto end = orbit_sample(end_position, end_velocity);
  // Both prescribed orbit models provide exact intermediate samples. The
  // standalone attitude step supplies three identical, frozen samples.
  const auto orbit = [&](double offset) -> OrbitSample {
    if (offset == dt)
      return end;
    if (offset == 0.5 * dt)
      return mid;
    if (sample)
      return sample(offset);
    const double t = offset / dt;
    const auto start = input.segment<6>(layout::POSITION);
    return start + 4.0 * t * (1.0 - t) * (mid - start) + t * (2.0 * t - 1.0) * (end - start);
  };
  RK4Workspace workspace;
  rk4_step(result, jd, dt, runtime, workspace, orbit);
  if (!result.allFinite()) {
    throw std::invalid_argument(
        "non-finite state: the integration diverged (a state component is "
        "NaN or infinite)");
  }
  return result;
}

Trajectory integrate_attitude_rk4(Vector state, double jd, double dt,
                                  double tf, const Runtime &runtime,
                                  std::size_t record_every) {
  if (!std::isfinite(dt) || dt <= 0.0) {
    throw std::invalid_argument("dt must be finite and positive seconds");
  }
  if (!std::isfinite(tf) || tf < 0.0) {
    throw std::invalid_argument("tf must be finite and nonnegative seconds");
  }
  if (record_every == 0) {
    throw std::invalid_argument("record_every must be a positive integer");
  }
  state = normalized(std::move(state), runtime);
  const auto [full_steps, remainder] = split_duration(tf, dt);
  const std::size_t total_steps = full_steps + (remainder > 0.0 ? 1 : 0);
  Trajectory output;
  output.times.push_back(0.0);
  output.states.push_back(state);
  for (std::size_t row = 0; row < total_steps; ++row) {
    const double step_dt = row == full_steps ? remainder : dt;
    refresh_body_disturbances(runtime, row);
    state = rk4_attitude_step(state, jd + static_cast<double>(row) * dt /
                                          seconds_per_day,
                              step_dt, runtime);
    const std::size_t completed = row + 1;
    if (completed % record_every == 0 || completed == total_steps) {
      output.times.push_back(std::min(static_cast<double>(completed) * dt, tf));
      output.states.push_back(state);
    }
  }
  output.times.back() = tf;
  return output;
}
} // namespace omni::propagation
