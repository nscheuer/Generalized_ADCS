#include "../check_trajectory.hpp"
#include "propagation/coupled_propagators/coupled_dop853_propagator.hpp"
#include "propagation/coupled_propagators/integrate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace omni::propagation;
static_assert(kMaxDop853Trials == 2147483647);

// Stop k must be k * record_every * dt, never a running sum of step sizes, and
// the last stop exactly tf. With record_every = 1 the stop is exactly k * dt;
// otherwise it may differ by the rounding of that product (1e-15 relative).
// 1200 s is past the ~741 s where an accumulated clock drifts more than
// 1e-9 * dt off a dt = 0.1 s grid. A max_step that divides dt
// ends steps within round-off of a stop (0.2 + 0.1 rounds onto 3 * 0.1), which
// must still be flagged as the stop, and at dt = 0.2 the last step onto tf.
// The torque-free spin about z at 0.1 rad/s has q0(t) = cos(0.05 t).
void stops_stay_on_the_dt_grid(const Runtime &runtime, const Vector &state,
                               double dt, std::size_t record_every,
                               double max_step = 10.0) {
  const double tf = 1200.0;
  const auto trajectory =
      integrate_dop853(state, 2451545.0, dt, tf, runtime, 1e-9,
                       Vector::Constant(13, 1e-12), max_step, 1e-6, {},
                       record_every);
  check_finite_trajectory(trajectory, state.size());
  const auto steps = static_cast<std::size_t>(std::llround(tf / dt));
  if (trajectory.times.size() != steps / record_every + 1) {
    throw std::runtime_error("coupled DOP853 dropped or added grid stops");
  }
  for (std::size_t k = 0; k + 1 < trajectory.times.size(); ++k) {
    const double stop = static_cast<double>(k * record_every) * dt;
    const double tol = record_every == 1 ? 0.0 : 1e-15 * stop;
    if (std::abs(trajectory.times[k] - stop) > tol) {
      throw std::runtime_error(
          "coupled DOP853 stop is off the dt grid: dt=" + std::to_string(dt) +
          " record_every=" + std::to_string(record_every) +
          " k=" + std::to_string(k) +
          " time=" + std::to_string(trajectory.times[k]) +
          " stop=" + std::to_string(stop));
    }
  }
  if (trajectory.times.back() != tf ||
      std::abs(trajectory.states.back()[0] - std::cos(0.05 * tf)) > 1e-7) {
    throw std::runtime_error("coupled DOP853 final stop mismatch");
  }
}

// Controller every two steps, recording every three. The torque switches
// at t=0.5 and t=1.0. A record at 0.75 must see the old command even though
// the integrator has accepted the full step to the switch at 1.0.
void dense_output_between_control_ticks(Runtime &runtime, const Vector &state) {
  std::vector<long long> ticks;
  std::vector<double> saved;
  const auto observe = [&](double t, const Vector &, bool recorded, long long step) {
    if (step >= 0) {
      ticks.push_back(step);
      runtime.disturbance_torque_b[2] = step == 2 ? 0.01 : 0.;
    }
    if (recorded) {
      saved.push_back(t);
      if (t == 0.75 && runtime.disturbance_torque_b[2] != 0.01)
        throw std::runtime_error("DOP853 recorded a future command");
    }
    return step >= 0;
  };
  const auto result =
      integrate_dop853(state, 2451545.0, 0.25, 3.125, runtime, 1e-9, Vector::Constant(13, 1e-12),
                       1.0, 1e-6, {}, 3, observe, {}, 2);
  if (ticks != std::vector<long long>{0, 2, 4, 6, 8, 10, 12} ||
      saved != std::vector<double>{0., 0.75, 1.5, 2.25, 3., 3.125} || result.times != saved)
    throw std::runtime_error("DOP853 confused recording with control ticks");
  for (std::size_t i = 0; i < saved.size(); ++i) {
    const double t = saved[i];
    const double pulse = std::min(0.5, std::max(0., t - 0.5));
    const double coast = std::max(0., t - 1.);
    const double angle = 0.1 * t + 0.005 * (pulse * pulse + coast);
    if (std::abs(result.states[i][6] - (0.1 + 0.01 * pulse)) > 1e-12 ||
        std::abs(result.states[i][3] + std::sin(angle / 2.)) > 1e-10)
      throw std::runtime_error("DOP853 dense output missed a torque switch");
  }
}
} // namespace

int main() {
  using namespace omni::propagation;
  Runtime runtime;
  runtime.mu = 3.986004418e14;
  runtime.radius = 6378137.0;
  runtime.mass = 10.0;
  runtime.wheel_commands.resize(0);

  Vector state = Vector::Zero(13);
  state[0] = 1.0;
  state[6] = 0.1;
  state[7] = 7.0e6;
  state[11] = 7500.0;

  const Vector deriv = derivative(state, 2451545.0, runtime);
  const Vector atol = Vector::Constant(13, 1e-12);
  const auto [next, f_next, err] =
      dop853_attempt(state, deriv, 2451545.0, 0.5, runtime, 1e-9, atol);
  if (next.size() != state.size() || !next.allFinite() || !f_next.allFinite() ||
      !std::isfinite(err) || err < 0.0 ||
      std::abs(next[0] - std::cos(0.025)) > 1e-10 || next[8] <= 0.0) {
    throw std::runtime_error("coupled DOP853 attempt mismatch");
  }

  // The SciPy reference in test_dop853_embedded_error_and_endpoint_derivative
  // gives 0.0641769507 for 12 s. A fifth-order RMS alone would give 32.18.
  const auto [trial, slope, error] =
      dop853_attempt(state, deriv, 2451545.0, 12.0, runtime, 1e-9, atol);
  if (!std::isfinite(error) || std::abs(error - 0.0641769507) > 1e-8 ||
      !slope.allFinite() || std::abs(slope[3] + 0.05 * trial[0]) > 1e-12 ||
      std::abs(slope[7] - trial[10]) > 1e-12)
    throw std::runtime_error("DOP853 error norm or endpoint derivative mismatch");

  // Storage used for the 0.5 s trial gives the same bits as fresh storage for
  // the 12 s trial, and keeps its buffers.
  {
    DOP853Workspace workspace;
    dop853_attempt(state, deriv, 2451545.0, 0.5, runtime, 1e-9, atol,
                   workspace);
    std::array<const double *, 13> stages;
    for (std::size_t i = 0; i < 13; ++i) stages[i] = workspace.k[i].data();
    const double *const trial_data = workspace.trial.data();
    const double *const next_data = workspace.next.data();
    const double reused = dop853_attempt(state, deriv, 2451545.0, 12.0, runtime,
                                         1e-9, atol, workspace);
    if (reused != error || (workspace.next.array() != trial.array()).any() ||
        (workspace.k[12].array() != slope.array()).any())
      throw std::runtime_error("reused DOP853 storage changed the trial");
    for (std::size_t i = 0; i < 13; ++i)
      if (workspace.k[i].data() != stages[i])
        throw std::runtime_error("DOP853 trial reallocated a stage");
    if (workspace.trial.data() != trial_data ||
        workspace.next.data() != next_data)
      throw std::runtime_error("DOP853 trial reallocated its storage");
  }

  const auto trajectory = integrate_dop853(
      state, 2451545.0, 0.5, 1.0, runtime, 1e-9, atol, 10.0, 1e-6, {}, 500);
  check_finite_trajectory(trajectory, state.size());
  if (trajectory.times.empty() ||
      std::abs(trajectory.times.back() - 1.0) > 1e-12 ||
      std::abs(trajectory.states.back()[0] - std::cos(0.05)) > 1e-10 ||
      trajectory.states.back()[8] <= 0.0) {
    throw std::runtime_error("coupled DOP853 integration mismatch");
  }

  stops_stay_on_the_dt_grid(runtime, state, 0.1, 1);
  stops_stay_on_the_dt_grid(runtime, state, 0.3, 1);
  stops_stay_on_the_dt_grid(runtime, state, 0.25, 1);
  stops_stay_on_the_dt_grid(runtime, state, 0.1, 3);
  stops_stay_on_the_dt_grid(runtime, state, 0.1, 1, 0.1);
  stops_stay_on_the_dt_grid(runtime, state, 0.1, 1, 0.05);
  stops_stay_on_the_dt_grid(runtime, state, 0.1, 1, 0.1 / 3.0);
  stops_stay_on_the_dt_grid(runtime, state, 0.3, 1, 0.3);
  stops_stay_on_the_dt_grid(runtime, state, 0.2, 1, 0.2);
  stops_stay_on_the_dt_grid(runtime, state, 0.1, 3, 0.1);

  dense_output_between_control_ticks(runtime, state);
  return 0;
}
