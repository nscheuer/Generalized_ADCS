#include "integrate.hpp"
#include "../../helpers/math/time/time_grid.hpp"
#include "coupled_dop853_propagator.hpp"
#include "coupled_rk4_propagator.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace omni::propagation {
namespace {
std::atomic<bool> g_interrupted{false};
} // namespace
void set_interrupted(bool value) { g_interrupted.store(value); }
bool interrupted() { return g_interrupted.load(); }
void check_integration_state(const Vector &y, double radius,
                             double elapsed_s) {
  for (Eigen::Index k = 0; k < y.size(); ++k) {
    if (!std::isfinite(y[k])) {
      throw std::invalid_argument(
          "non-finite state: the integration diverged (state component " +
          std::to_string(k) + " is NaN or infinite at t = " +
          std::to_string(elapsed_s) + " s)");
    }
  }
  if (y.size() >= 10 &&
      y[7] * y[7] + y[8] * y[8] + y[9] * y[9] < radius * radius) {
    throw std::invalid_argument(
        "orbit is inside the central body: the position magnitude is below "
        "the body radius (t = " + std::to_string(elapsed_s) + " s)");
  }
}
static Trajectory output(const std::vector<double> &times,
                         const std::vector<Vector> &states) {
  return {times, states};
}
Trajectory integrate_rk4(Vector y, double jd, double dt, double tf,
                         const Runtime &p, const Progress &progress,
                         std::size_t record_every, const Observer &observe,
                         const SignalCheck &check_signal) {
  if (!std::isfinite(dt) || dt <= 0) {
    throw std::invalid_argument("dt must be finite and positive");
  }
  if (record_every == 0) {
    throw std::invalid_argument("record_every must be positive");
  }
  if (!std::isfinite(tf) || tf < 0) {
    throw std::invalid_argument("tf must be finite and nonnegative seconds");
  }
  project(y, p);
  check_integration_state(y, p.radius, 0.0);
  std::vector<double> times{0.};
  std::vector<Vector> states{y};
  if (observe) observe(0.0, y, true, 0);
  const auto [full, remainder] = split_duration(tf, dt);
  RK4Workspace workspace;
  for (std::size_t i = 0; i < full + (remainder > 0); ++i) {
    double elapsed = i * dt, h = i == full ? remainder : dt;
    refresh_body_disturbances(p, i);
    rk4_step(y, jd + elapsed / 86400., h, p, workspace);
    check_integration_state(y, p.radius, std::min((i + 1) * dt, tf));
    const bool recorded = (i + 1) % record_every == 0 || i + 1 == full + (remainder > 0);
    if (observe)
      observe(std::min((i + 1) * dt, tf), y, recorded,
              i < full ? static_cast<long long>(i + 1) : -1);
    if (recorded) {
      times.push_back(std::min((i + 1) * dt, tf));
      states.push_back(y);
    }
    if (progress) {
      progress(1);
    }
    if (check_signal && (i + 1) % 256 == 0) check_signal();
  }
  times.back() = tf;
  return output(times, states);
}
Trajectory integrate_dop853(Vector y, double jd, double dt, double tf,
                            const Runtime &p, double rtol, Vector atol,
                            double max_step, double min_step,
                            const Progress &progress,
                            std::size_t record_every, const Observer &observe,
                            const SignalCheck &check_signal,
                            std::size_t stop_every) {
  if (stop_every == 0) stop_every = record_every;
  if (stop_every && (!record_every || record_every % stop_every != 0))
    throw std::invalid_argument("stop_every must divide record_every");
  if (!std::isfinite(dt) || dt <= 0) {
    throw std::invalid_argument("dt must be finite and positive");
  }
  if (!std::isfinite(tf) || tf < 0) {
    throw std::invalid_argument("tf must be finite and nonnegative seconds");
  }
  project(y, p);
  check_integration_state(y, p.radius, 0.0);
  const auto main_total = step_count(tf, dt);
  if (atol.size() == 1) {
    atol = Vector::Constant(y.size(), atol[0]);
  }
  if (atol.size() != y.size()) {
    throw std::invalid_argument("atol length differs from state size");
  }
  std::vector<double> times{0.};
  std::vector<Vector> states{y};
  if (observe) observe(0.0, y, true, 0);
  if (tf == 0) {
    return output(times, states);
  }
  std::size_t completed_main = 0;
  double t = 0, h = std::min(dt, max_step);
  const double interval = stop_every ? dt * stop_every : 0.;
  std::size_t sample_idx = 1;
  double next_sample = interval;
  // Noisy constant torques and leak forces are held over each plant step dt,
  // so steps stop at every multiple of dt and the draw is refreshed there.
  const double hold = p.disturbance_factors.empty() ? 0. : dt;
  std::uint64_t hold_tick = 0;
  double next_hold = hold;
  refresh_body_disturbances(p, 0);
  Vector f = derivative(y, jd, p);
  DOP853Workspace workspace;
  std::size_t trials = 0;
  while (t < tf) {
    if (++trials > kMaxDop853Trials) {
      throw std::invalid_argument("DOP853 exceeded maximum trials");
    }
    double remaining = tf - t, step = std::min({h, max_step, remaining});
    if (interval > 0 && next_sample < tf) {
      step = std::min(step, next_sample - t);
    }
    if (hold > 0 && next_hold < tf) {
      step = std::min(step, next_hold - t);
    }
    const double event_step =
        wheel_saturation_step(y, f, jd + t / 86400., p, rtol, atol);
    const bool event_limited = event_step < step;
    step = std::min(step, event_step);
    const bool cut_short = step < h;
    if (step <= 0 || t + step == t) {
      throw std::invalid_argument(
          "DOP853 step is too small to advance simulation time");
    }
    const bool boundary_limited =
        (interval > 0 && next_sample < tf && next_sample - t <= min_step) ||
        (hold > 0 && next_hold < tf && next_hold - t <= min_step);
    if (step < min_step && remaining > min_step && !boundary_limited &&
        !event_limited) {
      throw std::invalid_argument(
          "DOP853 reached min_step before satisfying tolerances");
    }
    const double error = dop853_attempt(y, f, jd + t / 86400., step, p, rtol,
                                        atol, workspace);
    if (!std::isfinite(error)) {
      throw std::invalid_argument("DOP853 produced a nonfinite error estimate");
    }
    if (error <= 1) {
      const bool hit_sample =
          interval > 0 &&
          std::abs((t + step) - next_sample) <= grid_rtol * std::abs(t + step);
      const bool hit_hold =
          hold > 0 && next_hold < tf &&
          std::abs((t + step) - next_hold) <= grid_rtol * std::abs(t + step);
      if (hit_sample)
        t = time_reached(next_sample, tf) ? tf : next_sample;
      else if (hit_hold)
        t = time_reached(next_hold, tf) ? tf : next_hold;
      else
        t += step;
      y.swap(workspace.next);
      f.swap(workspace.k[12]);
      check_integration_state(y, p.radius, t);
      // Keep the exact integer stop index even at unrecorded ADCS ticks.
      // A terminal stop is always returned by the native integrator.
      const auto stop = sample_idx * stop_every;
      const long long stop_step = hit_sample ? static_cast<long long>(stop) : -1;
      const bool recorded = interval == 0 ||
          (hit_sample && (stop % record_every == 0 || t == tf));
      if (observe && observe(t, y, recorded, stop_step) && t < tf) {
        derivative(y, jd + t / 86400., p, f);
      }
      if (recorded) {
        times.push_back(t);
        states.push_back(y);
      }
      if (hit_sample) {
        ++sample_idx;
        next_sample = static_cast<double>(sample_idx * stop_every) * dt;
      }
      if (hit_hold) {
        ++hold_tick;
        next_hold = static_cast<double>(hold_tick + 1) * hold;
        refresh_body_disturbances(p, hold_tick);
        derivative(y, jd + t / 86400., p, f);
      }
      if (progress) {
        const auto main_done = std::min(
            main_total, split_duration(t, dt).first);
        if (main_done > completed_main) {
          progress(main_done - completed_main);
          completed_main = main_done;
        }
      }
      if (check_signal && trials % 256 == 0) check_signal();
      double factor =
          error == 0 ? 10.
                     : std::min(10., std::max(.2, .9 * std::pow(error, -.125)));
      // A step cut short by a sample time or a saturation event does not
      // shrink the proposed step size.
      const double proposed = std::min(max_step, step * factor);
      h = cut_short ? std::max(h, proposed) : proposed;
    } else {
      h = step * std::max(.2, .9 * std::pow(error, -.125));
      if (h < min_step && !boundary_limited) {
        throw std::invalid_argument(
            "DOP853 reached min_step before satisfying tolerances");
      }
    }
  }
  if (progress) {
    if (completed_main < main_total) {
      progress(main_total - completed_main);
    }
  }
  if (interval > 0 && std::abs(times.back() - tf) > grid_rtol * tf) {
    if (observe) observe(tf, y, true, -1);
    times.push_back(tf);
    states.push_back(y);
  }
  return output(times, states);
}
} // namespace omni::propagation
