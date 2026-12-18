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
#include <utility>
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
  refresh_body_disturbances(p, 0);
  if (observe) observe(0.0, y, true, 0);
  const auto [full, remainder] = split_duration(tf, dt);
  RK4Workspace workspace;
  for (std::size_t i = 0; i < full + (remainder > 0); ++i) {
    double elapsed = i * dt, h = i == full ? remainder : dt;
    rk4_step(y, jd + elapsed / 86400., h, p, workspace);
    check_integration_state(y, p.radius, std::min((i + 1) * dt, tf));
    if (i < full)
      refresh_body_disturbances(p, i + 1);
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
                            std::optional<std::size_t> observer_every) {
  const auto stop_every = observer_every.value_or(observe ? record_every : 0);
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
  refresh_body_disturbances(p, 0);
  if (observe) observe(0.0, y, true, 0);
  if (tf == 0) {
    return output(times, states);
  }
  std::size_t completed_main = 0;
  double t = 0, h = std::min(dt, max_step);
  const double interval = stop_every ? dt * stop_every : 0.;
  DOP853DenseOutput dense;
  std::size_t record_step = record_every;
  double next_record = record_step * dt;
  std::size_t sample_idx = 1;
  double next_sample = interval;
  // Noisy constant torques and leak forces are held over each plant step dt,
  // so steps stop at every multiple of dt and the draw is refreshed there.
  const double hold = p.disturbance_factors.empty() ? 0. : dt;
  std::uint64_t hold_tick = 0;
  double next_hold = hold;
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
          hold > 0 && std::abs((t + step) - next_hold) <= grid_rtol * std::abs(t + step);
      const double start = t;
      t = hit_sample ? next_sample : (hit_hold ? next_hold : start + step);
      // Anchor only full ticks to the base clock. Preserve off-grid events.
      if (!hit_sample && !hit_hold && !event_limited && step == dt) {
        const double tick = std::round(start / dt);
        const double end = (tick + 1.0) * dt;
        if (start == tick * dt && end > start)
          t = end;
      }
      if (time_reached(t, tf))
        t = tf;
      check_integration_state(workspace.next, p.radius, t);

      // Record all interior points before any endpoint action can change
      // controls, sensor state or the current disturbance draw. The observer
      // receives no control tick and only sees a copy of the physical state.
      if (record_every && !time_reached(next_record, t)) {
        dense.prepare(y, jd + start / 86400., step, p, workspace);
        do {
          Vector sample = dense.sample(y, (next_record - start) / step, p);
          check_integration_state(sample, p.radius, next_record);
          if (observe && observe(next_record, sample, true, -1))
            throw std::invalid_argument("DOP853 observer changed the plant at an interpolated row");
          times.push_back(next_record);
          states.push_back(std::move(sample));
          record_step += record_every;
          next_record = record_step * dt;
        } while (!time_reached(next_record, t));
      }

      y.swap(workspace.next);
      f.swap(workspace.k[12]);
      // Preserve the observer clock at unrecorded ticks. At a coincident
      // output, the observer updates the control first and records only once.
      const auto stop = sample_idx * stop_every;
      const long long stop_step = hit_sample ? static_cast<long long>(stop) : -1;
      const bool hit_record = record_every && time_reached(t, next_record);
      const bool recorded = !record_every || hit_record || t == tf;
      const double time = hit_record && t != tf ? next_record : t;
      // Interior rows keep the old draw. A sensor at this endpoint uses the next one.
      if (hit_hold) {
        ++hold_tick;
        next_hold = static_cast<double>(hold_tick + 1) * hold;
        refresh_body_disturbances(p, hold_tick);
      }
      const bool mutated = observe && observe(time, y, recorded, stop_step);
      if ((mutated || hit_hold) && t < tf) {
        derivative(y, jd + t / 86400., p, f);
      }
      if (recorded) {
        times.push_back(time);
        states.push_back(y);
      }
      if (hit_record) {
        record_step += record_every;
        next_record = record_step * dt;
      }
      if (hit_sample) {
        ++sample_idx;
        next_sample = static_cast<double>(sample_idx * stop_every) * dt;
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
  return output(times, states);
}
} // namespace omni::propagation
