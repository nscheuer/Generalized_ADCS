// Grid times are elapsed seconds from the start of the run.
// See docs/source/CONVENTIONS.md.

#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace omni::propagation {

// Allow roundoff in a step interval and its product with a tick index.
inline constexpr double grid_rtol = 4.0 * std::numeric_limits<double>::epsilon();

inline bool time_reached(double now, double deadline) {
  return now >= deadline || deadline - now <= grid_rtol * std::abs(now);
}

// Compare against the rounded grid time used by the integrator. Fusing
// time - tick * interval can otherwise change the decision at the boundary.
inline bool matches_tick(double time, double tick, double interval) {
  const volatile double target = tick * interval;
  return std::abs(time - target) <= grid_rtol * std::abs(time);
}

// Supplied trajectory times can fall between samples.
inline bool on_grid(double time, double interval) {
  const double tick = std::round(time / interval);
  return matches_tick(time, tick, interval);
}

// Keep the final tick when binary rounding puts tf / dt just below it.
inline std::pair<std::size_t, double> split_duration(double tf, double dt) {
  const double steps = tf / dt;
  const double nearest = std::round(steps);
  if (matches_tick(tf, nearest, dt))
    return {static_cast<std::size_t>(nearest), 0.0};
  const auto full = static_cast<std::size_t>(std::floor(steps));
  return {full, tf - static_cast<double>(full) * dt};
}

inline std::size_t step_count(double tf, double dt) {
  const auto [full, remainder] = split_duration(tf, dt);
  return full + (remainder > 0.0 ? 1 : 0);
}

} // namespace omni::propagation
