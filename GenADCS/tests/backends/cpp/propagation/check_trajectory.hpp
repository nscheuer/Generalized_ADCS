#pragma once

#include "propagation/coupled_propagators/integrate.hpp"
#include <cmath>
#include <stdexcept>

// Inequality checks on absolute errors alone silently accept NaNs.
inline void
check_finite_trajectory(const omni::propagation::Trajectory &trajectory,
                        Eigen::Index state_size) {
  if (trajectory.times.empty() ||
      trajectory.times.size() != trajectory.states.size()) {
    throw std::runtime_error("missing or mismatched trajectory samples");
  }
  for (std::size_t i = 0; i < trajectory.times.size(); ++i) {
    if (!std::isfinite(trajectory.times[i]) ||
        trajectory.states[i].size() != state_size ||
        !trajectory.states[i].allFinite()) {
      throw std::runtime_error("invalid trajectory time or state");
    }
  }
}
