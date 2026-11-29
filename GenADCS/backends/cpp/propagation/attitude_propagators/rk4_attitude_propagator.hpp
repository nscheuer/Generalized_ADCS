#pragma once

#include "../coupled_propagators/_coupled_dynamics.hpp"
#include "../coupled_propagators/integrate.hpp"

namespace omni::propagation {

/// Advance attitude and wheel states by one fixed RK4 step.
Vector rk4_attitude_step(const Vector &state, double julian_date,
                         double step_seconds, const Runtime &runtime);
/// Integrate attitude-only dynamics with fixed-step RK4.
Trajectory integrate_attitude_rk4(Vector state, double julian_date,
                                  double step_seconds, double final_seconds,
                                  const Runtime &runtime,
                                  std::size_t record_every = 1);

} // namespace omni::propagation
